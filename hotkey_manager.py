"""
hotkey_manager.py
=================
Single-responsibility module: silently listens for a global hotkey
(Ctrl + Alt + Space) in the background and fires a callback when
it is pressed — regardless of which application currently has focus.

Design notes
------------
* Uses the `keyboard` library which hooks at the OS driver level,
  so it works even when VS Code, a browser, or a game is in focus.
* The listener runs on a dedicated daemon thread so it never blocks
  the main GUI event loop.
* Only one HotkeyManager instance should exist per process.

Windows requirement
-------------------
The `keyboard` library on Windows requires the script to be run with
Administrator privileges (or via a manifest requesting elevation) to
capture keystrokes from other processes.  If this is not possible,
an alternative is to use `pynput` which works without elevation but
with slightly less reliability across all applications.
"""

import threading
import logging
from typing import Callable, Optional

import keyboard  # pip install keyboard==0.13.5

from config import settings

logger = logging.getLogger(__name__)


class HotkeyManager:
    """
    Listens for a global hotkey and invokes a registered callback.

    Parameters
    ----------
    callback : Callable[[], None]
        Function to call when the hotkey fires.  It is invoked on the
        keyboard listener thread, so if it touches the GUI it must do
        so via ``root.after()`` or a thread-safe queue.
    hotkey : str
        Key combination string understood by the `keyboard` library,
         e.g. ``"ctrl+alt+space"``.  Defaults to ``settings.hotkey``.
    """

    def __init__(
        self,
        callback: Callable[[], None],
        hotkey: str = settings.hotkey,
    ) -> None:
        self._callback: Callable[[], None] = callback
        self._hotkey: str = hotkey
        self._listener_thread: Optional[threading.Thread] = None
        self._running: bool = False

    # ──────────────────────────────────────────────
    #  Public API
    # ──────────────────────────────────────────────

    def start(self) -> None:
        """
        Register the hotkey and start the background listener thread.
        Safe to call multiple times — will not register duplicates.
        """
        if self._running:
            logger.warning("HotkeyManager is already running; ignoring start().")
            return

        self._running = True
        self._listener_thread = threading.Thread(
            target=self._listen,
            name="HotkeyListener",
            daemon=True,  # Dies with the main process automatically
        )
        self._listener_thread.start()
        logger.info("HotkeyManager started. Listening for '%s'.", self._hotkey)

    def stop(self) -> None:
        """
        Unregister the hotkey and signal the listener to stop.
        The daemon thread will be cleaned up by Python on exit, but
        calling this explicitly is cleaner during graceful shutdown.
        """
        if not self._running:
            return

        self._running = False
        try:
            keyboard.remove_hotkey(self._hotkey)
        except KeyError:
            pass  # Was never registered — harmless
        logger.info("HotkeyManager stopped.")

    # ──────────────────────────────────────────────
    #  Internal
    # ──────────────────────────────────────────────

    def _listen(self) -> None:
        """
        Runs on the background daemon thread.
        Registers the hotkey, then blocks via ``keyboard.wait()``
        so the thread stays alive until ``stop()`` is called.
        """
        try:
            # suppress=True prevents the hotkey from also reaching the focused app
            keyboard.add_hotkey(
                self._hotkey,
                self._on_hotkey_pressed,
                suppress=True,
            )
            logger.debug("Hotkey '%s' registered successfully.", self._hotkey)
            # Block the thread (idle wait); keyboard handles the rest via its
            # own internal hook mechanism.
            keyboard.wait()
        except Exception as exc:
            logger.error(
                "HotkeyManager listener crashed: %s. "
                "Are you running as Administrator?",
                exc,
                exc_info=True,
            )

    def _on_hotkey_pressed(self) -> None:
        """
        Internal handler fired by the keyboard library.
        Delegates to the user-supplied callback and swallows any
        exception so a crashing callback never kills the listener.
        """
        logger.debug("Hotkey '%s' detected — invoking callback.", self._hotkey)
        try:
            self._callback()
        except Exception as exc:
            logger.error("Hotkey callback raised an exception: %s", exc, exc_info=True)