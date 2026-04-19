"""
action_executor.py  (v4 — validated, safe execution)
=====================================================
Changes from v2
----------------
* Added "wait" action support
* Removed shell=True from _do_open — uses shutil.which() + direct Popen
* Integrates with validator.py (caller validates before calling execute)
* Better error messages with recovery suggestions
* Scroll supports left/right in addition to up/down
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
from typing import Callable, Optional

import pyautogui
import pyperclip

from logic_agent import ActionCommand

logger = logging.getLogger(__name__)

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.12

SCROLL_AMOUNT = 5


# ── Public entry point ────────────────────────────────────────

def execute(
    command: ActionCommand,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Execute an ActionCommand.

    IMPORTANT: the caller is responsible for:
    1. Validating the command via validator.validate_action()
    2. Hiding the overlay and waiting ~700ms for focus restore
    """

    def _emit(msg: str) -> None:
        logger.debug(msg)
        if progress_callback:
            progress_callback(msg)

    action = command.action.lower().strip()
    target = command.target.strip()
    text = command.text.strip()

    _emit(f"> Executing action: [{action}] target={repr(target)}")

    try:
        if action == "click":
            return _do_click(target, _emit)
        elif action == "type":
            return _do_type(text, _emit)
        elif action == "scroll":
            return _do_scroll(target, _emit)
        elif action == "hotkey":
            return _do_hotkey(target, _emit)
        elif action == "open":
            return _do_open(target, _emit)
        elif action == "wait":
            return _do_wait(target, _emit)
        elif action == "none":
            _emit("> No action required.")
            return "No action needed — screen is in a good state."
        else:
            return f"WARNING: Unknown action '{action}' — nothing executed."

    except pyautogui.FailSafeException:
        err = "FAILSAFE TRIGGERED: Mouse moved to corner (0,0). Execution halted."
        _emit(f"> {err}")
        return err
    except Exception as exc:
        err = f"Unexpected executor error: {exc}"
        _emit(f"> ERROR: {err}")
        logger.error(err, exc_info=True)
        return f"ERROR: {err}"


# ── Action implementations ────────────────────────────────────

def _do_click(target: str, emit: Callable) -> str:
    """Left-click at x,y coordinates or screen centre."""
    if "," in target:
        try:
            x, y = (int(v.strip()) for v in target.split(",", 1))
        except ValueError:
            emit(f"> Cannot parse coords '{target}' — clicking screen centre.")
            x, y = _screen_centre()
    elif target.lower() in ("center", "centre", ""):
        x, y = _screen_centre()
    else:
        emit(f"> Non-coordinate target '{target}' — clicking screen centre.")
        x, y = _screen_centre()

    emit(f"> Clicking at ({x}, {y})...")
    pyautogui.click(x, y)
    time.sleep(0.1)
    return f"Clicked at ({x}, {y})."


def _do_type(text: str, emit: Callable) -> str:
    """
    Type text via clipboard-paste for reliable special character support.

    pyautogui.write() silently drops (, ), {, }, quotes, etc. on many
    keyboard layouts.  Clipboard-paste (Ctrl+V) handles ALL characters.
    Previous clipboard content is saved and restored after.
    """
    if not text:
        return "Type action: empty text — nothing typed."

    emit(f"> Typing {len(text)} char(s) via clipboard...")
    try:
        # Save current clipboard
        try:
            prev_clipboard = pyperclip.paste()
        except Exception:
            prev_clipboard = ""

        # Copy the text to insert, then paste
        pyperclip.copy(text)
        time.sleep(0.05)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(0.15)

        # Restore previous clipboard after a short delay
        try:
            time.sleep(0.3)
            pyperclip.copy(prev_clipboard)
        except Exception:
            pass

        return f"Typed via clipboard: {repr(text[:60])}{'...' if len(text) > 60 else ''}"
    except Exception as exc:
        emit(f"> ERROR typing: {exc}")
        return f"ERROR: {exc}"


def _do_scroll(direction: str, emit: Callable) -> str:
    """Scroll in the specified direction."""
    direction = direction.lower().strip()

    if direction in ("up", "down"):
        clicks = SCROLL_AMOUNT if direction == "up" else -SCROLL_AMOUNT
        emit(f"> Scrolling {direction} ({SCROLL_AMOUNT} ticks)...")
        pyautogui.scroll(clicks)
    elif direction == "left":
        emit(f"> Scrolling left ({SCROLL_AMOUNT} ticks)...")
        pyautogui.hscroll(-SCROLL_AMOUNT)
    elif direction == "right":
        emit(f"> Scrolling right ({SCROLL_AMOUNT} ticks)...")
        pyautogui.hscroll(SCROLL_AMOUNT)
    else:
        return f"Unknown scroll direction '{direction}'."

    return f"Scrolled {direction} {SCROLL_AMOUNT} ticks."


def _do_hotkey(combo: str, emit: Callable) -> str:
    """Press a hotkey combination."""
    if not combo:
        return "Hotkey: empty combo — nothing pressed."
    keys = [k.strip() for k in combo.lower().split("+") if k.strip()]
    emit(f"> Pressing: {' + '.join(keys)}")
    pyautogui.hotkey(*keys)
    time.sleep(0.05)
    return f"Pressed hotkey: {combo}"


def _do_open(app_name: str, emit: Callable) -> str:
    """
    Open an application safely (NO shell=True).
    First tries shutil.which() for direct path resolution.
    Falls back to Windows Start menu search.
    """
    if not app_name:
        return "Open: empty app name — nothing opened."

    emit(f"> Opening '{app_name}'...")

    # Try to find the executable directly
    exe_path = shutil.which(app_name)
    if exe_path:
        emit(f"> Found at: {exe_path}")
        try:
            subprocess.Popen(
                [exe_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(1.0)
            return f"Launched '{app_name}' ({exe_path})."
        except Exception as exc:
            emit(f"> Direct launch failed: {exc}")

    # Fallback: Windows Start menu search
    emit("> Direct path not found — trying Start menu search...")
    try:
        pyautogui.hotkey("win", "s")
        time.sleep(0.5)
        pyperclip.copy(app_name)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(0.5)
        pyautogui.press("enter")
        time.sleep(1.0)
        return f"Searched Start menu for '{app_name}' and pressed Enter."
    except Exception as exc:
        return f"ERROR: Could not open '{app_name}' — {exc}"


def _do_wait(target: str, emit: Callable) -> str:
    """Wait for a specified number of seconds."""
    try:
        seconds = float(target) if target else 1.0
    except ValueError:
        seconds = 1.0

    seconds = min(max(seconds, 0.1), 30.0)  # clamp to 0.1-30s
    emit(f"> Waiting {seconds:.1f}s...")
    time.sleep(seconds)
    return f"Waited {seconds:.1f} seconds."


# ── Utility ───────────────────────────────────────────────────

def _screen_centre() -> tuple[int, int]:
    w, h = pyautogui.size()
    return w // 2, h // 2