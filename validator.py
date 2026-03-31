"""
validator.py  (v4 — action validation & safety layer)
======================================================
Validates every ActionCommand BEFORE it reaches the executor.

Checks
------
* click   : coordinates within screen bounds
* type    : text length within MAX_TYPE_LENGTH, no control chars
* hotkey  : not in the blocked list
* open    : not in the blocked commands list
* scroll  : direction must be in allowed list
* wait    : target must be a valid number of seconds (1-30)
* none    : always passes
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional, Tuple

import pyautogui

from config import settings

logger = logging.getLogger(__name__)

SAFETY = settings.safety


@dataclass
class ValidationResult:
    """Result of validating an ActionCommand."""
    valid: bool
    message: str
    needs_confirm: bool = False  # True if user must confirm before execution


def validate_action(command) -> ValidationResult:
    """
    Validate an ActionCommand before execution.

    Parameters
    ----------
    command : ActionCommand (from logic_agent)

    Returns
    -------
    ValidationResult
    """
    action = command.action.lower().strip()
    target = command.target.strip()
    text = command.text.strip()

    try:
        if action == "click":
            return _validate_click(target)
        elif action == "type":
            return _validate_type(text)
        elif action == "scroll":
            return _validate_scroll(target)
        elif action == "hotkey":
            return _validate_hotkey(target)
        elif action == "open":
            return _validate_open(target)
        elif action == "wait":
            return _validate_wait(target)
        elif action == "none":
            return ValidationResult(valid=True, message="No action needed.")
        else:
            return ValidationResult(
                valid=False,
                message=f"Unknown action type '{action}'. "
                        f"Valid actions: click, type, scroll, hotkey, open, wait, none."
            )
    except Exception as exc:
        logger.error("Validation error: %s", exc, exc_info=True)
        return ValidationResult(valid=False, message=f"Validation error: {exc}")


def _validate_click(target: str) -> ValidationResult:
    """Validate click coordinates are within screen bounds."""
    if not target:
        return ValidationResult(valid=True, message="Click at screen centre (no target).")

    if target.lower() == "center":
        return ValidationResult(valid=True, message="Click at screen centre.")

    if "," in target:
        try:
            parts = target.split(",", 1)
            x, y = int(parts[0].strip()), int(parts[1].strip())
        except (ValueError, IndexError):
            return ValidationResult(
                valid=False,
                message=f"Cannot parse click coordinates '{target}'. Expected 'x,y'."
            )

        sw, sh = pyautogui.size()
        if not (0 <= x <= sw and 0 <= y <= sh):
            return ValidationResult(
                valid=False,
                message=f"Click ({x},{y}) is outside screen bounds ({sw}x{sh})."
            )
        return ValidationResult(valid=True, message=f"Click at ({x},{y}) — within bounds.")

    # Descriptive target (e.g., "the Save button") — allow but can't validate coords
    return ValidationResult(valid=True, message=f"Click on '{target}' (descriptive target).")


def _validate_type(text: str) -> ValidationResult:
    """Validate text to type: length, no dangerous control characters."""
    if not text:
        return ValidationResult(valid=False, message="Type action with empty text — nothing to type.")

    if len(text) > SAFETY.max_type_length:
        return ValidationResult(
            valid=False,
            message=f"Text too long ({len(text)} chars, max {SAFETY.max_type_length}). "
                    f"This may indicate the model is repeating existing text."
        )

    # Check for control characters (except \n, \t, \r which are valid)
    control_chars = re.findall(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', text)
    if control_chars:
        return ValidationResult(
            valid=False,
            message=f"Text contains {len(control_chars)} control character(s) — blocked."
        )

    return ValidationResult(valid=True, message=f"Type {len(text)} char(s) — OK.")


def _validate_scroll(direction: str) -> ValidationResult:
    """Validate scroll direction."""
    if not direction:
        return ValidationResult(valid=False, message="Scroll action with no direction.")

    if direction.lower() not in SAFETY.allowed_scroll_directions:
        return ValidationResult(
            valid=False,
            message=f"Invalid scroll direction '{direction}'. "
                    f"Allowed: {', '.join(SAFETY.allowed_scroll_directions)}"
        )
    return ValidationResult(valid=True, message=f"Scroll {direction} — OK.")


def _validate_hotkey(combo: str) -> ValidationResult:
    """Validate hotkey is not in the blocked list."""
    if not combo:
        return ValidationResult(valid=False, message="Hotkey action with empty combo.")

    normalised = "+".join(
        k.strip().lower() for k in combo.split("+") if k.strip()
    )

    for blocked in SAFETY.blocked_hotkeys:
        blocked_norm = "+".join(k.strip().lower() for k in blocked.split("+") if k.strip())
        if normalised == blocked_norm:
            return ValidationResult(
                valid=False,
                message=f"Hotkey '{combo}' is blocked for safety reasons."
            )

    return ValidationResult(valid=True, message=f"Hotkey '{combo}' — OK.")


def _validate_open(target: str) -> ValidationResult:
    """Validate the app/command is not in the blocked list."""
    if not target:
        return ValidationResult(valid=False, message="Open action with empty target.")

    target_lower = target.lower().strip()

    for blocked in SAFETY.blocked_commands:
        if blocked.lower() in target_lower:
            return ValidationResult(
                valid=False,
                message=f"Command '{target}' is blocked for safety (matches '{blocked}')."
            )

    needs_confirm = "open" in SAFETY.require_confirm_for
    return ValidationResult(
        valid=True,
        message=f"Open '{target}' — OK.",
        needs_confirm=needs_confirm,
    )


def _validate_wait(target: str) -> ValidationResult:
    """Validate wait duration is a reasonable number."""
    if not target:
        return ValidationResult(valid=True, message="Wait (default 1 second).")

    try:
        seconds = float(target)
    except ValueError:
        return ValidationResult(
            valid=False,
            message=f"Wait target '{target}' is not a valid number of seconds."
        )

    if seconds < 0 or seconds > 30:
        return ValidationResult(
            valid=False,
            message=f"Wait duration {seconds}s is out of range (0-30s)."
        )

    return ValidationResult(valid=True, message=f"Wait {seconds}s — OK.")
