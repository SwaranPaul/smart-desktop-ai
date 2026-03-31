"""
main.py  (v4 — stateful, validated, resilient)
===============================================
Changes from v3
----------------
* Ollama health check on startup with status indicator
* Context manager integration for stateful multi-step operation
* Validator integration — every action is safety-checked before execution
* Stop/cancel support via threading.Event
* Goal tracking from GUI goal input
* Better error recovery with actionable fix instructions
* Log rotation to prevent smart_desktop_ai.log from growing infinitely
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Tuple

# ── Logging setup (with rotation) ────────────────────────────

LOG_FILE = Path("smart_desktop_ai.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-7s]  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.handlers.RotatingFileHandler(
            LOG_FILE,
            maxBytes=1_000_000,  # 1 MB
            backupCount=3,
            encoding="utf-8",
        ),
    ],
)
logger = logging.getLogger(__name__)

from gui_overlay import AgentOverlay
from hotkey_manager import HotkeyManager
from vision_engine import analyze_screen, explain_screen, SCREENSHOTS_DIR
from logic_agent import get_next_action, get_autotype_insertion, ActionCommand
from action_executor import execute as execute_action
from validator import validate_action, ValidationResult
from context_manager import ContextManager
from ollama_client import check_health

from config import settings


# ── Shared state ──────────────────────────────────────────────

ctx_mgr = ContextManager()


# ── Helper: hide overlay → run fn → restore ──────────────────

def _with_hidden_overlay(
    overlay: AgentOverlay,
    fn: Callable,
    hide_duration: float = 0.5,
):
    """
    Withdraw the overlay, wait for OS compositor to repaint,
    then call fn(). Restores overlay afterwards.
    """
    done = threading.Event()
    overlay.after(0, lambda: (overlay.withdraw(), done.set()))
    done.wait(timeout=2.0)
    time.sleep(hide_duration)
    try:
        return fn()
    finally:
        overlay.after(0, overlay.deiconify)
        overlay.after(0, overlay.lift)


# ── Pipelines ─────────────────────────────────────────────────

def pipeline_analyze(progress_cb: Callable, overlay: AgentOverlay) -> None:
    """
    Analyze Screen — capture + OCR + vision → show structured result.
    """
    progress_cb("> [Analyze] Hiding overlay before capture...")

    result = _with_hidden_overlay(
        overlay,
        fn=lambda: analyze_screen(progress_callback=progress_cb),
        hide_duration=0.5,
    )

    if isinstance(result, str) and result.startswith("ERROR:"):
        overlay.set_output(f"⚠  {result}")
        return

    ocr_text, active_window, vision_notes = result

    n_shots = (len(list(SCREENSHOTS_DIR.glob("*.jpg"))) +
               len(list(SCREENSHOTS_DIR.glob("*.png"))))

    output = (
        f"📸  Screenshots saved: {n_shots}  (screenshots/ folder)\n"
        f"🖥  Active window: {active_window}\n"
        f"{'─' * 48}\n\n"
        f"EXACT TEXT ON SCREEN (OCR — ground truth)\n"
        f"{'─' * 48}\n"
        f"{ocr_text or '(Tesseract not installed — see setup guide)'}\n\n"
        f"VISION MODEL NOTES (layout)\n"
        f"{'─' * 48}\n"
        f"{vision_notes}"
    )
    overlay.set_output(output)
    progress_cb("> Output ready.")


def pipeline_explain(progress_cb: Callable, overlay: AgentOverlay) -> None:
    """
    Explain — capture + OCR + vision → plain-English explanation.
    """
    progress_cb("> [Explain] Hiding overlay before capture...")

    result = _with_hidden_overlay(
        overlay,
        fn=lambda: explain_screen(progress_callback=progress_cb),
        hide_duration=0.5,
    )

    if isinstance(result, str) and result.startswith("ERROR:"):
        overlay.set_output(f"⚠  {result}")
        return

    result_str = result if isinstance(result, str) else str(result)
    overlay.set_output(result_str)
    overlay.last_suggestions = result_str
    progress_cb("> Output ready.")


def pipeline_continue(progress_cb: Callable, overlay: AgentOverlay) -> None:
    """
    Continue (full agentic loop):
      Stage 1 — Capture: hide overlay → screenshot → OCR + vision
      Stage 2 — Logic:   model reads context → JSON action (with retry)
      Stage 3 — Validate: safety checks on the proposed action
      Stage 4 — Execute:  hide overlay → restore focus → execute action
    """
    cancel = overlay.get_cancel_event()

    progress_cb("> [Continue] Starting agentic pipeline...")

    # ── Update goal from GUI ─────────────────────────────────
    goal = overlay.get_goal()
    if goal:
        ctx_mgr.goal = goal
        progress_cb(f"> 🎯 Goal: {goal}")

    # ── Stage 1: Capture ─────────────────────────────────────
    progress_cb("> [Stage 1/4] Hiding overlay → capturing screen...")

    if cancel.is_set():
        progress_cb("> ⬛ Cancelled.")
        return

    raw = _with_hidden_overlay(
        overlay,
        fn=lambda: analyze_screen(progress_callback=progress_cb),
        hide_duration=0.5,
    )

    if isinstance(raw, str) and raw.startswith("ERROR:"):
        overlay.set_output(f"⚠  Vision stage failed:\n{raw}")
        return

    ocr_text, active_window, vision_notes = raw
    preview = repr(ocr_text[:80]) + ('...' if len(ocr_text) > 80 else '')
    progress_cb(f"> OCR read: {preview}")

    # ── Stage 2: Logic ───────────────────────────────────────
    if cancel.is_set():
        progress_cb("> ⬛ Cancelled.")
        return

    progress_cb("> [Stage 2/4] Logic inference (with retry)...")
    action_cmd = get_next_action(
        ocr_text=ocr_text,
        active_window=active_window,
        vision_notes=vision_notes,
        goal_section=ctx_mgr.get_goal_section(),
        history_section=ctx_mgr.get_history_section(),
        progress_callback=progress_cb,
    )

    if action_cmd is None:
        overlay.set_output(
            "⚠  Logic stage failed — model output could not be parsed.\n\n"
            "Possible fixes:\n"
            f"  1. ollama pull {settings.models.logic}\n"
            "  2. Check settings.yaml — models.logic must match\n"
            "  3. Check smart_desktop_ai.log for raw model output\n"
            "  4. Ensure Ollama is running: ollama serve"
        )
        return

    # ── Stage 3: Validate ────────────────────────────────────
    if cancel.is_set():
        progress_cb("> ⬛ Cancelled.")
        return

    progress_cb("> [Stage 3/4] Validating action...")
    validation = validate_action(action_cmd)
    progress_cb(f"> Validation: {validation.message}")

    if not validation.valid:
        overlay.set_output(
            f"⛔  Action BLOCKED by safety validator:\n\n"
            f"  Action   : {action_cmd.action}\n"
            f"  Target   : {action_cmd.target or '(none)'}\n"
            f"  Text     : {action_cmd.text or '(none)'}\n"
            f"  Reason   : {action_cmd.reasoning}\n\n"
            f"Validation: {validation.message}"
        )
        return

    if validation.needs_confirm:
        progress_cb(f"> ⚠ Action needs confirmation: {action_cmd.action}")
        overlay.set_output(
            f"⚠  Action requires confirmation:\n\n"
            f"  Action   : {action_cmd.action}\n"
            f"  Target   : {action_cmd.target}\n"
            f"  Reason   : {action_cmd.reasoning}\n\n"
            f"Press Continue again to confirm."
        )
        return

    # ── Stage 4: Execute ─────────────────────────────────────
    if cancel.is_set():
        progress_cb("> ⬛ Cancelled.")
        return

    progress_cb("> [Stage 4/4] Hiding overlay → restoring focus → executing...")

    def _execute_with_focus():
        time.sleep(0.7)
        return execute_action(action_cmd, progress_callback=progress_cb)

    result_msg = _with_hidden_overlay(
        overlay, fn=_execute_with_focus, hide_duration=0.0
    )

    # ── Record in context ─────────────────────────────────────
    ctx_mgr.record_action(
        action=action_cmd.action,
        target=action_cmd.target,
        text=action_cmd.text,
        reasoning=action_cmd.reasoning,
        result=result_msg,
    )

    # ── Summary ───────────────────────────────────────────────
    context_summary = ctx_mgr.get_summary()
    overlay.set_output(
        f"Action Taken\n"
        f"{'─' * 40}\n"
        f"  Action   : {action_cmd.action}\n"
        f"  Target   : {action_cmd.target or '(none)'}\n"
        f"  Text     : {action_cmd.text or '(none)'}\n"
        f"  Reason   : {action_cmd.reasoning}\n\n"
        f"Result\n"
        f"{'─' * 40}\n"
        f"  {result_msg}\n\n"
        f"Context\n"
        f"{'─' * 40}\n"
        f"  {context_summary}\n\n"
        f"OCR Text (what AI actually read)\n"
        f"{'─' * 40}\n"
        f"  {ocr_text[:300]}{'...' if len(ocr_text) > 300 else ''}"
    )
    progress_cb("> Pipeline complete.")


def pipeline_autotype(progress_cb: Callable, overlay: AgentOverlay) -> None:
    """
    AUTO-TYPE PIPELINE
    Uses explanation suggestions and OCR to intelligently auto-complete code.
    """
    cancel = overlay.get_cancel_event()
    progress_cb("> [Auto-Type] Initiated...")

    # 1. Extract suggestions from existing output
    output_text = getattr(overlay, 'last_suggestions', "")
    if not output_text:
        # Fallback to output box if they somehow cleared state
        output_text = overlay.get_output_text()

    progress_cb(f"> [Auto-Type] Checking for stored suggestions ({len(output_text)} chars found)...")

    # Extract block
    try:
        import re
        match = re.search(r"multiple\s+correct\s+suggestions[:\s]*(.*?)(?=confidence\s+report|\Z)", output_text, re.IGNORECASE | re.DOTALL)
        if not match:
            overlay.set_output(
                "⚠ No suggestions found.\n\nPlease click 'Explain' first to generate suggestions based on your screen."
            )
            return
            
        sug_block = match.group(1)
        # Find numbered items
        options = re.findall(r"^\s*(\d+)\.\s+(.*?)(?=\n\s*\d+\.|\Z)", sug_block, re.DOTALL | re.MULTILINE)
        if not options:
            raise ValueError("Could not parse options")
    except Exception as exc:
        overlay.set_output(f"⚠ Failed to parse suggestions.\n\n{exc}")
        return

    # 2. Show options to user
    prompt = "Choose what to insert:\n"
    for num, text in options:
        # short preview:
        lines = text.strip().splitlines()
        preview = lines[0] if lines else "..."
        prompt += f"{num}. {preview}\n"
    prompt += "\nEnter a number:"

    choice = overlay.ask_string("Auto-Type Choice", prompt)
    if not choice:
        progress_cb("> ⬛ Cancelled by user.")
        return

    selected_suggestion = None
    for num, text in options:
        if choice.strip() == num:
            selected_suggestion = f"{num}. {text.strip()}"
            break

    if not selected_suggestion:
        overlay.set_output("⚠ Invalid choice.")
        return

    # 3. Capture exact current OCR
    progress_cb("> Hiding overlay → capturing screen for cursor context...")
    if cancel.is_set(): return

    raw = _with_hidden_overlay(
        overlay,
        fn=lambda: analyze_screen(progress_callback=progress_cb),
        hide_duration=0.5,
    )
    if isinstance(raw, str) and raw.startswith("ERROR:"):
        overlay.set_output(f"⚠  Vision stage failed:\n{raw}")
        return
    ocr_text, active_window, _ = raw

    # 4. Get exact insertion from Logic
    if cancel.is_set(): return
    comp = get_autotype_insertion(ocr_text, selected_suggestion, progress_cb)
    if not comp:
        overlay.set_output("⚠ Failed to calculate insertion data.")
        return

    # 5. Decide mode
    insert_str = ""
    if comp.is_incomplete_line:
        insert_str = comp.insert_continue_line
        progress_cb("> Model determined line is incomplete. Using line continuation.")
    else:
        mode_prompt = (
            "Line appears complete. Where to insert?\n"
            "1. Continue current line\n"
            "2. Insert on new line\n"
            "3. Insert full corrected block\n\n"
            "Enter number (1-3):"
        )
        mode_choice = overlay.ask_string("Insertion Mode", mode_prompt)
        if mode_choice == "1":
            insert_str = comp.insert_continue_line
        elif mode_choice == "2":
            insert_str = comp.insert_new_line
        elif mode_choice == "3":
            insert_str = comp.insert_full_block
        else:
            progress_cb("> ⬛ Cancelled: Invalid mode choice.")
            return

    if not insert_str:
        overlay.set_output("⚠ Generated insertion string is empty. Safety block.")
        return

    # 6. Confirm before typing
    confirm = overlay.ask_yes_no("Confirm Auto-Type", f"Ready to insert:\n\n{insert_str}\n\nProceed?")
    if not confirm:
        progress_cb("> ⬛ Cancelled at confirmation.")
        return

    # 7. Execute
    action_cmd = ActionCommand(
        action="type",
        text=insert_str,
        target="auto-type",
        reasoning="Auto-Type context-aware insertion"
    )

    progress_cb("> [Auto-Type] Hiding overlay → restoring focus → executing...")
    def _execute_with_focus():
        time.sleep(0.7)
        return execute_action(action_cmd, progress_callback=progress_cb)

    result_msg = _with_hidden_overlay(overlay, fn=_execute_with_focus, hide_duration=0.0)

    # Record
    ctx_mgr.record_action(action="type", target="auto-type", text=insert_str, reasoning="autotype", result=result_msg)

    overlay.set_output(
        f"Auto-Type Complete ✅\n"
        f"{'─' * 40}\n"
        f"Selected Option:\n{selected_suggestion}\n\n"
        f"Inserted String:\n{insert_str}\n\n"
        f"Result:\n{result_msg}"
    )
    progress_cb("> Pipeline complete.")


# ── Entry point ───────────────────────────────────────────────

def main() -> None:
    logger.info("=" * 60)
    logger.info("  Smart Desktop AI v4 starting up")
    logger.info("=" * 60)

    # ── Ollama health check ──────────────────────────────────
    ollama_ok = False
    if settings.ollama.health_check_on_start:
        logger.info("Checking Ollama connection...")
        ollama_ok = check_health()
        if ollama_ok:
            logger.info("✓ Ollama is running at %s", settings.ollama.base_url)
        else:
            logger.warning(
                "✗ Cannot reach Ollama at %s. "
                "Run 'ollama serve' to start it.",
                settings.ollama.base_url,
            )

    # ── Build GUI ────────────────────────────────────────────
    def on_goal_changed(goal: str) -> None:
        ctx_mgr.goal = goal

    overlay = AgentOverlay(
        on_analyze=lambda cb: pipeline_analyze(cb, overlay),
        on_explain=lambda cb: pipeline_explain(cb, overlay),
        on_continue=lambda cb: pipeline_continue(cb, overlay),
        on_autotype=lambda cb: pipeline_autotype(cb, overlay),
        on_goal_changed=on_goal_changed,
    )
    overlay.withdraw()
    overlay.update_status(ollama_ok)

    logger.info("GUI overlay hidden. Press Ctrl+Alt+Space to activate.")

    # ── Hotkey ───────────────────────────────────────────────
    def on_hotkey_pressed() -> None:
        overlay.after(0, _toggle)

    def _toggle() -> None:
        if overlay.winfo_viewable():
            overlay.hide_overlay()
        else:
            overlay.show_overlay()
            # Re-check Ollama status when showing
            threading.Thread(
                target=lambda: overlay.update_status(check_health()),
                daemon=True,
            ).start()

    hotkey_mgr = HotkeyManager(callback=on_hotkey_pressed)
    hotkey_mgr.start()

    try:
        overlay.mainloop()
    except KeyboardInterrupt:
        logger.info("Shutting down.")
    finally:
        hotkey_mgr.stop()
        logger.info("Smart Desktop AI v4 shut down cleanly.")


if __name__ == "__main__":
    main()