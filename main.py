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
import web_bridge

from config import settings


# ── Shared state ──────────────────────────────────────────────

ctx_mgr = ContextManager()

memory_bank = None
if settings.snippet_memory.enabled:
    from snippet_memory import MemoryBank
    memory_bank = MemoryBank(knowledge_path=settings.snippet_memory.knowledge_path, threshold=settings.snippet_memory.match_threshold)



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


# ── Bridge-aware progress callback ────────────────────────────

def _bridged_progress(original_cb: Callable) -> Callable:
    """Wrap a progress callback to also push to the web bridge."""
    def _cb(msg: str) -> None:
        original_cb(msg)
        web_bridge.push_progress(msg)
    return _cb


# ── Pipelines ─────────────────────────────────────────────────

def pipeline_analyze(progress_cb: Callable, overlay: AgentOverlay) -> None:
    """
    Analyze Screen — capture + OCR + vision → show structured result.
    Supports uploaded images via overlay._uploaded_image_path.
    """
    progress_cb = _bridged_progress(progress_cb)
    image_path = getattr(overlay, '_uploaded_image_path', None)

    if image_path:
        progress_cb(f"> [Analyze] Using uploaded image: {image_path}")
        result = analyze_screen(progress_callback=progress_cb, image_path=image_path)
    else:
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

    source_label = f"📎 Uploaded: {Path(image_path).name}" if image_path else f"🖥  Active window: {active_window}"
    output = (
        f"📸  Screenshots saved: {n_shots}  (screenshots/ folder)\n"
        f"{source_label}\n"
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

    # Push to browser
    web_bridge.push_result(
        "analyze",
        web_bridge.build_analyze_result(ocr_text, active_window, vision_notes),
    )


def pipeline_explain(progress_cb: Callable, overlay: AgentOverlay) -> None:
    """
    Explain — capture + OCR + vision → plain-English explanation.
    Supports uploaded images via overlay._uploaded_image_path.
    """
    progress_cb = _bridged_progress(progress_cb)
    image_path = getattr(overlay, '_uploaded_image_path', None)

    if image_path:
        progress_cb(f"> [Explain] Using uploaded image: {image_path}")
        result = explain_screen(progress_callback=progress_cb, image_path=image_path)
    else:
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

    # Push structured result to browser
    structured = web_bridge.build_explain_result(result_str)
    web_bridge.push_result("explain", structured, raw_text=result_str)


def pipeline_continue(progress_cb: Callable, overlay: AgentOverlay) -> None:
    """
    Continue (full agentic loop):
      Stage 1 — Capture: hide overlay → screenshot → OCR + vision
      Stage 2 — Logic:   model reads context → JSON action (with retry)
      Stage 3 — Validate: safety checks on the proposed action
      Stage 4 — Execute:  hide overlay → restore focus → execute action
    """
    progress_cb = _bridged_progress(progress_cb)
    cancel = overlay.get_cancel_event()

    progress_cb("> [Continue] Starting agentic pipeline...")

    # ── Update goal from GUI ─────────────────────────────────
    goal = overlay.get_goal()
    if goal:
        ctx_mgr.goal = goal
        progress_cb(f"> 🎯 Goal: {goal}")

    # ── Stage 1: Capture ─────────────────────────────────────
    image_path = getattr(overlay, '_uploaded_image_path', None)

    if image_path:
        progress_cb(f"> [Stage 1/4] Using uploaded image: {image_path}")
        raw = analyze_screen(progress_callback=progress_cb, image_path=image_path)
    else:
        progress_cb("> [Stage 1/4] Hiding overlay → capturing screen...")
        if cancel.is_set():
            progress_cb("> ⬛ Cancelled.")
            return
        raw = _with_hidden_overlay(
            overlay,
            fn=lambda: analyze_screen(progress_callback=progress_cb, cancel_event=cancel),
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

    action_cmd = None

    # Fast Path: Check memory bank for implicit signature match
    if memory_bank and memory_bank.is_ready:
        progress_cb("> Checking semantic snippet memory against screen...")
        match = memory_bank.find_by_screen(ocr_text)
        if match:
            progress_cb(f"> ⚡ Snippet memory hit: {match.snippet_id} ({match.confidence*100:.1f}%)")
            action_cmd = ActionCommand(
                action="type",
                target="auto-type",
                text=match.code,
                reasoning=f"Matched knowledge base template: {match.snippet_id}"
            )

    if action_cmd is None:
        progress_cb("> [Stage 2/4] Logic inference (with retry)...")
        action_cmd = get_next_action(
            ocr_text=ocr_text,
            active_window=active_window,
            vision_notes=vision_notes,
            goal_section=ctx_mgr.get_goal_section(),
            history_section=ctx_mgr.get_history_section(),
            progress_callback=progress_cb,
            cancel_event=cancel,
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

    # De-duplicate type actions: the model often repeats text already on screen
    if action_cmd.action == "type" and action_cmd.text and ocr_text:
        original_text = action_cmd.text
        deduped_text = _strip_duplication(action_cmd.text, ocr_text)
        if deduped_text != original_text:
            progress_cb(f"> Anti-duplication: stripped already-typed prefix from type text.")
            action_cmd = ActionCommand(
                action=action_cmd.action,
                target=action_cmd.target,
                text=deduped_text,
                reasoning=action_cmd.reasoning,
            )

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
    output_text = (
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
    overlay.set_output(output_text)
    progress_cb("> Pipeline complete.")

    # Push to browser
    web_bridge.push_result("continue", {
        "action": action_cmd.action,
        "target": action_cmd.target or "(none)",
        "text": action_cmd.text or "(none)",
        "reasoning": action_cmd.reasoning,
        "result": result_msg,
        "context": context_summary,
        "ocr_preview": ocr_text[:300],
    })


def _compute_continuation(ocr_text: str, suggestion: str) -> dict:
    """
    Deterministic diff-based insertion computation.

    Finds the last meaningful code line in OCR text and checks if it is a
    prefix of any line in the suggestion.  If so, returns only the missing
    suffix so the auto-type doesn't duplicate already-typed text.

    Returns a dict with:
      - is_incomplete_line: bool
      - insert_continue_line: str (suffix to append at cursor)
      - insert_new_line: str (full next line with indentation)
      - insert_full_block: str (the complete corrected block)
    """

    # ── Extract the last non-empty code line from OCR ─────────
    ocr_lines = [ln.rstrip() for ln in ocr_text.splitlines() if ln.strip()]
    last_ocr_line = ocr_lines[-1].strip() if ocr_lines else ""

    # ── Parse the suggestion text: strip headers and markdown fences
    import re as _re
    sug_lines = []
    for ln in suggestion.splitlines():
        # Skip the header line like "1. If you want to print numbers:"
        if _re.match(r"^\d+\.\s+", ln) and ":" in ln:
            continue
        # Skip markdown code fences (```python, ```, etc.)
        if _re.match(r"^\s*```", ln):
            continue
        sug_lines.append(ln)
    sug_text = "\n".join(sug_lines).strip()
    sug_code_lines = [ln for ln in sug_text.splitlines() if ln.strip()]

    # ── Determine if the last OCR line is an incomplete prefix ─
    is_incomplete = False
    continue_text = ""

    if last_ocr_line and sug_code_lines:
        # Check each suggestion line to see if the OCR line is a prefix
        for sug_line in sug_code_lines:
            sug_stripped = sug_line.strip()
            if not sug_stripped:
                continue

            # Exact prefix match: OCR has "print(" and suggestion has 'print("hello")'
            if sug_stripped.startswith(last_ocr_line) and len(sug_stripped) > len(last_ocr_line):
                is_incomplete = True
                continue_text = sug_stripped[len(last_ocr_line):]
                break

            # Fuzzy prefix: OCR might have minor noise, try stripping whitespace
            ocr_clean = last_ocr_line.replace(" ", "")
            sug_clean = sug_stripped.replace(" ", "")
            if sug_clean.startswith(ocr_clean) and len(sug_clean) > len(ocr_clean):
                is_incomplete = True
                # Map back to the original suggestion to get the right chars
                idx = len(last_ocr_line)
                # Find where the OCR part ends in the suggestion
                for i in range(len(sug_stripped)):
                    if sug_stripped[:i+1].replace(" ", "") == ocr_clean:
                        idx = i + 1
                        break
                continue_text = sug_stripped[idx:]
                break

    # ── Compute new-line insertion (with indentation) ─────────
    # Find the indentation of the last OCR line and use same or +4
    if ocr_lines:
        last_raw = ocr_lines[-1]
        indent_match = _re.match(r"^(\s*)", last_raw)
        base_indent = indent_match.group(1) if indent_match else ""

        # If last line ends with ":" → add extra indent
        if last_ocr_line.rstrip().endswith(":"):
            base_indent += "    "
    else:
        base_indent = ""

    # Find the next suggestion line that isn't already on screen
    new_line_text = ""
    if sug_code_lines:
        # Find lines in suggestion that come after what's visible
        for sug_line in sug_code_lines:
            sug_stripped = sug_line.strip()
            # Skip lines already visible on screen
            already_on_screen = any(
                sug_stripped == ocr_ln.strip()
                for ocr_ln in ocr_lines
            )
            if not already_on_screen and sug_stripped:
                new_line_text = "\n" + base_indent + sug_stripped
                break

    # ── Full block = the entire suggestion code ───────────────
    full_block = sug_text

    return {
        "is_incomplete_line": is_incomplete,
        "insert_continue_line": continue_text,
        "insert_new_line": new_line_text,
        "insert_full_block": full_block,
    }


def _strip_duplication(insert_text: str, ocr_text: str) -> str:
    """
    Post-validation: if the text to insert starts with content that is
    already the last thing on screen, strip the duplicate prefix.

    Example:
      OCR last line: 'print("'
      insert_text:   'print("hello")'
      result:        'hello")'
    """
    if not insert_text or not ocr_text:
        return insert_text

    ocr_lines = [ln.rstrip() for ln in ocr_text.splitlines() if ln.strip()]
    if not ocr_lines:
        return insert_text

    last_line = ocr_lines[-1].strip()
    insert_stripped = insert_text.strip()

    # If the insert text starts with the last OCR line, strip it
    if insert_stripped.startswith(last_line) and len(insert_stripped) > len(last_line):
        return insert_stripped[len(last_line):]

    # Check if any prefix of the insert text matches a suffix of the last OCR line
    # e.g., last_line = "for i in range(a):\n    print(" insert = "print(\"hello\")"
    for plen in range(min(len(last_line), len(insert_stripped)), 0, -1):
        if last_line.endswith(insert_stripped[:plen]):
            return insert_stripped[plen:]

    return insert_text


def _compute_remaining_code(ocr_text: str, full_block: str) -> str:
    """
    Compute only the code that hasn't been typed yet.

    Compares the full suggested code block against what's already visible
    on screen (OCR text). Returns only the lines that come AFTER
    what the user has already typed, starting from the right position.
    """
    if not full_block or not ocr_text:
        return full_block or ""

    ocr_lines = [ln.strip() for ln in ocr_text.splitlines() if ln.strip()]
    block_lines = full_block.splitlines()

    # Find the last OCR line that matches a line in the block
    last_match_idx = -1
    partial_suffix = ""

    for ocr_line in reversed(ocr_lines):
        ocr_clean = ocr_line.strip()
        if not ocr_clean:
            continue

        for i, block_line in enumerate(block_lines):
            block_clean = block_line.strip()
            if not block_clean:
                continue

            # Exact match
            if ocr_clean == block_clean:
                if i > last_match_idx:
                    last_match_idx = i
                    partial_suffix = ""
                break

            # Partial match: OCR line is a prefix of the block line
            if block_clean.startswith(ocr_clean) and len(block_clean) > len(ocr_clean):
                if i >= last_match_idx:
                    last_match_idx = i
                    partial_suffix = block_clean[len(ocr_clean):]
                break

        if last_match_idx >= 0:
            break

    if last_match_idx < 0:
        # No match found — return the entire block
        return full_block

    # Build the remaining code
    remaining_parts = []

    # If the last matched line was partial, add the suffix first
    if partial_suffix:
        remaining_parts.append(partial_suffix)

    # Add all lines after the last match
    for line in block_lines[last_match_idx + 1:]:
        remaining_parts.append(line)

    result = "\n".join(remaining_parts)

    # Ensure it starts with a newline if we're adding new lines (not completing a partial)
    if not partial_suffix and result.strip():
        result = "\n" + result

    return result


def pipeline_autotype(progress_cb: Callable, overlay: AgentOverlay) -> None:
    """
    AUTO-TYPE PIPELINE (v5 — deterministic diff, no duplication)

    Uses deterministic string matching to compute the exact insertion
    needed, rather than relying on the LLM for diff computation.
    Falls back to LLM-based computation with post-validation.
    """
    progress_cb = _bridged_progress(progress_cb)
    cancel = overlay.get_cancel_event()
    progress_cb("> [Auto-Type] Initiated...")

    # 1. Extract suggestions from existing output
    output_text = getattr(overlay, 'last_suggestions', "")
    if not output_text:
        output_text = overlay.get_output_text()

    progress_cb(f"> [Auto-Type] Checking for stored suggestions ({len(output_text)} chars found)...")

    # Extract suggestion block
    try:
        import re
        match = re.search(r"###\s*Suggestions\s*\n(.*?)(?=###|\Z)", output_text, re.IGNORECASE | re.DOTALL)
        if not match:
            # Fallback: try old prompt format
            match = re.search(r"multiple\s+correct\s+suggestions[:\s]*(.*?)(?=confidence\s+report|\Z)", output_text, re.IGNORECASE | re.DOTALL)
        if not match:
            overlay.set_output(
                "⚠ No suggestions found.\n\nPlease click 'Explain' first to generate suggestions based on your screen."
            )
            return
            
        sug_block = match.group(1)
        options = re.findall(r"^\s*(\d+)\.\s+(.*?)(?=\n\s*\d+\.|\Z)", sug_block, re.DOTALL | re.MULTILINE)
        if not options:
            raise ValueError("Could not parse options")
    except Exception as exc:
        overlay.set_output(f"⚠ Failed to parse suggestions.\n\n{exc}")
        return

    # 2. Show options to user
    prompt = "Choose what to insert:\n"
    for num, text in options:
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

    # 4. Compute insertion using DETERMINISTIC string matching (no LLM)
    if cancel.is_set(): return
    progress_cb("> Computing insertion using deterministic diff...")

    diff_result = _compute_continuation(ocr_text, selected_suggestion)

    # 5. Decide what to insert
    insert_str = ""
    comp = None  # LLM completion result, populated in fallback branch
    if diff_result["is_incomplete_line"] and diff_result["insert_continue_line"]:
        insert_str = diff_result["insert_continue_line"]
        progress_cb(f"> Line is incomplete. Continuing with: {repr(insert_str[:60])}")
    else:
        # If deterministic diff didn't find an incomplete line, try LLM as fallback
        progress_cb("> No incomplete line detected. Trying LLM fallback...")
        comp = get_autotype_insertion(ocr_text, selected_suggestion, progress_cb)

        if comp and comp.is_incomplete_line and comp.insert_continue_line:
            # Post-validate: strip any duplication the LLM might have introduced
            insert_str = _strip_duplication(comp.insert_continue_line, ocr_text)
            progress_cb(f"> LLM says incomplete line. After dedup: {repr(insert_str[:60])}")
        elif comp:
            # Line is complete — ask the user where to insert
            mode_prompt = (
                "Line appears complete. Where to insert?\n"
                "1. Continue from where I left off (only missing code)\n"
                "2. Insert full corrected block (entire code)\n\n"
                "Enter number (1-2):"
            )
            mode_choice = overlay.ask_string("Insertion Mode", mode_prompt)
            if mode_choice == "1":
                # Compute only what's missing: diff the full block against OCR
                full_block = comp.insert_full_block or diff_result.get("insert_full_block", "")
                insert_str = _compute_remaining_code(ocr_text, full_block)
                if not insert_str.strip():
                    # Fallback: try new-line insertion
                    insert_str = diff_result["insert_new_line"] or _strip_duplication(comp.insert_new_line, ocr_text)
            elif mode_choice == "2":
                insert_str = comp.insert_full_block
            else:
                progress_cb("> ⬛ Cancelled: Invalid mode choice.")
                return
        else:
            # Both deterministic and LLM failed — use deterministic new-line as last resort
            if diff_result["insert_new_line"]:
                insert_str = diff_result["insert_new_line"]
                progress_cb("> Using deterministic new-line insertion as last resort.")
            else:
                overlay.set_output("⚠ Failed to calculate insertion data.")
                return

    # Final safety: strip any remaining duplication
    insert_str = _strip_duplication(insert_str, ocr_text)

    # ── Fallback chain when insert_str is empty after dedup ───
    if not insert_str or not insert_str.strip():
        progress_cb("> Insertion empty after dedup — trying fallback strategies...")

        # Fallback 1: try deterministic new-line insertion
        if diff_result.get("insert_new_line"):
            insert_str = diff_result["insert_new_line"]
            progress_cb(f"> Fallback: using deterministic new-line: {repr(insert_str[:60])}")

        # Fallback 2: try LLM's insert_new_line (if comp exists from earlier)
        elif comp and comp.insert_new_line:
            insert_str = comp.insert_new_line
            progress_cb(f"> Fallback: using LLM new-line: {repr(insert_str[:60])}")

        # Fallback 3: try full block from either source
        elif comp and comp.insert_full_block:
            insert_str = comp.insert_full_block
            progress_cb(f"> Fallback: using LLM full block ({len(insert_str)} chars)")

        elif diff_result.get("insert_full_block"):
            insert_str = diff_result["insert_full_block"]
            progress_cb(f"> Fallback: using deterministic full block ({len(insert_str)} chars)")

        else:
            overlay.set_output("⚠ Generated insertion string is empty. Safety block.")
            return

    # 6. Confirm before typing
    confirm = overlay.ask_yes_no("Confirm Auto-Type", f"Ready to insert:\n\n{insert_str}\n\nProceed?")
    if not confirm:
        progress_cb("> ⬛ Cancelled at confirmation.")
        return

    # 7. Execute via clipboard paste
    action_cmd = ActionCommand(
        action="type",
        text=insert_str,
        target="auto-type",
        reasoning="Auto-Type context-aware insertion (deterministic diff)"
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

    # Push to browser
    web_bridge.push_result("autotype", {
        "selected": selected_suggestion,
        "inserted": insert_str,
        "result": result_msg,
    })


def pipeline_chat_autotype(progress_cb: Callable, overlay: AgentOverlay) -> None:
    """
    Chat-to-Autotype pipeline:
    1. Capture screen context (OCR).
    2. Get user's custom prompt from overlay.
    3. Query model for code/text to insert.
    4. Confirm and type.
    """
    progress_cb = _bridged_progress(progress_cb)
    cancel = overlay.get_cancel_event()

    # 1. Get user prompt
    user_prompt = overlay.get_chat_prompt()
    if not user_prompt:
        overlay.set_output("⚠ Please type what you want me to write in the 'Chat & Type' box.")
        return

    progress_cb(f"> [Chat-to-Autotype] Working on: {user_prompt[:50]}...")

    # 2. Capture context
    progress_cb("> Hiding overlay → capturing screen context...")
    raw = _with_hidden_overlay(
        overlay,
        fn=lambda: analyze_screen(progress_callback=progress_cb),
        hide_duration=0.5,
    )
    if isinstance(raw, str) and raw.startswith("ERROR:"):
        overlay.set_output(f"⚠  Vision stage failed:\n{raw}")
        return
    ocr_text, active_window, _ = raw

    # 3. Check Snippet Memory Cache (Fast path)
    if cancel.is_set(): return
    response = None
    if memory_bank and memory_bank.is_ready:
        progress_cb("> Checking semantic snippet memory...")
        match = memory_bank.find_match(user_prompt, ocr_context=ocr_text)
        if match:
            progress_cb(f"> ⚡ Snippet memory hit: {match.snippet_id} ({match.confidence*100:.1f}%)")
            response = match.code

    # 4. Query Logic Model (Slow path fallback)
    if not response:
        progress_cb("> Generating code/text (LLM fallback)...")
        from logic_agent import get_chat_autotype_response
        response = get_chat_autotype_response(
            user_prompt=user_prompt,
            ocr_text=ocr_text,
            progress_callback=progress_cb,
            cancel_event=cancel
        )

    if response.startswith("ERROR:"):
        overlay.set_output(f"⚠ Generation failed:\n{response}")
        return

    # 4. Confirm and Execute
    if cancel.is_set(): return
    preview = response[:200] + ('...' if len(response) > 200 else '')
    confirm = overlay.ask_yes_no("Confirm Generation", f"Ready to insert:\n\n{preview}\n\nProceed?")
    if not confirm:
        progress_cb("> ⬛ Cancelled at confirmation.")
        return

    action_cmd = ActionCommand(
        action="type",
        text=response,
        target="chat-autotype",
        reasoning=f"User request: {user_prompt}"
    )

    progress_cb("> Hiding overlay → restoring focus → executing...")
    def _execute_with_focus():
        time.sleep(0.7)
        return execute_action(action_cmd, progress_callback=progress_cb)

    result_msg = _with_hidden_overlay(overlay, fn=_execute_with_focus, hide_duration=0.0)

    # Record
    ctx_mgr.record_action(action="type", target="chat-autotype", text=response, reasoning=user_prompt, result=result_msg)

    overlay.set_output(
        f"Chat-to-Autotype Complete ✅\n"
        f"{'─' * 40}\n"
        f"Request: {user_prompt}\n\n"
        f"Result:\n{result_msg}"
    )
    progress_cb("> Pipeline complete.")

    # Push to browser
    web_bridge.push_result("chat-autotype", {
        "request": user_prompt,
        "result": result_msg,
    })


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
        on_autotype=lambda cb: pipeline_autotype(cb, overlay),
        on_chat_autotype=lambda cb: pipeline_chat_autotype(cb, overlay),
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
            web_bridge.push_hotkey_event("hide")
        else:
            overlay.show_overlay()
            web_bridge.push_hotkey_event("show")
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