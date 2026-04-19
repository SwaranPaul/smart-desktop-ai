"""
logic_agent.py  (v4 — robust JSON parsing, retry, goal-aware)
==============================================================
Changes from v3
----------------
* FIXED: JSON sanitizer no longer crashes on valid JSON that has
  extra whitespace or line breaks (the v3 bug that killed valid
  {"action":"none"} responses)
* Retry: if the model outputs bad JSON, re-prompt once with the
  error message so it can self-correct
* Uses ollama_client.py for resilient communication
* Goal-aware: includes user's goal and action history in prompts
* Added "wait" action type for multi-step workflows
"""

from __future__ import annotations

import json
import logging
import re
from typing import Callable, Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from config import (
    settings,
    LOGIC_SYSTEM_PROMPT,
    LOGIC_CONTINUE_PROMPT_TEMPLATE,
    AUTOTYPE_INSERT_PROMPT,
)
from ollama_client import generate, OllamaError

logger = logging.getLogger(__name__)

MODELS = settings.models


# ── Pydantic schema ───────────────────────────────────────────

class ActionCommand(BaseModel):
    action: Literal["click", "type", "scroll", "hotkey", "open", "wait", "none"] = Field(
        description="Action to perform."
    )
    target: str = Field(default="", description="Element, coords, key combo, or wait seconds.")
    text: str = Field(default="", description="Text to type (action==type only).")
    reasoning: str = Field(default="", description="One-sentence reason.")

    model_config = {"extra": "ignore"}


class AutoTypeCompletion(BaseModel):
    is_incomplete_line: bool = Field(description="True if last line is incomplete")
    insert_continue_line: str = Field(description="String to complete current line")
    insert_new_line: str = Field(description="String to insert on a new line")
    insert_full_block: str = Field(description="Full block to insert")

    model_config = {"extra": "ignore"}


# ── JSON sanitiser ────────────────────────────────────────────

def sanitize_json(raw: str) -> str:
    """
    Clean up common small-model JSON formatting mistakes.

    Steps:
      1. Strip whitespace and markdown code fences
      2. Extract the FIRST complete { ... } block
      3. Fix single→double quotes via state machine
      4. Remove trailing commas before } or ]
      5. Replace Python literals (None, True, False)

    The v3 bug was here: the regex-based extraction silently failed
    when the JSON had internal newlines or whitespace. Fixed by using
    a brace-depth counter instead of simple find/rfind.
    """
    s = raw.strip()

    # Strip markdown fences
    s = re.sub(r"```(?:json)?\s*", "", s)
    s = re.sub(r"```", "", s).strip()

    # Extract first { ... } block using brace depth counting
    # This correctly handles nested braces and doesn't choke on whitespace
    s = _extract_json_object(s)

    # Fix quotes
    s = _fix_quotes(s)

    # Remove trailing commas
    s = re.sub(r",\s*([}\]])", r"\1", s)

    # Python → JSON literals
    s = re.sub(r"\bNone\b", "null", s)
    s = re.sub(r"\bTrue\b", "true", s)
    s = re.sub(r"\bFalse\b", "false", s)

    return s


def _extract_json_object(s: str) -> str:
    """
    Extract the first complete JSON object from a string using
    brace-depth counting. Much more robust than find/rfind.
    """
    start = s.find("{")
    if start == -1:
        raise ValueError(f"No '{{' found in output: {repr(s[:120])}")

    depth = 0
    in_string = False
    escape = False
    end = -1

    for i in range(start, len(s)):
        ch = s[i]

        if escape:
            escape = False
            continue

        if ch == "\\":
            if in_string:
                escape = True
            continue

        if ch == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break

    if end == -1:
        raise ValueError(f"No matching '}}' found in output: {repr(s[:120])}")

    return s[start:end + 1]


def _fix_quotes(s: str) -> str:
    """State-machine single→double quote fixer that handles apostrophes."""
    result = []
    in_str = False
    q_ch = None
    i = 0
    while i < len(s):
        ch = s[i]
        if not in_str:
            if ch in ('"', "'"):
                in_str = True
                q_ch = ch
                result.append('"')
            else:
                result.append(ch)
        else:
            if ch == "\\":
                result.append(ch)
                i += 1
                if i < len(s):
                    result.append(s[i])
            elif ch == q_ch:
                in_str = False
                result.append('"')
            elif ch == '"' and q_ch == "'":
                # Escape internal double quotes when converting ' delimited string
                result.append('\\"')
            else:
                result.append(ch)
        i += 1
    return "".join(result)


# ── Parse with retry ─────────────────────────────────────────

def _parse_action(raw_text: str, emit: Callable) -> Optional[ActionCommand]:
    """
    Try to parse raw model output into an ActionCommand.
    Returns None if parsing fails.
    """
    emit(f"> Raw model output ({len(raw_text)} chars).")

    # Sanitise
    emit("> Sanitising JSON output...")
    try:
        sanitized = sanitize_json(raw_text)
    except ValueError as exc:
        emit(f"> JSON extraction failed — {exc}")
        logger.warning("Unsanitisable output:\n%s", raw_text)
        return None

    # Parse and validate
    emit("> Validating schema with Pydantic...")
    try:
        cmd = ActionCommand.model_validate(json.loads(sanitized))
        emit(f"> Action validated: [{cmd.action}] → {repr(cmd.target)}")
        return cmd
    except json.JSONDecodeError as exc:
        emit(f"> JSON parse failed — {exc}")
        logger.warning("Failed JSON:\n%s\nOriginal:\n%s", sanitized, raw_text)
        return None
    except ValidationError as exc:
        emit(f"> Pydantic validation failed ({exc.error_count()} errors).")
        for e in exc.errors():
            emit(f"  • {e['loc']} → {e['msg']}")
        return None


# ── Ollama query ──────────────────────────────────────────────

def query_logic_model(
    user_prompt: str,
    progress_callback: Optional[Callable[[str], None]] = None,
    cancel_event=None,
) -> Optional[ActionCommand]:
    """
    Query the logic model and return a validated ActionCommand or None.

    Includes one retry: if the first response can't be parsed, we send
    a corrective prompt asking the model to fix its output.
    """

    def _emit(msg: str) -> None:
        logger.debug(msg)
        if progress_callback:
            progress_callback(msg)

    # ── Attempt 1 ────────────────────────────────────────────
    _emit(f"> Loading logic model [{MODELS.logic}]...")
    try:
        raw_text = generate(
            model=MODELS.logic,
            prompt=user_prompt,
            system=LOGIC_SYSTEM_PROMPT,
            temperature=0.05,
            top_p=0.9,
            num_predict=400,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
    except OllamaError as exc:
        _emit(f"> ERROR: {exc}")
        return None

    cmd = _parse_action(raw_text, _emit)
    if cmd is not None:
        return cmd

    # ── Attempt 2: corrective retry ──────────────────────────
    _emit("> First attempt failed — retrying with correction prompt...")
    retry_prompt = (
        "Your previous output was not valid JSON. Here is what you produced:\n\n"
        f"{raw_text[:500]}\n\n"
        "Please try again. Output ONLY a single JSON object with these keys: "
        "action, target, text, reasoning. Nothing else."
    )

    try:
        raw_text_2 = generate(
            model=MODELS.logic,
            prompt=retry_prompt,
            system=LOGIC_SYSTEM_PROMPT,
            temperature=0.05,
            top_p=0.9,
            num_predict=400,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
    except OllamaError as exc:
        _emit(f"> ERROR on retry: {exc}")
        return None

    cmd2 = _parse_action(raw_text_2, _emit)
    if cmd2 is not None:
        _emit("> Retry succeeded!")
        return cmd2

    _emit("> Both attempts failed — giving up.")
    return None


# ── Public API ────────────────────────────────────────────────

def get_next_action(
    ocr_text: str,
    active_window: str,
    vision_notes: str,
    goal_section: str = "",
    history_section: str = "",
    progress_callback: Optional[Callable[[str], None]] = None,
    cancel_event=None,
) -> Optional[ActionCommand]:
    """
    Decide the next action given the full screen context.

    Parameters
    ----------
    ocr_text        : exact text extracted by Tesseract (ground truth)
    active_window   : OS window title
    vision_notes    : layout description from llava-phi3
    goal_section    : formatted goal from context_manager
    history_section : formatted action history from context_manager
    progress_callback : forwarded to query_logic_model
    cancel_event    : threading.Event for cancellation support
    """
    user_prompt = LOGIC_CONTINUE_PROMPT_TEMPLATE.format(
        ocr_text=ocr_text or "(OCR not available)",
        active_window=active_window or "Unknown",
        vision_notes=vision_notes or "(no vision notes)",
        goal_section=goal_section,
        history_section=history_section,
    )
    return query_logic_model(user_prompt, progress_callback, cancel_event=cancel_event)


def get_autotype_insertion(
    ocr_text: str,
    suggestion: str,
    progress_callback: Optional[Callable[[str], None]] = None,
    cancel_event=None,
) -> Optional[AutoTypeCompletion]:
    """
    Calculate precise insertion strings for Auto-Type using the logic model.
    """
    def _emit(msg: str) -> None:
        logger.debug(msg)
        if progress_callback:
            progress_callback(msg)

    prompt = AUTOTYPE_INSERT_PROMPT.format(ocr_text=ocr_text, suggestion=suggestion)
    _emit(f"> Requesting auto-type insertion calc from [{MODELS.logic}]...")

    try:
        raw_text = generate(
            model=MODELS.logic,
            prompt=prompt,
            temperature=0.05,
            top_p=0.9,
            num_predict=300,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
    except OllamaError as exc:
        _emit(f"> ERROR: {exc}")
        return None

    try:
        sanitized = sanitize_json(raw_text)
        comp = AutoTypeCompletion.model_validate(json.loads(sanitized))
        _emit("> Auto-Type completion validated successfully.")
        return comp
    except Exception as exc:
        _emit(f"> Auto-Type completion parse failed: {exc}")
        logger.warning(f"Failed to parse AutoType JSON: {raw_text}")
        return None


def get_chat_autotype_response(
    user_prompt: str,
    ocr_text: str,
    progress_callback: Optional[Callable[[str], None]] = None,
    cancel_event=None,
) -> str:
    """
    Get raw code/text from the AI model based on the user's specific chat-to-autotype prompt.
    """
    from config import CHAT_AUTOTYPE_PROMPT

    def _emit(msg: str) -> None:
        logger.debug(msg)
        if progress_callback:
            progress_callback(msg)

    prompt = CHAT_AUTOTYPE_PROMPT.format(ocr_text=ocr_text, user_prompt=user_prompt)
    _emit(f"> Requesting chat-to-autotype response from [{MODELS.logic}]...")

    try:
        response = generate(
            model=MODELS.logic,
            prompt=prompt,
            temperature=0.1,
            num_predict=800,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
        # Remove any leading/trailing code fences if the model failed to follow instructions
        cleaned = re.sub(r"^```[\w]*\n", "", response.strip())
        cleaned = re.sub(r"\n```$", "", cleaned)
        return cleaned.strip()
    except OllamaError as exc:
        _emit(f"> ERROR: {exc}")
        return f"ERROR: {exc}"