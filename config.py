"""
config.py  (v4 — JSON-backed, typed dataclasses)
===================================================
Loads settings.json at import time and exposes every knob as a
module-level constant for backwards-compat, PLUS a typed Settings
object for new code.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_SETTINGS_PATH = Path(__file__).parent / "settings.json"

# ── Load JSON ─────────────────────────────────────────────────

def _load_settings_file() -> dict:
    if _SETTINGS_PATH.exists():
        with open(_SETTINGS_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh) or {}
    logger.warning("settings.json not found — using defaults.")
    return {}

_RAW = _load_settings_file()

# ── Typed dataclasses ─────────────────────────────────────────

@dataclass
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    timeout: int = 120
    max_retries: int = 3
    retry_delay: float = 2.0
    health_check_on_start: bool = True

    @property
    def api_generate(self) -> str:
        return f"{self.base_url}/api/generate"

    @property
    def api_chat(self) -> str:
        return f"{self.base_url}/api/chat"

    @property
    def api_tags(self) -> str:
        return f"{self.base_url}/api/tags"


@dataclass
class ModelsConfig:
    vision: str = "llava-phi3"
    logic: str = "qwen2.5-coder:1.5b"
    keep_alive: int = 0


@dataclass
class CaptureConfig:
    quality: int = 85
    max_width: int = 1920
    format: str = "JPEG"
    ocr_enabled: bool = True
    ocr_psm: int = 3
    ocr_lang: str = "eng"
    ocr_confidence_threshold: int = 30
    tesseract_cmd: str = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    ocr_preprocess: bool = True


@dataclass
class SafetyConfig:
    max_type_length: int = 500
    require_confirm_for: List[str] = field(default_factory=lambda: ["open"])
    blocked_hotkeys: List[str] = field(
        default_factory=lambda: ["alt+f4", "ctrl+alt+delete", "ctrl+alt+del"]
    )
    blocked_commands: List[str] = field(
        default_factory=lambda: ["format", "del /s", "rd /s", "rmdir", "shutdown", "restart"]
    )
    allowed_scroll_directions: List[str] = field(
        default_factory=lambda: ["up", "down", "left", "right"]
    )


@dataclass
class ContextConfig:
    max_history: int = 10
    include_history_in_prompt: bool = True
    default_goal: str = ""


@dataclass
class GuiColors:
    bg_primary: str = "#0D0D1A"
    bg_secondary: str = "#12122A"
    accent_1: str = "#7B2FBE"
    accent_2: str = "#4A90E2"
    text_primary: str = "#E8E8F0"
    text_dim: str = "#8888AA"
    terminal_bg: str = "#080810"
    terminal_text: str = "#00FF41"
    terminal_dim: str = "#005C18"
    terminal_err: str = "#FF4444"
    btn_analyze: str = "#5B2C8D"
    btn_explain: str = "#1A5276"
    btn_continue: str = "#145A32"
    btn_text: str = "#FFFFFF"
    output_bg: str = "#F8F8FF"
    output_text: str = "#1A1A2E"


@dataclass
class GuiFonts:
    ui_family: str = "Segoe UI"
    terminal_family: str = "Consolas"
    size_title: int = 14
    size_body: int = 12
    size_terminal: int = 11
    size_button: int = 12


@dataclass
class GuiConfig:
    width: int = 720
    height: int = 640
    alpha: float = 0.97
    appearance: str = "dark"
    color_theme: str = "blue"
    colors: GuiColors = field(default_factory=GuiColors)
    fonts: GuiFonts = field(default_factory=GuiFonts)


@dataclass
class Settings:
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    hotkey: str = "ctrl+alt+space"
    gui: GuiConfig = field(default_factory=GuiConfig)


def _build_settings(raw: dict) -> Settings:
    """Construct Settings from the raw YAML dict with safe defaults."""
    s = Settings()

    # Ollama
    o = raw.get("ollama", {})
    s.ollama = OllamaConfig(
        base_url=o.get("base_url", s.ollama.base_url),
        timeout=o.get("timeout", s.ollama.timeout),
        max_retries=o.get("max_retries", s.ollama.max_retries),
        retry_delay=o.get("retry_delay", s.ollama.retry_delay),
        health_check_on_start=o.get("health_check_on_start", s.ollama.health_check_on_start),
    )

    # Models
    m = raw.get("models", {})
    s.models = ModelsConfig(
        vision=m.get("vision", s.models.vision),
        logic=m.get("logic", s.models.logic),
        keep_alive=m.get("keep_alive", s.models.keep_alive),
    )

    # Capture
    c = raw.get("capture", {})
    s.capture = CaptureConfig(
        quality=c.get("quality", s.capture.quality),
        max_width=c.get("max_width", s.capture.max_width),
        format=c.get("format", s.capture.format),
        ocr_enabled=c.get("ocr_enabled", s.capture.ocr_enabled),
        ocr_psm=c.get("ocr_psm", s.capture.ocr_psm),
        ocr_lang=c.get("ocr_lang", s.capture.ocr_lang),
        ocr_confidence_threshold=c.get("ocr_confidence_threshold", s.capture.ocr_confidence_threshold),
        tesseract_cmd=c.get("tesseract_cmd", s.capture.tesseract_cmd),
        ocr_preprocess=c.get("ocr_preprocess", s.capture.ocr_preprocess),
    )

    # Safety
    sf = raw.get("safety", {})
    s.safety = SafetyConfig(
        max_type_length=sf.get("max_type_length", s.safety.max_type_length),
        require_confirm_for=sf.get("require_confirm_for", s.safety.require_confirm_for),
        blocked_hotkeys=sf.get("blocked_hotkeys", s.safety.blocked_hotkeys),
        blocked_commands=sf.get("blocked_commands", s.safety.blocked_commands),
        allowed_scroll_directions=sf.get("allowed_scroll_directions", s.safety.allowed_scroll_directions),
    )

    # Context
    cx = raw.get("context", {})
    s.context = ContextConfig(
        max_history=cx.get("max_history", s.context.max_history),
        include_history_in_prompt=cx.get("include_history_in_prompt", s.context.include_history_in_prompt),
        default_goal=cx.get("default_goal", s.context.default_goal),
    )

    # Hotkey
    s.hotkey = raw.get("hotkey", s.hotkey)

    # GUI
    g = raw.get("gui", {})
    gc = g.get("colors", {})
    gf = g.get("fonts", {})

    gui_colors = GuiColors(
        bg_primary=gc.get("bg_primary", s.gui.colors.bg_primary),
        bg_secondary=gc.get("bg_secondary", s.gui.colors.bg_secondary),
        accent_1=gc.get("accent_1", s.gui.colors.accent_1),
        accent_2=gc.get("accent_2", s.gui.colors.accent_2),
        text_primary=gc.get("text_primary", s.gui.colors.text_primary),
        text_dim=gc.get("text_dim", s.gui.colors.text_dim),
        terminal_bg=gc.get("terminal_bg", s.gui.colors.terminal_bg),
        terminal_text=gc.get("terminal_text", s.gui.colors.terminal_text),
        terminal_dim=gc.get("terminal_dim", s.gui.colors.terminal_dim),
        terminal_err=gc.get("terminal_err", s.gui.colors.terminal_err),
        btn_analyze=gc.get("btn_analyze", s.gui.colors.btn_analyze),
        btn_explain=gc.get("btn_explain", s.gui.colors.btn_explain),
        btn_continue=gc.get("btn_continue", s.gui.colors.btn_continue),
        btn_text=gc.get("btn_text", s.gui.colors.btn_text),
        output_bg=gc.get("output_bg", s.gui.colors.output_bg),
        output_text=gc.get("output_text", s.gui.colors.output_text),
    )
    gui_fonts = GuiFonts(
        ui_family=gf.get("ui_family", s.gui.fonts.ui_family),
        terminal_family=gf.get("terminal_family", s.gui.fonts.terminal_family),
        size_title=gf.get("size_title", s.gui.fonts.size_title),
        size_body=gf.get("size_body", s.gui.fonts.size_body),
        size_terminal=gf.get("size_terminal", s.gui.fonts.size_terminal),
        size_button=gf.get("size_button", s.gui.fonts.size_button),
    )

    s.gui = GuiConfig(
        width=g.get("width", s.gui.width),
        height=g.get("height", s.gui.height),
        alpha=g.get("alpha", s.gui.alpha),
        appearance=g.get("appearance", s.gui.appearance),
        color_theme=g.get("color_theme", s.gui.color_theme),
        colors=gui_colors,
        fonts=gui_fonts,
    )

    return s


# ── Singleton ─────────────────────────────────────────────────

settings = _build_settings(_RAW)


# ── Prompts ───────────────────────────────────────────────────
# Task-agnostic: covers coding, documenting, browsing, and general use.

VISION_ANALYZE_PROMPT_WITH_OCR: str = (
    "You are a computer-vision assistant analyzing a desktop screenshot.\n"
    "The following text was extracted directly from the screen using OCR "
    "(this is ground truth — trust it over anything you read in the image):\n\n"
    "=== OCR EXTRACTED TEXT ===\n"
    "{ocr_text}\n"
    "=== END OCR TEXT ===\n\n"
    "Active window: {active_window}\n\n"
    "Describe ONLY:\n"
    "1. The type of application (code editor, browser, word processor, terminal, file manager, etc.)\n"
    "2. The layout — where text, menus, toolbars, and panels appear on screen\n"
    "3. Any UI elements visible (buttons, dialogs, tabs, cursor position, selections)\n"
    "4. What task the user appears to be performing\n\n"
    "Do NOT re-read or re-interpret the text content — the OCR above is exact.\n"
    "Do NOT describe any floating overlay window if visible."
)

VISION_ANALYZE_PROMPT: str = (
    "You are a computer-vision assistant. Describe every UI element visible on this "
    "screen: application name, any text or code visible (quote it exactly), "
    "open files, menus, dialogs, and what the user appears to be working on. "
    "Ignore any small floating assistant overlay window."
)

VISION_EXPLAIN_PROMPT_WITH_OCR: str = (
    "You are a high-precision AI system designed to analyze on-screen content with ZERO hallucination and MAXIMUM grounding.\n\n"
    "Your mission:\n"
    "* Extract ONLY what is truly visible\n"
    "* Ignore noise\n"
    "* NEVER assume missing content\n"
    "* Provide accurate reasoning and honest confidence scores\n\n"
    "--- CORE PRINCIPLE (NON-NEGOTIABLE) ---\n"
    '"DO NOT INVENT. DO NOT ASSUME. DO NOT OVERCONFIDENTLY CLAIM."\n'
    "If something is incomplete → SAY IT IS INCOMPLETE.\n\n"
    "--- EXTRACTED DATA ---\n"
    "=== SCREEN TEXT ===\n"
    "{ocr_text}\n"
    "=== END ===\n"
    "Active window: {active_window}\n\n"
    "--- SYSTEM PIPELINE (STRICT ORDER) ---\n"
    "STEP 1 — RAW TEXT EXTRACTION\n"
    "* Extract text EXACTLY as visible. Preserve formatting and structure. DO NOT fix anything.\n\n"
    "STEP 2 — NOISE DETECTION (CRITICAL)\n"
    "* Identify corrupted or irrelevant text (e.g. random symbols like © %IMP, broken words, UI artifacts).\n"
    "* Mark as: [NOISE]. IMPORTANT: NEVER interpret noise as code.\n\n"
    "STEP 3 — SIGNAL ISOLATION\n"
    "* Split into: [VALID TEXT / CODE] and [NOISE].\n"
    "* ONLY use VALID TEXT for reasoning.\n\n"
    "STEP 4 — STRUCTURAL VALIDATION\n"
    "* Check: Are variables defined? Are loops complete? Are statements finished?\n"
    "* RULE: If a loop has no body → MARK AS INCOMPLETE. If a statement is cut → MARK AS INCOMPLETE.\n"
    "* DO NOT FIX — ONLY REPORT.\n\n"
    "STEP 5 — RAG PATTERN MATCHING (REAL)\n"
    "* Match patterns explicitly. Example Detected: `for i in range(a)` → RAG INSIGHT: Pattern: Python for-loop. Purpose: iteration over range. Common issue: missing loop body.\n"
    "* IMPORTANT: Be SPECIFIC. NO generic 'retrieved from dataset'.\n\n"
    "STEP 6 — CONTROLLED EXPLANATION\n"
    "* Explain ONLY based on VALID TEXT. If incomplete, clearly say: \"This code is incomplete and cannot run as-is\".\n"
    "* DO NOT invent missing lines or assume intent beyond evidence.\n\n"
    "STEP 7 — MULTI-SUGGESTION ENGINE (MANDATORY)\n"
    "* After explanation, ALWAYS provide multiple possible correct code examples.\n"
    "* Minimum: 3 suggestions, each reflecting a DIFFERENT possible intent.\n"
    "* Build suggestions ONLY on valid code detected. DO NOT copy incomplete code; FIX it.\n"
    "* Cover different use cases: printing values, printing text, empty loop, user input.\n"
    "* FORMAT (STRICT):\n"
    "  MULTIPLE CORRECT SUGGESTIONS:\n"
    "  1. If you want to print numbers:\n"
    "     a = 10\n"
    "     for i in range(a):\n"
    "         print(i)\n"
    "  2. If you want to print a message:\n"
    "     a = 10\n"
    "     for i in range(a):\n"
    "         print(\"Hello World\")\n"
    "  3. If you want to print the same number:\n"
    "     a = 10\n"
    "     for i in range(a):\n"
    "         print(a)\n"
    "  4. If you want an empty loop:\n"
    "     a = 10\n"
    "     for i in range(a):\n"
    "         pass\n"
    "* IMPORTANT RULES:\n"
    "  * Suggestions must ALWAYS appear. Do NOT skip even if code is incomplete.\n"
    "  * Suggestions should FIX the detected issue.\n"
    "  * Keep them simple, correct, runnable, and beginner-friendly.\n\n"
    "STEP 8 — CONFIDENCE CALIBRATION (STRICT)\n"
    "* Start at 100% and reduce:\n"
    "  * -20% if noise exists\n"
    "  * -20% if code is incomplete\n"
    "  * -10% if ambiguity exists\n"
    "* RULES: NEVER give 100% if noise exists OR code is incomplete.\n"
    "* FINAL FORMAT:\n"
    "  Confidence Report:\n"
    "  * Exact Text on Screen: XX%\n"
    "  * Explanation Accuracy: XX%\n\n"
    "--- FORBIDDEN BEHAVIORS ---\n"
    "* ❌ Do NOT say 'code is clean' unless perfect\n"
    "* ❌ Do NOT fix code silently\n"
    "* ❌ Do NOT hallucinate missing content\n"
    "* ❌ Do NOT treat noise as meaningful\n"
    "* ❌ Do NOT give inflated confidence\n\n"
    "--- FINAL OUTPUT STRUCTURE (MANDATORY) ---\n"
    "1. RAW EXTRACTED TEXT\n"
    "2. NOISE (if any)\n"
    "3. VALID CODE\n"
    "4. ISSUES DETECTED\n"
    "5. RAG INSIGHTS\n"
    "6. EXPLANATION\n"
    "7. MULTIPLE CORRECT SUGGESTIONS\n"
    "8. CONFIDENCE REPORT\n\n"
    "--- FINAL GOAL ---\n"
    "Create a system that behaves like: \"A highly disciplined expert who only trusts visible data, flags uncertainty, and never makes unjustified claims\"\n"
)

VISION_EXPLAIN_PROMPT: str = (
    "You are a high-precision AI system designed to analyze on-screen content with ZERO hallucination and MAXIMUM grounding.\n\n"
    "Your mission:\n"
    "* Extract ONLY what is truly visible\n"
    "* Ignore noise\n"
    "* NEVER assume missing content\n"
    "* Provide accurate reasoning and honest confidence scores\n\n"
    "--- CORE PRINCIPLE (NON-NEGOTIABLE) ---\n"
    '"DO NOT INVENT. DO NOT ASSUME. DO NOT OVERCONFIDENTLY CLAIM."\n'
    "If something is incomplete → SAY IT IS INCOMPLETE.\n\n"
    "--- SYSTEM PIPELINE (STRICT ORDER) ---\n"
    "STEP 1 — RAW TEXT EXTRACTION\n"
    "* Extract text EXACTLY as visible. Preserve formatting and structure. DO NOT fix anything.\n\n"
    "STEP 2 — NOISE DETECTION (CRITICAL)\n"
    "* Identify corrupted or irrelevant text (e.g. random symbols like © %IMP, broken words, UI artifacts).\n"
    "* Mark as: [NOISE]. IMPORTANT: NEVER interpret noise as code.\n\n"
    "STEP 3 — SIGNAL ISOLATION\n"
    "* Split into: [VALID TEXT / CODE] and [NOISE].\n"
    "* ONLY use VALID TEXT for reasoning.\n\n"
    "STEP 4 — STRUCTURAL VALIDATION\n"
    "* Check: Are variables defined? Are loops complete? Are statements finished?\n"
    "* RULE: If a loop has no body → MARK AS INCOMPLETE. If a statement is cut → MARK AS INCOMPLETE.\n"
    "* DO NOT FIX — ONLY REPORT.\n\n"
    "STEP 5 — RAG PATTERN MATCHING (REAL)\n"
    "* Match patterns explicitly. Example Detected: `for i in range(a)` → RAG INSIGHT: Pattern: Python for-loop. Purpose: iteration over range. Common issue: missing loop body.\n"
    "* IMPORTANT: Be SPECIFIC. NO generic 'retrieved from dataset'.\n\n"
    "STEP 6 — CONTROLLED EXPLANATION\n"
    "* Explain ONLY based on VALID TEXT. If incomplete, clearly say: \"This code is incomplete and cannot run as-is\".\n"
    "* DO NOT invent missing lines or assume intent beyond evidence.\n\n"
    "STEP 7 — MULTI-SUGGESTION ENGINE (MANDATORY)\n"
    "* After explanation, ALWAYS provide multiple possible correct code examples.\n"
    "* Minimum: 3 suggestions, each reflecting a DIFFERENT possible intent.\n"
    "* Build suggestions ONLY on valid code detected. DO NOT copy incomplete code; FIX it.\n"
    "* Cover different use cases: printing values, printing text, empty loop, user input.\n"
    "* FORMAT (STRICT):\n"
    "  MULTIPLE CORRECT SUGGESTIONS:\n"
    "  1. If you want to print numbers:\n"
    "     a = 10\n"
    "     for i in range(a):\n"
    "         print(i)\n"
    "  2. If you want to print a message:\n"
    "     a = 10\n"
    "     for i in range(a):\n"
    "         print(\"Hello World\")\n"
    "  3. If you want to print the same number:\n"
    "     a = 10\n"
    "     for i in range(a):\n"
    "         print(a)\n"
    "  4. If you want an empty loop:\n"
    "     a = 10\n"
    "     for i in range(a):\n"
    "         pass\n"
    "* IMPORTANT RULES:\n"
    "  * Suggestions must ALWAYS appear. Do NOT skip even if code is incomplete.\n"
    "  * Suggestions should FIX the detected issue.\n"
    "  * Keep them simple, correct, runnable, and beginner-friendly.\n\n"
    "STEP 8 — CONFIDENCE CALIBRATION (STRICT)\n"
    "* Start at 100% and reduce:\n"
    "  * -20% if noise exists\n"
    "  * -20% if code is incomplete\n"
    "  * -10% if ambiguity exists\n"
    "* RULES: NEVER give 100% if noise exists OR code is incomplete.\n"
    "* FINAL FORMAT:\n"
    "  Confidence Report:\n"
    "  * Exact Text on Screen: XX%\n"
    "  * Explanation Accuracy: XX%\n\n"
    "--- FORBIDDEN BEHAVIORS ---\n"
    "* ❌ Do NOT say 'code is clean' unless perfect\n"
    "* ❌ Do NOT fix code silently\n"
    "* ❌ Do NOT hallucinate missing content\n"
    "* ❌ Do NOT treat noise as meaningful\n"
    "* ❌ Do NOT give inflated confidence\n\n"
    "--- FINAL OUTPUT STRUCTURE (MANDATORY) ---\n"
    "1. RAW EXTRACTED TEXT\n"
    "2. NOISE (if any)\n"
    "3. VALID CODE\n"
    "4. ISSUES DETECTED\n"
    "5. RAG INSIGHTS\n"
    "6. EXPLANATION\n"
    "7. MULTIPLE CORRECT SUGGESTIONS\n"
    "8. CONFIDENCE REPORT\n\n"
    "--- FINAL GOAL ---\n"
    "Create a system that behaves like: \"A highly disciplined expert who only trusts visible data, flags uncertainty, and never makes unjustified claims\"\n"
)

# ── Logic / Action Agent ──────────────────────────────────────

LOGIC_SYSTEM_PROMPT: str = """You are an AI desktop assistant that helps users with ANY task on their computer.
Your ONLY output must be a single raw JSON object — no markdown, no explanation, no preamble.

JSON schema (strict):
{
  "action": "<click|type|scroll|hotkey|open|wait|none>",
  "target": "<element description, 'x,y' pixel coordinates, key combo, or app name>",
  "text": "<exact text to type if action is type, else empty string>",
  "reasoning": "<one sentence explanation>"
}

ACTION RULES:

type — Use when text needs to be entered (code completion, document writing, form filling, search queries).
  • "text" must contain ONLY the NEW characters to add — never repeat what is already on screen.
  • For code: type only the missing/next part (closing bracket, next line, etc.)
  • For documents: type only the continuation text
  • NEVER re-type text that is already visible

click — Use when a specific UI element needs to be interacted with (buttons, links, tabs, menus).
  • Use x,y coordinates if visible, or describe the element

scroll — Use when content is partially visible and needs scrolling to see more.
  • target: "up", "down", "left", or "right"

hotkey — Use for keyboard shortcuts (save, undo, copy, paste, run, new tab, etc.)
  • target: key combo like "ctrl+s", "ctrl+z", "ctrl+shift+p"

open — Use when a new application needs to be launched.

wait — Use when the system needs time (app loading, file saving, page rendering).
  • target: number of seconds to wait (e.g. "2")

none — Use when the screen is in a good state and nothing needs to be done.

Output ONLY the raw JSON. Nothing else."""

LOGIC_CONTINUE_PROMPT_TEMPLATE: str = (
    "=== EXACT SCREEN TEXT (from OCR — this is ground truth) ===\n"
    "{ocr_text}\n"
    "=== END OCR TEXT ===\n\n"
    "Active application: {active_window}\n\n"
    "Vision model notes (layout context — do NOT use for text content):\n"
    "{vision_notes}\n\n"
    "{goal_section}"
    "{history_section}"
    "Task: Examine the OCR text and the active application above.\n"
    "Determine the single best next action to help the user.\n"
    "Consider: Is there incomplete code? Unsaved work? A dialog waiting for input? "
    "A document that needs continuation? A form to fill?\n"
    "If nothing needs to be done, use action=none.\n"
    "Respond with the JSON object only."
)

AUTOTYPE_INSERT_PROMPT: str = """You are a precise context-aware auto-completion engine.
You will receive the CURRENT extracted OCR text of the user's screen (the ground truth of what is visible) and the user's SELECTED SUGGESTION of what they want to insert.
Your task is to analyze the OCR text, find the EXACT location of the cursor (often the end of the last line of code or a partially finished statement), and produce the exact missing characters needed to fulfill the suggestion.

=== CURRENT OCR TEXT ===
{ocr_text}
=== END OCR TEXT ===

User's Selected Suggestion to Insert:
{suggestion}

You must return a raw JSON object with NO markdown padding and NO explanations.
Schema:
{{
  "is_incomplete_line": <boolean true if the last meaningful line is partially typed and needs completion>,
  "insert_continue_line": "<exact characters needed to complete the current line, DO NOT repeat already typed text>",
  "insert_new_line": "<exact characters to insert if starting on a fresh new line, including proper indentation>",
  "insert_full_block": "<the complete correct code block if the user wants to just paste the whole thing>"
}}

CRITICAL RULE: "insert_continue_line" MUST NOT duplicate what is already visible on the screen. If the screen has `print("`, the string should be `Hello")` and NEVER `print("Hello")`.

Return ONLY the raw JSON object."""