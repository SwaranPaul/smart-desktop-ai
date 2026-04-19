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
    timeout: int = 300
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
    vision: str = "moondream"
    logic: str = "phi3"
    keep_alive: int = 300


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
class SnippetMemoryConfig:
    enabled: bool = True
    knowledge_path: str = "knowledge_base.yaml"
    match_threshold: float = 0.25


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
    snippet_memory: SnippetMemoryConfig = field(default_factory=SnippetMemoryConfig)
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

    # Snippet Memory
    sm = raw.get("snippet_memory", {})
    s.snippet_memory = SnippetMemoryConfig(
        enabled=sm.get("enabled", s.snippet_memory.enabled),
        knowledge_path=sm.get("knowledge_path", s.snippet_memory.knowledge_path),
        match_threshold=sm.get("match_threshold", s.snippet_memory.match_threshold),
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
    "You are a code explanation assistant. The user's active window is: {active_window}\n\n"
    "Below is OCR text extracted from the screen. WARNING: This text may contain noise "
    "from taskbar icons, browser tabs, file explorer, and other UI elements. "
    "IGNORE any text that is clearly NOT code (random symbols, tab titles, file names, "
    "single letters, UI fragments). Focus ONLY on lines that look like real code.\n\n"
    "=== SCREEN TEXT ===\n"
    "{ocr_text}\n"
    "=== END ===\n\n"
    "Respond with EXACTLY this format:\n\n"
    "### Code Detected\n"
    "Show only the actual code lines you identified (ignore noise).\n\n"
    "### Explanation\n"
    "What this code does in 2-3 sentences.\n\n"
    "### Issues\n"
    "Any problems found (incomplete code, syntax errors, missing parts).\n\n"
    "### Suggestions\n"
    "1. Complete the code with the print body filled in:\n"
    "[provide the full corrected code here]\n"
    "2. Add an else branch for the opposite condition:\n"
    "[provide code with else added]\n"
    "3. Any other improvement:\n"
    "[provide improved code]\n\n"
    "IMPORTANT: Each numbered suggestion MUST include actual working code. "
    "Do not just describe what to do — show the code."
)

VISION_EXPLAIN_PROMPT: str = (
    "You are a code explanation assistant. Look at this screenshot and provide:\n"
    "1. What is visible on screen\n"
    "2. Any code or text detected\n"
    "3. A clear explanation\n"
    "4. 2-3 suggestions if code is incomplete\n\n"
    "Be concise. Only describe what is actually visible."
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
type — Use when text needs to be entered. "text" must contain ONLY the NEW characters to add. 
click — Use to interact with UI buttons, links, tabs.
scroll — target: "up", "down", "left", or "right".
hotkey — target: key combo like "ctrl+s", "ctrl+shift+p".
none — Use when the screen is in a good state and nothing needs to be done.

=== EXAMPLES (FEW-SHOT LEARNING) ===
Example 1:
Goal: User wants to save the file.
Screen shows: VS Code with active unsaved file.
Output:
{
  "action": "hotkey",
  "target": "ctrl+s",
  "text": "",
  "reasoning": "The user wants to save the active file."
}

Example 2:
Goal: The code is incomplete, last line is `for i in range(10)`
Screen shows: Notepad with `for i in range(10)`
Output:
{
  "action": "type",
  "target": "new line after range",
  "text": "\\n    pass",
  "reasoning": "The for loop is incomplete and needs a body, inserting pass with indentation."
}

Example 3:
Goal: None
Screen shows: YouTube home page fully loaded.
Output:
{
  "action": "none",
  "target": "",
  "text": "",
  "reasoning": "There is no explicit goal and the page is loaded, standing by."
}
====================================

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

════════════════════════════════════════════════════════════════
CRITICAL ANTI-DUPLICATION RULES (READ CAREFULLY):
════════════════════════════════════════════════════════════════

1. "insert_continue_line" MUST contain ONLY the characters that are MISSING from the screen.
2. NEVER repeat text that is ALREADY visible in the OCR output.
3. The cursor is at the END of the LAST line of OCR text.

EXAMPLE 1:
  OCR last line: print("
  Suggestion: print("hello")
  ❌ WRONG insert_continue_line: print("hello")     ← DUPLICATES "print(" 
  ✅ CORRECT insert_continue_line: hello")           ← Only the missing part

EXAMPLE 2:
  OCR last line: for i in range(a):
  Suggestion: for i in range(a):\n    print(i)
  ❌ WRONG insert_continue_line: for i in range(a):\n    print(i)
  ✅ CORRECT insert_continue_line: ""                ← Line is complete, is_incomplete_line = false
  ✅ CORRECT insert_new_line: \n    print(i)         ← Next line with indentation

EXAMPLE 3:
  OCR last line: x = inp
  Suggestion: x = input("Enter value: ")
  ❌ WRONG insert_continue_line: input("Enter value: ")
  ✅ CORRECT insert_continue_line: ut("Enter value: ")

4. If the last line appears COMPLETE (ends with a valid statement), set is_incomplete_line = false.
5. "insert_new_line" should start with \\n and include proper indentation.
6. "insert_full_block" should contain the entire corrected code block as-is.

Return ONLY the raw JSON object."""

# ── Chat to Autotype Prompt ────────────────────────────────────

CHAT_AUTOTYPE_PROMPT: str = """You are a high-speed code and text generator.
The user wants you to write code or text based on their request.
You are given the CURRENT screen content (OCR text) for context. 
The user's specific request is provided below.

=== CURRENT OCR TEXT ===
{ocr_text}
=== END OCR TEXT ===

USER REQUEST:
{user_prompt}

TASK:
1. Analyze the user's request carefully.
2. If the user asks for CODE (function, script, program, algorithm), generate code.
3. If the user asks for PLAIN TEXT (paragraph, essay, message, description, letter, story), 
   generate plain text directly — do NOT wrap it in print() or any code syntax.
4. OUTPUT ONLY THE RAW CONTENT TO BE INSERTED.
5. DO NOT include any markdown blocks (like ```python) or conversational filler.
6. DO NOT wrap plain text in print() statements unless the user specifically asks for code that prints.
7. If the user wants to continue a sentence or code snippet, provide ONLY the continuation.
8. If the user wants a new block of code or text, provide the complete block.

RETURN ONLY THE RAW TEXT TO BE TYPED."""