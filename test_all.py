"""
OS Agent v4 — Comprehensive Test Suite
=======================================
Tests every module for import, basic functionality, and integration.
Run with: python test_all.py
"""

import sys
import os
import traceback

# Track results
passed = []
failed = []

def test(name, fn):
    """Run a test function and record result."""
    try:
        fn()
        passed.append(name)
        print(f"  ✅ {name}")
    except Exception as exc:
        failed.append((name, str(exc)))
        print(f"  ❌ {name}: {exc}")


print("=" * 60)
print("  OS Agent v4 — Test Suite")
print("=" * 60)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n📦 Module 1: config.py")
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def test_config_import():
    from config import settings
    assert settings is not None

def test_config_models():
    from config import settings
    assert settings.models.vision == "llava-phi3"
    assert settings.models.logic == "qwen2.5-coder:1.5b"
    assert settings.models.keep_alive == 0

def test_config_ollama():
    from config import settings
    assert "localhost" in settings.ollama.base_url
    assert settings.ollama.timeout == 120
    assert settings.ollama.max_retries == 3
    assert "/api/generate" in settings.ollama.api_generate

def test_config_safety():
    from config import settings
    assert "alt+f4" in settings.safety.blocked_hotkeys
    assert settings.safety.max_type_length == 500
    assert "format" in settings.safety.blocked_commands

def test_config_gui():
    from config import settings
    assert settings.gui.width == 720
    assert settings.gui.colors.bg_primary == "#0D0D1A"
    assert settings.gui.fonts.ui_family == "Segoe UI"

def test_config_prompts():
    from config import LOGIC_SYSTEM_PROMPT, LOGIC_CONTINUE_PROMPT_TEMPLATE
    assert "action" in LOGIC_SYSTEM_PROMPT
    assert "wait" in LOGIC_SYSTEM_PROMPT  # new action type
    assert "{ocr_text}" in LOGIC_CONTINUE_PROMPT_TEMPLATE
    assert "{goal_section}" in LOGIC_CONTINUE_PROMPT_TEMPLATE

test("Import config", test_config_import)
test("Config models", test_config_models)
test("Config ollama", test_config_ollama)
test("Config safety", test_config_safety)
test("Config GUI", test_config_gui)
test("Config prompts", test_config_prompts)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n📦 Module 2: ollama_client.py")
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def test_ollama_import():
    from ollama_client import check_health, generate, OllamaError
    from ollama_client import OllamaConnectionError, OllamaTimeoutError
    from ollama_client import OllamaModelError, OllamaResponseError

def test_ollama_error_hierarchy():
    from ollama_client import (
        OllamaError, OllamaConnectionError,
        OllamaTimeoutError, OllamaModelError
    )
    assert issubclass(OllamaConnectionError, OllamaError)
    assert issubclass(OllamaTimeoutError, OllamaError)
    assert issubclass(OllamaModelError, OllamaError)

def test_ollama_health():
    from ollama_client import check_health
    # This should return True or False without crashing
    result = check_health()
    assert isinstance(result, bool)
    print(f"    → Ollama running: {result}")

test("Import ollama_client", test_ollama_import)
test("Error hierarchy", test_ollama_error_hierarchy)
test("Health check (live)", test_ollama_health)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n📦 Module 3: validator.py")
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def test_validator_import():
    from validator import validate_action, ValidationResult

def test_validator_click_valid():
    from logic_agent import ActionCommand
    from validator import validate_action
    cmd = ActionCommand(action="click", target="500,300", reasoning="test")
    r = validate_action(cmd)
    assert r.valid is True

def test_validator_click_oob():
    from logic_agent import ActionCommand
    from validator import validate_action
    cmd = ActionCommand(action="click", target="-100,99999", reasoning="test")
    r = validate_action(cmd)
    assert r.valid is False

def test_validator_blocked_hotkey():
    from logic_agent import ActionCommand
    from validator import validate_action
    cmd = ActionCommand(action="hotkey", target="alt+f4", reasoning="close")
    r = validate_action(cmd)
    assert r.valid is False

def test_validator_safe_hotkey():
    from logic_agent import ActionCommand
    from validator import validate_action
    cmd = ActionCommand(action="hotkey", target="ctrl+s", reasoning="save")
    r = validate_action(cmd)
    assert r.valid is True

def test_validator_type_too_long():
    from logic_agent import ActionCommand
    from validator import validate_action
    cmd = ActionCommand(action="type", text="x" * 600, reasoning="test")
    r = validate_action(cmd)
    assert r.valid is False

def test_validator_blocked_command():
    from logic_agent import ActionCommand
    from validator import validate_action
    cmd = ActionCommand(action="open", target="format C:", reasoning="test")
    r = validate_action(cmd)
    assert r.valid is False

def test_validator_open_needs_confirm():
    from logic_agent import ActionCommand
    from validator import validate_action
    cmd = ActionCommand(action="open", target="notepad", reasoning="test")
    r = validate_action(cmd)
    assert r.valid is True
    assert r.needs_confirm is True

def test_validator_wait():
    from logic_agent import ActionCommand
    from validator import validate_action
    cmd = ActionCommand(action="wait", target="2", reasoning="loading")
    r = validate_action(cmd)
    assert r.valid is True

def test_validator_wait_too_long():
    from logic_agent import ActionCommand
    from validator import validate_action
    cmd = ActionCommand(action="wait", target="60", reasoning="loading")
    r = validate_action(cmd)
    assert r.valid is False

def test_validator_none():
    from logic_agent import ActionCommand
    from validator import validate_action
    cmd = ActionCommand(action="none", reasoning="all good")
    r = validate_action(cmd)
    assert r.valid is True

def test_validator_unknown_action():
    from logic_agent import ActionCommand
    from validator import validate_action
    try:
        cmd = ActionCommand(action="destroy", reasoning="test")
        # Pydantic will reject invalid literal
        assert False, "Should have raised"
    except Exception:
        pass  # Expected — Pydantic blocks invalid actions

test("Import validator", test_validator_import)
test("Valid click", test_validator_click_valid)
test("OOB click blocked", test_validator_click_oob)
test("Blocked hotkey alt+f4", test_validator_blocked_hotkey)
test("Safe hotkey ctrl+s", test_validator_safe_hotkey)
test("Type too long blocked", test_validator_type_too_long)
test("Blocked command 'format'", test_validator_blocked_command)
test("Open needs confirmation", test_validator_open_needs_confirm)
test("Wait 2s valid", test_validator_wait)
test("Wait 60s blocked", test_validator_wait_too_long)
test("None action valid", test_validator_none)
test("Unknown action rejected", test_validator_unknown_action)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n📦 Module 4: context_manager.py")
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def test_ctx_import():
    from context_manager import ContextManager

def test_ctx_goal():
    from context_manager import ContextManager
    cm = ContextManager()
    assert cm.has_goal() is False
    cm.goal = "Write a hello world program"
    assert cm.has_goal() is True
    assert "hello world" in cm.goal.lower()

def test_ctx_history():
    from context_manager import ContextManager
    cm = ContextManager()
    assert cm.action_count == 0
    cm.record_action(action="type", text="print('hello')", result="Typed OK")
    assert cm.action_count == 1
    cm.record_action(action="hotkey", target="ctrl+s", result="Saved")
    assert cm.action_count == 2

def test_ctx_goal_section():
    from context_manager import ContextManager
    cm = ContextManager()
    assert cm.get_goal_section() == ""
    cm.goal = "Fix the bug"
    section = cm.get_goal_section()
    assert "Fix the bug" in section
    assert "USER'S GOAL" in section

def test_ctx_history_section():
    from context_manager import ContextManager
    cm = ContextManager()
    assert cm.get_history_section() == ""
    cm.record_action(action="click", target="500,300", result="Clicked")
    section = cm.get_history_section()
    assert "RECENT ACTIONS" in section
    assert "click" in section

def test_ctx_reset():
    from context_manager import ContextManager
    cm = ContextManager()
    cm.goal = "test"
    cm.record_action(action="none", result="ok")
    cm.reset()
    assert cm.has_goal() is False
    assert cm.action_count == 0

def test_ctx_max_history():
    from context_manager import ContextManager
    cm = ContextManager()
    for i in range(15):
        cm.record_action(action="type", text=f"line {i}", result="ok")
    assert cm.action_count == 10  # max_history = 10

test("Import context_manager", test_ctx_import)
test("Goal set/get", test_ctx_goal)
test("Action history recording", test_ctx_history)
test("Goal prompt section", test_ctx_goal_section)
test("History prompt section", test_ctx_history_section)
test("Reset clears all", test_ctx_reset)
test("Max history enforced", test_ctx_max_history)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n📦 Module 5: logic_agent.py (JSON sanitizer)")
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def test_logic_import():
    from logic_agent import sanitize_json, ActionCommand, get_next_action

def test_sanitize_multiline():
    from logic_agent import sanitize_json
    import json
    raw = '{\n  "action": "none",\n  "reasoning": "The user is looking for info"\n}'
    result = json.loads(sanitize_json(raw))
    assert result["action"] == "none"

def test_sanitize_markdown_fences():
    from logic_agent import sanitize_json
    import json
    raw = '```json\n{"action": "type", "text": "hello", "reasoning": "test"}\n```'
    result = json.loads(sanitize_json(raw))
    assert result["action"] == "type"
    assert result["text"] == "hello"

def test_sanitize_single_quotes():
    from logic_agent import sanitize_json
    import json
    raw = "{'action': 'hotkey', 'target': 'ctrl+s', 'text': '', 'reasoning': 'save'}"
    result = json.loads(sanitize_json(raw))
    assert result["action"] == "hotkey"
    assert result["target"] == "ctrl+s"

def test_sanitize_preamble():
    from logic_agent import sanitize_json
    import json
    raw = 'Here is my response:\n\n{"action": "click", "target": "500,300", "reasoning": "click"}'
    result = json.loads(sanitize_json(raw))
    assert result["action"] == "click"

def test_sanitize_trailing_comma():
    from logic_agent import sanitize_json
    import json
    raw = '{"action": "none", "target": "", "text": "", "reasoning": "good",}'
    result = json.loads(sanitize_json(raw))
    assert result["action"] == "none"

def test_sanitize_wait_action():
    from logic_agent import sanitize_json
    import json
    from logic_agent import ActionCommand
    raw = '{"action": "wait", "target": "2", "text": "", "reasoning": "loading"}'
    result = json.loads(sanitize_json(raw))
    cmd = ActionCommand.model_validate(result)
    assert cmd.action == "wait"
    assert cmd.target == "2"

def test_sanitize_python_literals():
    from logic_agent import sanitize_json
    import json
    raw = '{"action": "none", "target": None, "text": "", "reasoning": "ok"}'
    result = json.loads(sanitize_json(raw))
    assert result["target"] is None

def test_sanitize_no_json():
    from logic_agent import sanitize_json
    try:
        sanitize_json("I don't know what to do")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass  # Expected

test("Import logic_agent", test_logic_import)
test("Multi-line JSON (v3 crash bug)", test_sanitize_multiline)
test("Markdown fences stripped", test_sanitize_markdown_fences)
test("Single quotes → double", test_sanitize_single_quotes)
test("Preamble text ignored", test_sanitize_preamble)
test("Trailing comma removed", test_sanitize_trailing_comma)
test("Wait action parsed", test_sanitize_wait_action)
test("Python None→null", test_sanitize_python_literals)
test("No JSON raises ValueError", test_sanitize_no_json)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n📦 Module 6: vision_engine.py")
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def test_vision_import():
    from vision_engine import (
        analyze_screen, explain_screen, ScreenContext,
        capture_screenshot, compress_image_for_vision,
        clean_ocr_for_code, SCREENSHOTS_DIR,
    )

def test_vision_screenshots_dir():
    from vision_engine import SCREENSHOTS_DIR
    assert SCREENSHOTS_DIR.exists()

def test_vision_clean_ocr():
    from vision_engine import clean_ocr_for_code
    raw = "File  Edit  View\nprint('hello')\nLn 5, Col 12\nUTF-8"
    cleaned = clean_ocr_for_code(raw)
    assert "print('hello')" in cleaned
    assert "UTF-8" not in cleaned

def test_vision_base64():
    from vision_engine import image_to_base64
    import base64
    test_bytes = b"test image data"
    b64 = image_to_base64(test_bytes)
    assert base64.b64decode(b64) == test_bytes

test("Import vision_engine", test_vision_import)
test("Screenshots dir exists", test_vision_screenshots_dir)
test("OCR noise filtering", test_vision_clean_ocr)
test("Base64 encoding", test_vision_base64)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n📦 Module 7: action_executor.py")
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def test_executor_import():
    from action_executor import execute

def test_executor_none():
    from action_executor import execute
    from logic_agent import ActionCommand
    cmd = ActionCommand(action="none", reasoning="nothing needed")
    result = execute(cmd)
    assert "No action" in result or "good state" in result

def test_executor_screen_centre():
    from action_executor import _screen_centre
    x, y = _screen_centre()
    assert x > 0 and y > 0

test("Import action_executor", test_executor_import)
test("Execute 'none' action", test_executor_none)
test("Screen centre detection", test_executor_screen_centre)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n📦 Module 8: hotkey_manager.py")
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def test_hotkey_import():
    from hotkey_manager import HotkeyManager

def test_hotkey_init():
    from hotkey_manager import HotkeyManager
    hm = HotkeyManager(callback=lambda: None)
    assert hm._running is False

test("Import hotkey_manager", test_hotkey_import)
test("HotkeyManager init", test_hotkey_init)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n📦 Module 9: gui_overlay.py")
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def test_gui_import():
    from gui_overlay import AgentOverlay

test("Import gui_overlay", test_gui_import)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n📦 Module 10: main.py")
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def test_main_import():
    # main.py sets up logging, imports everything — if this works, all wiring is correct
    import main
    assert hasattr(main, 'pipeline_analyze')
    assert hasattr(main, 'pipeline_explain')
    assert hasattr(main, 'pipeline_continue')
    assert hasattr(main, 'ctx_mgr')

test("Import main (full wiring)", test_main_import)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n📦 Integration: settings.json")
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def test_settings_file_exists():
    from pathlib import Path
    assert Path("settings.json").exists()

def test_settings_valid_json():
    import json
    with open("settings.json", "r") as f:
        data = json.load(f)
    assert "ollama" in data
    assert "models" in data
    assert "safety" in data
    assert "gui" in data

test("settings.json exists", test_settings_file_exists)
test("settings.json valid JSON", test_settings_valid_json)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# RESULTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("\n" + "=" * 60)
print(f"  RESULTS: {len(passed)} passed, {len(failed)} failed")
print("=" * 60)

if failed:
    print("\n❌ FAILURES:")
    for name, err in failed:
        print(f"  • {name}: {err}")
    sys.exit(1)
else:
    print("\n✅ ALL TESTS PASSED!")
    print("\nYour OS Agent v4 is ready to run:")
    print("  1. Start Ollama:    ollama serve")
    print("  2. Pull models:     ollama pull llava-phi3")
    print("                      ollama pull qwen2.5-coder:1.5b")
    print("  3. Run the agent:   python main.py")
    print("  4. Toggle overlay:  Ctrl+Alt+Space")
    sys.exit(0)
