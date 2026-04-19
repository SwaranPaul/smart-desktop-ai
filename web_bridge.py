"""
web_bridge.py — Fire-and-forget HTTP bridge to the Node.js backend
===================================================================
When the Python overlay runs a pipeline (Analyze, Explain, etc.),
this module pushes progress messages and final results to the Node.js
backend (port 3000) via HTTP POST.  The Node.js server then broadcasts
via Socket.IO so the React browser UI updates in real-time.

Design
------
* All calls are non-blocking (run in a tiny daemon thread pool).
* If the Node.js backend is unreachable, the overlay keeps working —
  errors are silently logged, never raised.
* A single ``requests.Session`` is re-used for connection pooling.
"""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────

NODE_BACKEND_URL = "http://127.0.0.1:3000"
_TIMEOUT = 2  # seconds — fast fail if Node is down

# Thread pool — max 3 threads so we never pile up
_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="WebBridge")

# ── Lazy session (avoid import-time network calls) ────────────

_session = None
_session_lock = threading.Lock()


def _get_session():
    """Lazy-init a requests.Session with connection pooling."""
    global _session
    if _session is None:
        with _session_lock:
            if _session is None:
                import requests
                _session = requests.Session()
                _session.headers.update({"Content-Type": "application/json"})
    return _session


# ── Low-level POST ────────────────────────────────────────────

def _post(endpoint: str, payload: dict) -> None:
    """
    Blocking POST to Node.js backend.  Called from background thread.
    Silently logs and swallows any exception.
    """
    try:
        s = _get_session()
        url = f"{NODE_BACKEND_URL}{endpoint}"
        resp = s.post(url, json=payload, timeout=_TIMEOUT)
        if resp.status_code >= 400:
            logger.debug("WebBridge POST %s → HTTP %d", endpoint, resp.status_code)
    except Exception as exc:
        # Node might not be running — totally fine
        logger.debug("WebBridge POST %s failed: %s", endpoint, exc)


# ── Public API ────────────────────────────────────────────────

def push_progress(message: str) -> None:
    """
    Push a single progress-log line to the browser UI.
    Non-blocking, fire-and-forget.
    """
    _pool.submit(_post, "/api/overlay/progress", {"message": message})


def push_result(
    pipeline_type: str,
    data: Dict[str, Any],
    raw_text: str = "",
) -> None:
    """
    Push a pipeline result to the browser UI.

    Parameters
    ----------
    pipeline_type : 'analyze' | 'explain' | 'continue' | 'autotype'
    data          : Structured result dict (matches what parser.js produces)
    raw_text      : The raw output string (for fallback display)
    """
    _pool.submit(
        _post,
        "/api/overlay/result",
        {
            "type": pipeline_type,
            "data": data,
            "raw_text": raw_text,
        },
    )


def push_hotkey_event(action: str) -> None:
    """
    Notify browser that the overlay was toggled via hotkey.
    action: 'show' | 'hide'
    """
    _pool.submit(_post, "/api/overlay/hotkey", {"action": action})


# ── Result builders ──────────────────────────────────────────

def build_explain_result(raw_text: str) -> Dict[str, Any]:
    """
    Parse the raw explain_screen() output into a structured dict
    matching what the Node.js parser.js produces, so the React UI
    can display it directly.
    """
    import re

    result = {
        "raw_text": "",
        "valid_code": "",
        "noise": "",
        "issues": [],
        "rag_insights": [],
        "explanation": "",
        "suggestions": [],
        "confidence": {
            "text": 0,
            "explanation": 0,
        },
    }

    if not raw_text:
        return result

    def extract_section(regex_str: str, is_list: bool = False):
        pattern = rf"(?:\d\.\s+)?{regex_str}[\s\S]*?(?=(?:\n\d\.\s+[A-Z])|$)"
        match = re.search(pattern, raw_text, re.IGNORECASE)
        if not match:
            return [] if is_list else ""

        header_pat = rf"^(?:\d\.\s+)?{regex_str}\s*\n?"
        block = re.sub(header_pat, "", match.group(0), flags=re.IGNORECASE).strip()

        if is_list:
            return [
                re.sub(r"^[\*\-]\s*", "", line).strip()
                for line in block.split("\n")
                if line.strip()
            ]
        return block

    result["raw_text"] = extract_section("RAW EXTRACTED TEXT")
    result["noise"] = extract_section(r"NOISE(?:[\s\S]*?if any\))?")
    result["valid_code"] = extract_section("VALID CODE")
    result["issues"] = extract_section("ISSUES DETECTED", is_list=True)
    result["rag_insights"] = extract_section("RAG INSIGHTS", is_list=True)
    result["explanation"] = extract_section("EXPLANATION")

    # Extract MULTIPLE CORRECT SUGGESTIONS
    sug_match = re.search(
        r"(?:7\.\s+)?MULTIPLE CORRECT SUGGESTIONS\s*([\s\S]*?)(?:(?=\n\d\.\s+[A-Z])|$)",
        raw_text,
        re.IGNORECASE,
    )
    if sug_match:
        text = sug_match.group(1)
        item_re = re.compile(r"^\s*(\d+)\.\s+(.*?)(?=\n\s*\d+\.|\Z)", re.DOTALL | re.MULTILINE)
        for m in item_re.finditer(text):
            sid = int(m.group(1))
            content = m.group(2).strip()
            lines = content.split("\n")
            title = lines[0].strip()
            code = "\n".join(lines[1:]).strip()
            result["suggestions"].append({
                "id": sid,
                "title": re.sub(r"^If you want to ", "", title, flags=re.IGNORECASE),
                "code": code,
            })

    # Extract CONFIDENCE REPORT
    conf_match = re.search(
        r"(?:8\.\s+)?CONFIDENCE REPORT\s*([\s\S]*?)$",
        raw_text,
        re.IGNORECASE,
    )
    if conf_match:
        text = conf_match.group(1)
        screen_m = re.search(r"Exact Text on Screen:\s*(\d+)%", text, re.IGNORECASE)
        expl_m = re.search(r"Explanation Accuracy:\s*(\d+)%", text, re.IGNORECASE)
        if screen_m:
            result["confidence"]["text"] = int(screen_m.group(1))
        if expl_m:
            result["confidence"]["explanation"] = int(expl_m.group(1))

    # If no structured sections found, use the entire text as explanation
    if not result["explanation"] and not result["suggestions"]:
        result["explanation"] = raw_text

    return result


def build_analyze_result(
    ocr_text: str,
    active_window: str,
    vision_notes: str,
) -> Dict[str, Any]:
    """Build a structured dict for analyze pipeline results."""
    return {
        "ocr_text": ocr_text,
        "active_window": active_window,
        "vision_notes": vision_notes,
    }
