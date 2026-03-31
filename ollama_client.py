"""
ollama_client.py  (v4 — resilient Ollama HTTP client)
======================================================
Centralised communication with the Ollama API.

Features
--------
* Connection health check (GET /api/tags)
* Automatic retry with exponential back-off
* Model availability verification before inference
* Proper error types (OllamaError hierarchy)
* VRAM flush management via keep_alive
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional

import requests

from config import settings

logger = logging.getLogger(__name__)

CFG = settings.ollama
MODELS = settings.models


# ── Error types ───────────────────────────────────────────────

class OllamaError(Exception):
    """Base class for Ollama-related errors."""


class OllamaConnectionError(OllamaError):
    """Cannot reach the Ollama server."""


class OllamaTimeoutError(OllamaError):
    """Request timed out."""


class OllamaModelError(OllamaError):
    """Requested model is not available."""


class OllamaResponseError(OllamaError):
    """Model returned an empty or unusable response."""


# ── Health check ──────────────────────────────────────────────

def check_health() -> bool:
    """Return True if Ollama is reachable and responding."""
    try:
        resp = requests.get(CFG.api_tags, timeout=5)
        resp.raise_for_status()
        return True
    except Exception:
        return False


def list_models() -> List[str]:
    """Return the list of model names available in Ollama."""
    try:
        resp = requests.get(CFG.api_tags, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        return [m.get("name", "") for m in data.get("models", [])]
    except Exception as exc:
        logger.warning("Could not list Ollama models: %s", exc)
        return []


def verify_model(model_name: str) -> bool:
    """Check if a specific model is pulled and available."""
    available = list_models()
    # Ollama returns names like 'llava-phi3:latest' — match prefix
    for m in available:
        if m == model_name or m.startswith(f"{model_name}:"):
            return True
    return False


# ── Core request with retry ──────────────────────────────────

def _request_with_retry(
    endpoint: str,
    payload: Dict[str, Any],
    *,
    progress_callback: Optional[Callable[[str], None]] = None,
    label: str = "model",
) -> Dict[str, Any]:
    """
    POST to an Ollama endpoint with automatic retry on transient failures.

    Returns the parsed JSON response dict.
    Raises OllamaError subclasses on permanent failure.
    """

    def _emit(msg: str) -> None:
        logger.debug(msg)
        if progress_callback:
            progress_callback(msg)

    last_exc: Optional[Exception] = None

    for attempt in range(1, CFG.max_retries + 1):
        try:
            _emit(f"> [{label}] Request attempt {attempt}/{CFG.max_retries}...")
            resp = requests.post(endpoint, json=payload, timeout=CFG.timeout)
            resp.raise_for_status()
            return resp.json()

        except requests.exceptions.ConnectionError as exc:
            last_exc = exc
            _emit(f"> [{label}] Connection failed (attempt {attempt}). "
                  f"Is `ollama serve` running?")

        except requests.exceptions.Timeout as exc:
            last_exc = exc
            _emit(f"> [{label}] Timed out after {CFG.timeout}s (attempt {attempt}).")

        except requests.exceptions.HTTPError as exc:
            # Don't retry 4xx errors (bad model name, etc.)
            if exc.response is not None and 400 <= exc.response.status_code < 500:
                raise OllamaModelError(
                    f"HTTP {exc.response.status_code}: {exc}"
                ) from exc
            last_exc = exc
            _emit(f"> [{label}] Server error (attempt {attempt}): {exc}")

        except Exception as exc:
            last_exc = exc
            _emit(f"> [{label}] Unexpected error (attempt {attempt}): {exc}")

        # Back-off before retry
        if attempt < CFG.max_retries:
            delay = CFG.retry_delay * (2 ** (attempt - 1))
            _emit(f"> [{label}] Retrying in {delay:.1f}s...")
            time.sleep(delay)

    # All retries exhausted
    if isinstance(last_exc, requests.exceptions.ConnectionError):
        raise OllamaConnectionError(
            "Cannot connect to Ollama after "
            f"{CFG.max_retries} attempts. Is `ollama serve` running?"
        ) from last_exc
    if isinstance(last_exc, requests.exceptions.Timeout):
        raise OllamaTimeoutError(
            f"Ollama timed out after {CFG.max_retries} attempts "
            f"({CFG.timeout}s each)."
        ) from last_exc
    raise OllamaError(f"Ollama request failed: {last_exc}") from last_exc


# ── High-level API ────────────────────────────────────────────

def generate(
    model: str,
    prompt: str,
    *,
    system: Optional[str] = None,
    images: Optional[List[str]] = None,
    temperature: float = 0.1,
    top_p: float = 0.9,
    num_predict: int = 512,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Call Ollama /api/generate and return the response text.

    Raises OllamaError subclasses on failure.
    Raises OllamaResponseError if the model returns empty text.
    """

    def _emit(msg: str) -> None:
        logger.debug(msg)
        if progress_callback:
            progress_callback(msg)

    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": MODELS.keep_alive,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": num_predict,
        },
    }

    if system:
        payload["system"] = system
    if images:
        payload["images"] = images

    _emit(f"> Loading model [{model}]...")

    data = _request_with_retry(
        CFG.api_generate,
        payload,
        progress_callback=progress_callback,
        label=model,
    )

    text = data.get("response", "").strip()
    if not text:
        raise OllamaResponseError(f"Model [{model}] returned empty response.")

    _emit(f"> [{model}] inference complete ({len(text)} chars).")
    _emit(f"> [{model}] flushed from VRAM (keep_alive={MODELS.keep_alive}).")
    return text
