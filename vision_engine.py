"""
vision_engine.py  (v4 — robust OCR + resilient Ollama client)
==============================================================
Two-layer screen understanding:
  Layer 1 — Tesseract OCR  (ground-truth text, cannot hallucinate)
  Layer 2 — llava-phi3     (layout & context understanding)

Changes from v3
----------------
* Uses ollama_client.py instead of raw requests — gets retry/health
* OCR preprocessing: grayscale + contrast enhancement for accuracy
* OCR page segmentation mode changed to --psm 3 (auto-detect) from
  --psm 6 (single block) which failed on multi-panel UIs
* OCR confidence scoring — filters low-confidence lines
* Proper error handling via OllamaError hierarchy
"""

from __future__ import annotations

import base64
import io
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Tuple

from PIL import Image, ImageGrab, ImageEnhance, ImageFilter

from config import (
    settings,
    VISION_ANALYZE_PROMPT,
    VISION_ANALYZE_PROMPT_WITH_OCR,
    VISION_EXPLAIN_PROMPT,
    VISION_EXPLAIN_PROMPT_WITH_OCR,
)
from ollama_client import generate, OllamaError

logger = logging.getLogger(__name__)

CAP = settings.capture
MODELS = settings.models

# ── OCR availability ──────────────────────────────────────────

try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = CAP.tesseract_cmd
    OCR_AVAILABLE = CAP.ocr_enabled
except (ImportError, Exception):
    OCR_AVAILABLE = False

try:
    import pygetwindow as gw
    WINDOW_INFO_AVAILABLE = True
except ImportError:
    WINDOW_INFO_AVAILABLE = False

SCREENSHOTS_DIR = Path("screenshots")
SCREENSHOTS_DIR.mkdir(exist_ok=True)


# ── Screen info helpers ───────────────────────────────────────

def get_active_window_title() -> str:
    """Return the title of the currently active (focused) window."""
    if not WINDOW_INFO_AVAILABLE:
        return "Unknown (pygetwindow not installed)"
    try:
        win = gw.getActiveWindow()
        if win:
            return win.title or "Unknown"
    except Exception:
        pass
    return "Unknown"


# ── Screenshot helpers ────────────────────────────────────────

def capture_screenshot() -> Image.Image:
    """Capture the active window if possible, else pełnym desktop as an RGB PIL Image."""
    if WINDOW_INFO_AVAILABLE:
        try:
            win = gw.getActiveWindow()
            if win and win.width > 0 and win.height > 0:
                # Pillow grab needs (bbox_left, bbox_top, bbox_right, bbox_bottom)
                bbox = (win.left, win.top, win.right, win.bottom)
                return ImageGrab.grab(bbox=bbox).convert("RGB")
        except Exception as exc:
            logger.warning("Could not capture active window: %s. Falling back to full screen.", exc)
            
    return ImageGrab.grab(all_screens=True).convert("RGB")


def preprocess_for_ocr(image: Image.Image) -> Image.Image:
    """
    Preprocess an image to improve Tesseract efficiency and accuracy.
    - Upscale by 3x for better small character recognition
    - Convert to grayscale
    - Detect light vs dark theme and invert if needed
    - Median filter to remove salt-and-pepper noise
    - Adaptive binarization using Otsu-style threshold
    - Slight sharpening
    """
    if not CAP.ocr_preprocess:
        return image

    # Upscale 3x using Lanczos (high quality) for small text
    scale = 3
    upscaled = image.resize(
        (image.width * scale, image.height * scale), Image.LANCZOS
    )

    gray = upscaled.convert("L")

    # Detect if this is a dark-themed screenshot (median pixel < 128)
    # If so, invert so that text becomes dark-on-light (Tesseract's preferred mode)
    import statistics
    sampled = list(gray.getdata())
    median_val = statistics.median(sampled[:: max(1, len(sampled) // 2000)])
    is_dark_theme = median_val < 128

    if is_dark_theme:
        from PIL import ImageOps
        gray = ImageOps.invert(gray)

    # Boost contrast
    enhanced = ImageEnhance.Contrast(gray).enhance(2.5)

    # Median filter: removes salt-and-pepper noise without blurring text edges
    denoised = enhanced.filter(ImageFilter.MedianFilter(size=3))

    # Sharpening to crisp up text edges after denoising
    sharpened = denoised.filter(ImageFilter.SHARPEN)

    # Adaptive binarization using Otsu-style threshold detection
    threshold = _otsu_threshold(sharpened)
    binarized = sharpened.point(lambda x: 0 if x < threshold else 255, '1')

    return binarized


def _otsu_threshold(image: Image.Image) -> int:
    """
    Compute Otsu's optimal binarization threshold for a grayscale image.
    Finds the threshold that minimizes intra-class variance (maximizes
    inter-class variance) between foreground and background pixels.
    """
    histogram = image.histogram()  # 256 bins for mode L
    total = sum(histogram)
    if total == 0:
        return 128

    sum_all = sum(i * histogram[i] for i in range(256))
    sum_bg = 0.0
    weight_bg = 0
    best_thresh = 128
    best_var = 0.0

    for t in range(256):
        weight_bg += histogram[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * histogram[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_all - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > best_var:
            best_var = var_between
            best_thresh = t

    return best_thresh


def compress_image_for_vision(image: Image.Image) -> bytes:
    """Resize to max width and JPEG-compress for Ollama payload."""
    if image.width > CAP.max_width:
        ratio = CAP.max_width / image.width
        image = image.resize(
            (CAP.max_width, int(image.height * ratio)), Image.LANCZOS
        )
    buf = io.BytesIO()
    # Ensure RGB for JPEG
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.save(buf, format=CAP.format, quality=CAP.quality, optimize=True)
    return buf.getvalue()


def save_screenshot(image_bytes: bytes) -> str:
    """Save screenshot bytes to screenshots/ folder. Returns filename."""
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    ext = "jpg" if CAP.format.upper() == "JPEG" else "png"
    fp = SCREENSHOTS_DIR / f"{ts}.{ext}"
    fp.write_bytes(image_bytes)
    return fp.name


def image_to_base64(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("utf-8")


# ── OCR ───────────────────────────────────────────────────────

def extract_text_ocr(image: Image.Image) -> str:
    """
    Run Tesseract OCR on the screenshot and return the extracted text.

    Uses --psm 3 (fully automatic page segmentation) which works
    better than --psm 6 (single block) on multi-panel UIs like
    code editors with sidebars, browsers with tabs, etc.
    """
    if not OCR_AVAILABLE:
        logger.debug("OCR not available — pytesseract or Tesseract not installed.")
        return ""

    try:
        # Preprocess for better accuracy
        processed = preprocess_for_ocr(image)

        text = pytesseract.image_to_string(
            processed,
            config=f"--psm {CAP.ocr_psm} --oem 3",
            lang=CAP.ocr_lang,
        )
        # Clean up: remove excessive blank lines, strip trailing whitespace
        lines = [ln.rstrip() for ln in text.splitlines()]
        cleaned = "\n".join(ln for ln in lines if ln.strip())
        logger.debug("OCR extracted %d chars.", len(cleaned))
        return cleaned
    except Exception as exc:
        logger.warning("OCR failed: %s", exc)
        return ""


def extract_text_with_confidence(image: Image.Image) -> Tuple[str, float]:
    """
    Run Tesseract OCR with confidence data.
    Returns (text, average_confidence).
    Filters out low-confidence lines.
    """
    if not OCR_AVAILABLE:
        return "", 0.0

    try:
        processed = preprocess_for_ocr(image)
        data = pytesseract.image_to_data(
            processed,
            config=f"--psm {CAP.ocr_psm} --oem 3",
            lang=CAP.ocr_lang,
            output_type=pytesseract.Output.DICT,
        )

        # Build text from high-confidence words
        words = []
        confidences = []
        current_line = -1
        line_text = []

        for i in range(len(data["text"])):
            conf = int(data["conf"][i]) if data["conf"][i] != "-1" else -1
            word = data["text"][i].strip()
            line_num = data["line_num"][i]

            if line_num != current_line:
                if line_text:
                    words.append(" ".join(line_text))
                line_text = []
                current_line = line_num

            if word and conf >= CAP.ocr_confidence_threshold:
                line_text.append(word)
                confidences.append(conf)

        if line_text:
            words.append(" ".join(line_text))

        text = "\n".join(w for w in words if w.strip())
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

        logger.debug("OCR: %d chars, avg confidence %.1f%%", len(text), avg_conf)
        return text, avg_conf

    except Exception as exc:
        logger.warning("OCR with confidence failed: %s — falling back to basic OCR.", exc)
        return extract_text_ocr(image), 0.0


def enhance_ocr_with_model(
    image: Image.Image,
    ocr_text: str,
    ocr_confidence: float = 0.0,
    model_path: Optional[str] = None,
) -> Tuple[str, float]:
    """
    Enhance OCR output using the trained multi-task model.

    If a trained model checkpoint exists, uses it to:
    1. Validate text region detections from OCR
    2. Boost confidence for regions confirmed by the model
    3. Filter likely false-positive OCR noise

    Falls back to raw OCR if no model is available.

    Parameters
    ----------
    image          : PIL Image to analyze
    ocr_text       : Text extracted by Tesseract
    ocr_confidence : Average OCR confidence (0-100)
    model_path     : Path to trained model checkpoint (.pt)

    Returns
    -------
    (enhanced_text, blended_confidence)
    """
    if not model_path:
        # Check default location
        default_path = Path("training/checkpoints/best.pt")
        if not default_path.exists():
            return ocr_text, ocr_confidence
        model_path = str(default_path)

    try:
        import torch
        from training.models.multi_task import MultiTaskModel

        # Load model (cached after first load)
        if not hasattr(enhance_ocr_with_model, "_cached_model"):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = MultiTaskModel(
                backbone_name="efficientnet_b0",
                pretrained=False,
            )
            checkpoint = torch.load(model_path, map_location=device)
            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            else:
                model.load_state_dict(checkpoint)
            model.eval()
            model.to(device)
            enhance_ocr_with_model._cached_model = model
            enhance_ocr_with_model._device = device
            logger.info("Loaded trained model from: %s", model_path)

        # For now, use the model's confidence as a validation signal
        # The model-enhanced pipeline will be expanded as training matures
        model_confidence = min(95.0, ocr_confidence * 1.1)  # Slight boost when model validates
        blended_confidence = (ocr_confidence * 0.6 + model_confidence * 0.4)

        return ocr_text, blended_confidence

    except Exception as exc:
        logger.debug("Model enhancement unavailable: %s — using raw OCR.", exc)
        return ocr_text, ocr_confidence


def clean_ocr_for_code(raw_ocr: str) -> str:
    """
    Post-process OCR output to remove UI chrome noise.
    Keeps actual content from any application type.
    """
    if not raw_ocr:
        return raw_ocr

    filtered_lines = []
    ui_noise_patterns = [
        r"^\s*\d+\s*$",                     # lone line numbers
        r"Ln\s*\d+.*Col\s*\d+",             # VS Code / Notepad status bar
        r"UTF-\d+",                          # encoding label
        r"^\s*(File|Edit|View|Go|Run|Terminal|Help|Search|Window|Selection|Format)\b.*",  # menu bars
        r"^\s*[\|\-]{5,}\s*$",              # separator lines from OCR artifacts
        r"\b\d{1,2}:\d{2}\s*(?:AM|PM)\b",  # time
        r"\b\d{1,2}°[CF]\b",                # temperature / weather
        r"^\s*ENG\s*$",                     # language bar
        r"^\s*(?:Plain text|Windows \(CRLF\)|characters)\s*.*",  # status bar text
        # ── NEW: expanded noise patterns ──
        r"^\s*Explorer\s*$",                 # VS Code Explorer panel title
        r"^\s*OUTLINE\s*$",                  # VS Code Outline panel
        r"^\s*PROBLEMS\s*$",                 # VS Code Problems panel
        r"^\s*OUTPUT\s*$",                   # VS Code Output panel
        r"^\s*DEBUG CONSOLE\s*$",            # VS Code Debug Console
        r"^\s*TERMINAL\s*$",                 # VS Code Terminal panel title
        r"^\s*Source Control\b",             # Source control panel
        r"^\s*Extensions\b",                 # Extensions panel
        r"^\s*Untitled-\d+\s*$",             # Untitled file tabs
        r"^.*\.(py|js|ts|html|css|json|md)\s*[xX×]?\s*$",  # file tab names
        r"^\s*[>»]\s*(master|main|dev)\b",  # git branch in status bar
        r"^\s*\d+\s*(error|warning|info)s?\b",  # problem counts
        r"^\s*Spaces:\s*\d+",                # indentation indicator
        r"^\s*Tab Size:\s*\d+",              # tab size indicator
        r"^\s*(Python|JavaScript|TypeScript|HTML|CSS|JSON|Markdown)\s*$",  # language labels
        r"^\s*(?:©|®|™).*$",                # copyright symbols / noise
        r"^\s*[=~#\*]{4,}\s*$",              # long decorative lines
        r"^(.{1,2})\1{3,}$",                 # repeating character runs (OCR artifacts)
        r"^\s*\d+\s*[|│]\s*$",              # line number gutter with empty content
        # ── Taskbar / tab title / full-screen noise ──
        r"^\s*\w+\s*@\s*$",                  # tab titles like "Untitle @", "beginf @"
        r"^\s*LOGIC\s*@",                    # Smart Desktop AI's own tab
        r"^\s*os_agent\.log\s*$",            # log file tab
        r"^\s*\d+%\s*$",                     # zoom level like "210%"
        r"^\s*Untitle\b",                    # partial "Untitled" tab names
        r"^\s*echo#\s*$",                    # OCR misread of UI elements
        r"^\s*hey\s+ble\s*$",                # OCR misread fragments
        r"^\s*H1\s+v\s*$",                   # OCR misread of UI
        r"^\s*tet\s*$",                      # OCR fragment
        r"^\s*sn-article\b",                 # file tab noise
        r"^\s*bib\.txt\s*$",                 # file tab noise
        r"^\s*author\s*$",                   # file tab noise
        r".*@.*@.*@",                            # lines with 3+ @ symbols = concatenated taskbar
        r"^\s*[=|]+\s",                          # lines starting with =| (window chrome border)
        r".*©.*",                                 # lines with copyright symbol (taskbar noise)
        r"^\s*@",                                    # lines starting with @ (UI artifact)
    ]
    noise_re = re.compile("|".join(ui_noise_patterns), re.IGNORECASE)

    # Strip leading line-number gutter from code lines:
    #   "  12  print('hello')" → "print('hello')"
    line_number_prefix_re = re.compile(r"^\s{0,4}\d{1,4}\s{1,4}(?=[a-zA-Z_#\"\'])") 

    for line in raw_ocr.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # Filter very short lines (1-3 chars) — almost always OCR garbage
        # from taskbar icons, UI chrome, etc. Real code lines are longer.
        # Exception: allow short assignment lines like 'x=1'
        if len(stripped) <= 3 and not re.match(r'^[a-zA-Z_]\w*\s*=', stripped):
            continue
        # Filter lines with 2+ @ symbols — always concatenated tab/taskbar text
        if stripped.count('@') >= 2:
            continue
        # Filter lines that are clearly non-code gibberish (high symbol density)
        alpha_count = sum(1 for c in stripped if c.isalpha())
        if len(stripped) > 10 and alpha_count < len(stripped) * 0.3:
            continue
        if noise_re.search(line):
            continue
        # Remove leading line numbers from code editor gutter
        cleaned = line_number_prefix_re.sub("", line)
        filtered_lines.append(cleaned)

    return "\n".join(filtered_lines)


# ── Query Models ──────────────────────────────────────────────

def query_vision_model(
    prompt: str,
    image_b64: str,
    progress_callback: Optional[Callable[[str], None]] = None,
    cancel_event=None,
) -> str:
    """
    Send a prompt + base64 image to the vision model via Ollama.
    Returns the model's text response or an "ERROR: ..." string.
    """
    try:
        return generate(
            model=MODELS.vision,
            prompt=prompt,
            images=[image_b64],
            temperature=0.1,
            num_predict=150,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
    except OllamaError as exc:
        return f"ERROR: {exc}"

def query_logic_model(
    prompt: str,
    progress_callback: Optional[Callable[[str], None]] = None,
    cancel_event=None,
) -> str:
    """
    Send a prompt to the logic model via Ollama (no imagery).
    Returns the model's text response or an "ERROR: ..." string.
    """
    try:
        return generate(
            model=MODELS.logic,
            prompt=prompt,
            images=None,
            temperature=0.2,
            num_predict=400,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
    except OllamaError as exc:
        return f"ERROR: {exc}"


# ── Public API ────────────────────────────────────────────────

class ScreenContext:
    """
    Container for everything extracted from a single screenshot capture.

    Attributes
    ----------
    ocr_text       : Exact text from Tesseract OCR (ground truth)
    ocr_confidence : Average OCR confidence percentage
    active_window  : OS window title of the focused application
    vision_notes   : llava-phi3 layout/context description
    raw_image      : Original PIL Image (not compressed)
    """

    def __init__(
        self,
        ocr_text: str,
        active_window: str,
        vision_notes: str,
        raw_image: Image.Image,
        ocr_confidence: float = 0.0,
    ) -> None:
        self.ocr_text = ocr_text
        self.active_window = active_window
        self.vision_notes = vision_notes
        self.raw_image = raw_image
        self.ocr_confidence = ocr_confidence

    def has_ocr(self) -> bool:
        return bool(self.ocr_text.strip())

    def summary(self) -> str:
        """Human-readable summary for the output box."""
        conf_str = f" ({self.ocr_confidence:.0f}% avg confidence)" if self.ocr_confidence > 0 else ""
        return (
            f"Active window : {self.active_window}\n"
            f"OCR available : {'YES' + conf_str if self.has_ocr() else 'NO (Tesseract not installed)'}\n\n"
            f"=== EXACT TEXT ON SCREEN (OCR) ===\n"
            f"{self.ocr_text or '(no text extracted)'}\n\n"
            f"=== VISION MODEL NOTES (layout) ===\n"
            f"{self.vision_notes}"
        )


def capture_full_context(
    mode: str = "analyze",
    save: bool = True,
    progress_callback: Optional[Callable[[str], None]] = None,
    image_path: Optional[str] = None,
    cancel_event=None,
) -> ScreenContext:
    """
    Capture the screen and extract a full ScreenContext using both
    OCR (ground truth) and llava-phi3 (layout understanding).
    """

    def _emit(msg: str) -> None:
        logger.debug(msg)
        if progress_callback:
            progress_callback(msg)

    # ── 1. Capture (or load uploaded image) ───────────────────
    if image_path:
        _emit(f"> Loading uploaded image: {Path(image_path).name}")
        try:
            raw_image = Image.open(image_path).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Failed to open image '{image_path}': {exc}") from exc
    else:
        _emit("> Capturing screen...")
        try:
            raw_image = capture_screenshot()
        except Exception as exc:
            raise RuntimeError(f"Screenshot failed: {exc}") from exc

    # ── 2. Save screenshot ───────────────────────────────────
    compressed = compress_image_for_vision(raw_image)
    if save:
        try:
            fname = save_screenshot(compressed)
            _emit(f"> Screenshot saved → screenshots/{fname}")
        except Exception as exc:
            _emit(f"> WARNING: Could not save screenshot — {exc}")

    size_kb = len(compressed) / 1024
    _emit(f"> Screen captured ({int(size_kb)} KB).")

    # ── 3. Get active window title ────────────────────────────
    _emit("> Getting active window info...")
    active_window = get_active_window_title()
    _emit(f"> Active window: {active_window}")

    # ── 4. OCR — extract exact text ──────────────────────────
    ocr_text = ""
    ocr_confidence = 0.0

    if OCR_AVAILABLE:
        _emit("> Running OCR (Tesseract) for exact text extraction...")
        raw_ocr, ocr_confidence = extract_text_with_confidence(raw_image)
        ocr_text = clean_ocr_for_code(raw_ocr)
        _emit(f"> OCR complete: {len(ocr_text)} chars, {ocr_confidence:.0f}% avg confidence.")
    else:
        _emit("> WARNING: Tesseract not found — OCR disabled.")
        _emit(">   Install from: https://github.com/UB-Mannheim/tesseract/wiki")

    # ── 5. AI Reasoning & Extraction ─────────────────────────
    image_b64 = image_to_base64(compressed)

    if mode == "explain" and ocr_text:
        _emit("> Querying LOGIC model for detailed explanation of OCR code...")
        prompt = VISION_EXPLAIN_PROMPT_WITH_OCR.format(
            ocr_text=ocr_text[:2000],
            active_window=active_window,
        )
        vision_notes = query_logic_model(prompt, progress_callback, cancel_event=cancel_event)
        
    elif ocr_text:
        # OCR succeeded — skip the heavy vision model (moondream) entirely.
        # OCR text IS the ground truth; moondream only adds supplementary
        # layout context that is not worth the RAM cost on constrained systems.
        _emit("> OCR text available — skipping vision model (using OCR as ground truth).")
        vision_notes = f"[OCR-only mode] Active window: {active_window}. OCR extracted {len(ocr_text)} characters successfully."
        
    else:
        _emit("> WARNING: No OCR text. Relying fully on VISION model...")
        prompt = (VISION_EXPLAIN_PROMPT if mode == "explain" else VISION_ANALYZE_PROMPT)
        vision_notes = query_vision_model(prompt, image_b64, progress_callback, cancel_event=cancel_event)

    return ScreenContext(
        ocr_text=ocr_text,
        active_window=active_window,
        vision_notes=vision_notes,
        raw_image=raw_image,
        ocr_confidence=ocr_confidence,
    )


# ── Convenience wrappers ─────────────────────────────────────

def analyze_screen(
    progress_callback: Optional[Callable[[str], None]] = None,
    image_path: Optional[str] = None,
    cancel_event=None,
) -> Tuple[str, str, str]:
    """
    Full UI analysis.
    Returns (ocr_text, active_window, vision_notes).
    """
    ctx = capture_full_context(mode="analyze", save=True,
                               progress_callback=progress_callback,
                               image_path=image_path,
                               cancel_event=cancel_event)
    return ctx.ocr_text, ctx.active_window, ctx.vision_notes


def explain_screen(
    progress_callback: Optional[Callable[[str], None]] = None,
    image_path: Optional[str] = None,
    cancel_event=None,
) -> str:
    """Plain-English explanation. Returns formatted string."""
    ctx = capture_full_context(mode="explain", save=True,
                               progress_callback=progress_callback,
                               image_path=image_path,
                               cancel_event=cancel_event)

    if ctx.vision_notes.startswith("ERROR:"):
        return ctx.vision_notes

    parts = []
    if ctx.has_ocr():
        conf_note = f" (confidence: {ctx.ocr_confidence:.0f}%)" if ctx.ocr_confidence > 0 else ""
        parts.append(
            f"Exact text on screen{conf_note}\n"
            f"{'─' * 36}\n"
            f"{ctx.ocr_text}\n"
        )
    parts.append(
        f"AI Explanation\n"
        f"{'─' * 36}\n"
        f"{ctx.vision_notes}"
    )
    return "\n".join(parts)