import asyncio
import json
import logging
import threading
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from vision_engine import analyze_screen, explain_screen
from logic_agent import get_autotype_insertion, ActionCommand
from action_executor import execute as execute_action
from context_manager import ContextManager

# ── Logging setup ──────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Smart Desktop AI Engine API")
ctx_mgr = ContextManager()

# ── Models ─────────────────────────────────────────────────────

class AutoTypeRequest(BaseModel):
    selected_suggestion: str

class ModeSelectionRequest(BaseModel):
    selected_suggestion: str
    mode: str 

# ── Helpers ────────────────────────────────────────────────────

async def run_with_progress(func, *args) -> AsyncGenerator[str, None]:
    """
    Bridge synchronous blocking code (which uses progress callbacks)
    into an async generator for Server-Sent Events (SSE).
    """
    queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def progress_cb(msg: str):
        loop.call_soon_threadsafe(queue.put_nowait, {"progress": msg})

    def worker():
        try:
            result = func(progress_cb, *args)
            loop.call_soon_threadsafe(queue.put_nowait, {"done": True, "result": result})
        except Exception as e:
            loop.call_soon_threadsafe(queue.put_nowait, {"done": True, "error": str(e)})

    t = threading.Thread(target=worker)
    t.start()

    while True:
        item = await queue.get()
        if isinstance(item, dict) and "done" in item:
            if "error" in item:
                yield f"event: error\ndata: {json.dumps(item['error'])}\n\n"
            else:
                yield f"event: result\ndata: {json.dumps(item.get('result'))}\n\n"
            break
        else:
            yield f"data: {json.dumps(item)}\n\n"


# ── Wrappers (to match func signatures) ───────────────────────

def _do_analyze(progress_cb):
    ocr_text, active_window, vision_notes = analyze_screen(progress_callback=progress_cb)
    return {
        "ocr_text": ocr_text,
        "active_window": active_window,
        "vision_notes": vision_notes
    }

def _do_explain(progress_cb):
    result_str = explain_screen(progress_callback=progress_cb)
    return {
        "raw_explanation": result_str
    }

def _do_autotype_calc(progress_cb, selected_suggestion: str):
    progress_cb("> Capturing screen for cursor context...")
    ocr_text, active_window, _ = analyze_screen(progress_callback=progress_cb)
    
    if isinstance(ocr_text, str) and ocr_text.startswith("ERROR:"):
        raise Exception(f"Vision stage failed: {ocr_text}")
        
    comp = get_autotype_insertion(ocr_text, selected_suggestion, progress_cb)
    if not comp:
        raise Exception("Failed to calculate insertion data.")
        
    return {
        "is_incomplete_line": comp.is_incomplete_line,
        "insert_continue_line": comp.insert_continue_line,
        "insert_new_line": comp.insert_new_line,
        "insert_full_block": comp.insert_full_block
    }

def _do_autotype_execute(progress_cb, cmd_data: dict):
    cmd = ActionCommand(**cmd_data)
    result_msg = execute_action(cmd, progress_callback=progress_cb)
    ctx_mgr.record_action(action=cmd.action, target=cmd.target, text=cmd.text, reasoning=cmd.reasoning, result=result_msg)
    return {"status": "success", "message": result_msg}


# ── API Endpoints ──────────────────────────────────────────────

@app.get("/")
def read_root():
    return {
        "message": "Smart Desktop AI Engine is running!",
        "endpoints": ["/health", "/analyze", "/explain", "/autotype/calculate", "/autotype/execute"]
    }

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/analyze")
async def analyze_endpoint():
    """SSE endpoint for analyze pipeline"""
    return StreamingResponse(run_with_progress(_do_analyze), media_type="text/event-stream")

@app.get("/explain")
async def explain_endpoint():
    """SSE endpoint for explain pipeline"""
    return StreamingResponse(run_with_progress(_do_explain), media_type="text/event-stream")

@app.post("/autotype/calculate")
async def autotype_calculate(req: AutoTypeRequest):
    """SSE endpoint to calculate the required auto-type insertion"""
    return StreamingResponse(run_with_progress(_do_autotype_calc, req.selected_suggestion), media_type="text/event-stream")

@app.post("/autotype/execute")
async def autotype_execute(cmd: dict):
    """SSE endpoint to execute the auto type"""
    return StreamingResponse(run_with_progress(_do_autotype_execute, cmd), media_type="text/event-stream")

if __name__ == "__main__":
    import uvicorn
    # Make sure to run the app as a module or script
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
