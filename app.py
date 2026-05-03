import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, StreamingResponse

from agents.orchestrator import run_pipeline

app = FastAPI()
executor = ThreadPoolExecutor(max_workers=4)

BASE = Path(__file__).parent
PATIENTS_FILE = BASE / "data/processed/synthea_patient_ids.json"
STATIC_DIR = BASE / "static"


@app.get("/")
async def index():
    return HTMLResponse((STATIC_DIR / "index.html").read_text())


@app.get("/api/patients")
async def patients():
    return json.loads(PATIENTS_FILE.read_text())


@app.get("/api/stream")
async def stream(question: str = Query(...), patient_id: str = Query(...)):
    async def generate():
        loop = asyncio.get_event_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def on_progress(stage: str, message: str):
            asyncio.run_coroutine_threadsafe(
                queue.put(("progress", stage, message)), loop
            ).result(timeout=5)

        def run():
            try:
                result = run_pipeline(
                    question=question,
                    patient_context={"subject_id": patient_id},
                    on_progress=on_progress,
                )
                asyncio.run_coroutine_threadsafe(
                    queue.put(("result", result)), loop
                ).result(timeout=5)
            except Exception as exc:
                asyncio.run_coroutine_threadsafe(
                    queue.put(("error", str(exc))), loop
                ).result(timeout=5)

        loop.run_in_executor(executor, run)

        while True:
            kind, *rest = await queue.get()
            if kind == "progress":
                stage, message = rest
                yield f"event: progress\ndata: {json.dumps({'stage': stage, 'message': message})}\n\n"
            elif kind == "result":
                (result,) = rest
                payload = json.dumps({
                    "answer": result.answer or "No answer produced.",
                    "audit_trace": result.audit_trace or "",
                    "metadata": {
                        "refinement_rounds": result.refinement_rounds,
                        "total_llm_calls": result.total_llm_calls,
                        "resource_count": len(result.retrieved_resource_ids),
                        "resource_ids": result.retrieved_resource_ids,
                    },
                })
                yield f"event: result\ndata: {payload}\n\n"
                break
            elif kind == "error":
                (msg,) = rest
                yield f"event: error\ndata: {json.dumps({'message': msg})}\n\n"
                break

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
