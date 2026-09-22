"""
Module 2 — Brick 2.5  |  routes.py
FastAPI router — Runtime image preprocessing endpoints

Endpoints:
  GET  /api/v1/gateway/health          Service health check
  POST /api/v1/gateway/process         Dual stream upload — dispatches to Celery, returns task_id
  GET  /api/v1/gateway/task/{task_id}  Poll processing status
"""

import base64
from fastapi import APIRouter, File, UploadFile, HTTPException
from loguru import logger

from modules.module2_gateway.tasks import run_dual_stream_task

router = APIRouter()


@router.get("/health")
async def gateway_health():
    return {"status": "ok", "module": "module2_gateway"}


@router.post("/process", status_code=202)
async def process_submission(
    submission_id:   str,
    image_closeup:   UploadFile = File(...),
    image_wideangle: UploadFile = File(...),
):
    """
    Accepts both streams, dispatches processing to the Celery GPU worker,
    and returns immediately with a task_id — does NOT block the API.
    Poll GET /api/v1/gateway/task/{task_id} for the result.
    """
    closeup_bytes = await image_closeup.read()
    wideangle_bytes = await image_wideangle.read()

    if not closeup_bytes or not wideangle_bytes:
        raise HTTPException(status_code=400, detail="One or both images are empty")

    closeup_b64 = base64.b64encode(closeup_bytes).decode("utf-8")
    wideangle_b64 = base64.b64encode(wideangle_bytes).decode("utf-8")

    task = run_dual_stream_task.delay(submission_id, closeup_b64, wideangle_b64)
    logger.info(f"[{submission_id}] Module 2 task dispatched — task_id: {task.id}")

    return {
        "status": "accepted",
        "message": "Dual-stream processing dispatched to worker",
        "submission_id": submission_id,
        "task_id": task.id,
        "poll": f"/api/v1/gateway/task/{task.id}",
    }


@router.get("/task/{task_id}")
async def get_task_status(task_id: str):
    """Polls the status of a Module 2 Celery task. States: PENDING -> STARTED -> SUCCESS | FAILURE"""
    from modules.celery_app import celery_app
    result = celery_app.AsyncResult(task_id)
    return {
        "task_id": task_id,
        "status": result.status,
        "result": result.result if result.ready() else None,
    }