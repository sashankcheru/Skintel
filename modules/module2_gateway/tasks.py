"""
Module 2 — tasks.py
Celery task wrapping the dual-stream preprocessing pipeline.
Dispatched by routes.py so heavy SAM/GPU work never blocks FastAPI's
event loop — mirrors Module 1's tasks.py pattern exactly.
"""

from loguru import logger
from modules.celery_app import celery_app
from modules.module2_gateway.pipeline import process_dual_stream
import numpy as np
import cv2
import base64


def _decode(b64_str: str) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(b64_str), np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


@celery_app.task(
    name="module2.process_dual_stream",
    bind=True,
    max_retries=1,
    queue="skintel",
)
def run_dual_stream_task(self, submission_id: str, closeup_b64: str, wideangle_b64: str):
    """
    Runs Module 2's full dual-stream pipeline inside the Celery GPU worker.
    Images are passed as base64 strings (Celery/Redis serializes to JSON —
    raw numpy arrays aren't JSON-serializable, so routes.py encodes before
    dispatch, this decodes before processing).
    """
    try:
        logger.info(f"[Celery] Module 2 task started — task_id: {self.request.id}")
        closeup_bgr = _decode(closeup_b64)
        wideangle_bgr = _decode(wideangle_b64)

        if closeup_bgr is None or wideangle_bgr is None:
            raise ValueError("Could not decode one or both images")

        result = process_dual_stream(submission_id, closeup_bgr, wideangle_bgr)

        cu, wa = result.closeup, result.wideangle
        response = {
            "submission_id": result.submission_id,
            "closeup": {
                "quality_passed": cu.quality_passed,
                "quality_score": round(cu.quality_score, 2),
                "quality_fail_reason": cu.quality_fail_reason,
                "color_method": cu.color_method,
                "mean_brightness_before": round(cu.mean_brightness_before, 1),
                "mean_brightness_after": round(cu.mean_brightness_after, 1),
                "processed_path": cu.processed_path,
                "seg_method": cu.seg_method,
                "sfv_border_irregularity": cu.sfv_border_irregularity,
                "sfv_asymmetry_index": cu.sfv_asymmetry_index,
                "sfv_fractal_dimension": cu.sfv_fractal_dimension,
                "sfv_color_gradient": cu.sfv_color_gradient,
            },
            "wideangle": {
                "quality_passed": wa.quality_passed,
                "quality_score": round(wa.quality_score, 2),
                "quality_fail_reason": wa.quality_fail_reason,
                "color_method": wa.color_method,
                "mean_brightness_before": round(wa.mean_brightness_before, 1),
                "mean_brightness_after": round(wa.mean_brightness_after, 1),
                "processed_path": wa.processed_path,
            },
        }
        logger.success(f"[Celery] Module 2 task complete — task_id: {self.request.id}")
        return response

    except Exception as exc:
        logger.error(f"[Celery] Module 2 task failed: {exc}")
        raise self.retry(exc=exc, countdown=10)