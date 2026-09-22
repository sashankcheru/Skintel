"""
Module 5 — routes.py
Orchestration endpoint: calls Module 4's engines, then fuses with the
image prediction Module 3 already produced. Module 3 itself doesn't yet
expose a live inference endpoint (per current repo state) — this endpoint
accepts the image prediction as input for now, and will call Module 3
directly once its inference route exists.
"""

from fastapi import APIRouter
from pydantic import BaseModel

from modules.module4_context.clinical_engine import confirm_symptoms, check_systemic_gate
from modules.module4_context.blood_engine import confirm_blood_markers
from modules.module5_brain.fusion_engine import combine_signals

router = APIRouter()


class FusionRequest(BaseModel):
    top_predictions: list[tuple[str, float]]   # from Module 3, e.g. [("Scabies", 0.46), ...]
    stage1_triage: str = "Unknown"
    patient_symptoms: dict
    patient_blood: dict | None = None          # None if not collected yet


@router.get("/health")
async def brain_health():
    return {"status": "ok", "module": "module5_brain"}


@router.post("/evaluate")
async def evaluate_submission(req: FusionRequest):
    """
    Full Module 4 + Module 5 flow for one submission:
    1. Symptom confirmation on top predictions
    2. Systemic gate check
    3. Blood confirmation (only if gate triggered AND blood data provided)
    4. Fusion of all signals for the top-1 prediction
    """
    symptom_results = await confirm_symptoms(req.top_predictions, req.patient_symptoms)
    top1_disease, top1_confidence = req.top_predictions[0]

    gate = await check_systemic_gate(top1_disease, top1_confidence, req.patient_symptoms)

    blood_result = None
    if gate["gate_triggered"] and req.patient_blood:
        blood_result = await confirm_blood_markers(top1_disease, req.patient_blood)

    fusion = combine_signals(
        image_prediction={"disease": top1_disease, "confidence": top1_confidence, "top3": req.top_predictions},
        symptom_result=symptom_results[0],
        blood_result=blood_result,
        stage1_triage=req.stage1_triage,
    )

    return {
        "symptom_confirmation": symptom_results,
        "systemic_gate": gate,
        "blood_confirmation": blood_result,
        "fusion_result": {
            "final_disease": fusion.final_disease,
            "final_confidence": fusion.final_confidence,
            "component_scores": fusion.component_scores,
            "referral_flag": fusion.referral_flag,
            "referral_reasons": fusion.referral_reasons,
        },
    }