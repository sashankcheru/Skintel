"""
Module 6 — routes.py
Explainability and standards-export endpoints.
NOTE: this module has no persistent state of its own yet — it operates on
data passed in from a completed Module 5 evaluation. Wiring this to
actually load a submission's stored image/prediction from MongoDB (Module 1)
is the next piece to build, once the clinician review UI exists.
"""

from fastapi import APIRouter
from pydantic import BaseModel

from modules.module6_standards.fhir_export import build_diagnostic_report

router = APIRouter()


class FHIRExportRequest(BaseModel):
    patient_abha_id: str
    submission_id: str
    icd11_code: str
    disease_name: str
    confidence: float
    verifying_practitioner_id: str


@router.get("/health")
async def standards_health():
    return {"status": "ok", "module": "module6_standards"}


@router.post("/fhir/diagnostic-report")
async def export_fhir_report(req: FHIRExportRequest):
    """
    Builds a FHIR R4 DiagnosticReport for a clinician-verified submission.
    Caller is responsible for ensuring this submission actually IS
    verified (i.e. exists in the Verified Index Collection) before calling
    this — this endpoint does not check that itself yet.
    """
    report = build_diagnostic_report(
        patient_abha_id=req.patient_abha_id,
        submission_id=req.submission_id,
        icd11_code=req.icd11_code,
        disease_name=req.disease_name,
        confidence=req.confidence,
        verifying_practitioner_id=req.verifying_practitioner_id,
    )
    return report