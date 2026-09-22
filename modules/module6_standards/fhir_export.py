"""
Module 6 — fhir_export.py
Serializes a completed, clinician-verified assessment as a FHIR R4
DiagnosticReport resource, for ABDM Care Context Push / EHR interoperability.

Only call this AFTER clinician verification (Module 1's Verified Index) —
per the Telemedicine Practice Guidelines, an unverified AI output should
never be pushed into a patient's permanent health record as a diagnosis.
"""

from datetime import datetime, timezone


def build_diagnostic_report(
    patient_abha_id: str,
    submission_id: str,
    icd11_code: str,
    disease_name: str,
    confidence: float,
    verifying_practitioner_id: str,
    verified_at: datetime = None,
) -> dict:
    """
    Returns a FHIR R4 DiagnosticReport resource as a plain dict, ready for
    json.dumps() or direct submission to an ABDM Health Information Provider
    gateway. This is a minimal, illustrative structure — a real ABDM
    integration needs the full Bundle wrapper, Patient/Practitioner
    resource references, and Consent Manager flow, not just this report.
    """
    verified_at = verified_at or datetime.now(timezone.utc)

    return {
        "resourceType": "DiagnosticReport",
        "status": "final",
        "code": {
            "coding": [
                {
                    "system": "http://id.who.int/icd/release/11/mms",
                    "code": icd11_code,
                    "display": disease_name,
                }
            ]
        },
        "subject": {
            "reference": f"Patient/{patient_abha_id}"
        },
        "resultsInterpreter": [
            {
                "reference": f"Practitioner/{verifying_practitioner_id}"
            }
        ],
        "issued": verified_at.isoformat(),
        "conclusion": (
            f"AI-assisted screening suggested {disease_name} "
            f"(model confidence: {confidence:.1%}), confirmed by "
            f"clinician review."
        ),
        "extension": [
            {
                "url": "https://skintel.local/fhir/StructureDefinition/submission-id",
                "valueString": submission_id,
            },
            {
                "url": "https://skintel.local/fhir/StructureDefinition/ai-confidence",
                "valueDecimal": round(confidence, 4),
            },
        ],
    }