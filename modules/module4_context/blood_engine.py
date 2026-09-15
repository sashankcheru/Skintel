"""
Module 4 — blood_engine.py
Manual blood-entry comparison against the rulebook's blood_logic.
Only called when check_systemic_gate() (clinical_engine.py) triggers.

blood_logic format is NOT uniform across the rulebook (confirmed from
seed_knowledge.py) — three shapes exist:
  1. {"min": X, "max": Y, "unit": "..."}  — numeric range
  2. "elevated" / "normal" / "low" / etc. — qualitative string
  3. "positive_in_30_percent" etc.        — descriptive string, not
     machine-comparable without a real patient value of the same kind
     (e.g. "ana": "positive") — these are flagged, not silently skipped.
"""

from modules.module4_context.clinical_engine import fetch_rule


def _compare_marker(rule_value, patient_value) -> str:
    """Returns 'support', 'contradict', or 'uncomparable'."""
    if isinstance(rule_value, dict) and "min" in rule_value:
        if not isinstance(patient_value, (int, float)):
            return "uncomparable"
        lo = rule_value.get("min", float("-inf"))
        hi = rule_value.get("max", float("inf"))
        return "support" if lo <= patient_value <= hi else "contradict"

    if isinstance(rule_value, str):
        if isinstance(patient_value, str):
            # Qualitative-vs-qualitative: e.g. rule says "elevated",
            # patient entry says "elevated" or "normal"
            return "support" if rule_value.lower() == patient_value.lower() else "contradict"
        # Qualitative rule but numeric patient value with no threshold
        # given — can't honestly judge "elevated" against a raw number
        # without knowing the lab's normal range. Flag, don't guess.
        return "uncomparable"

    return "uncomparable"


async def confirm_blood_markers(disease: str, patient_blood: dict) -> dict:
    """
    patient_blood: flat dict of marker_name -> value, e.g.
        {"wbc": 13500, "crp": 4.2, "ana": "positive"}
    Field names should match the rulebook's blood_logic keys for that
    disease (wbc, crp, esr, ana, eosinophils, etc.) — partial overlap
    is fine, unmatched fields are simply not evaluated.
    """
    rule = await fetch_rule(disease)

    if rule is None or "blood_logic" not in rule:
        return {
            "disease": disease,
            "signal": "insufficient_rule_data",
            "matched_markers": [],
            "contradicted_markers": [],
            "uncomparable_markers": [],
        }

    blood_logic = rule["blood_logic"]

    # "status": "normal" entries (Tinea, Contact Dermatitis, Vitiligo, etc.)
    # mean the whole disease should show no blood abnormality at all —
    # different shape from per-marker comparison, handled separately.
    if blood_logic.get("status") == "normal":
        flagged = [k for k, v in patient_blood.items() if isinstance(v, (int, float)) and v <= 0]
        matched = [] if flagged else list(patient_blood.keys())
        return {
            "disease": disease,
            "signal": "supporting" if not flagged else "contradicting",
            "support_strength": len(matched),
            "contradict_strength": len(flagged),
            "matched_markers": matched,
            "contradicted_markers": flagged,
            "uncomparable_markers": [],
        }

    supports, contradicts, uncomparable = [], [], []
    for marker, rule_value in blood_logic.items():
        if marker in ("note",) or marker not in patient_blood:
            continue
        outcome = _compare_marker(rule_value, patient_blood[marker])
        if outcome == "support":
            supports.append(marker)
        elif outcome == "contradict":
            contradicts.append(marker)
        else:
            uncomparable.append(marker)

    if not supports and not contradicts:
        signal = "neutral"
    elif len(supports) > len(contradicts):
        signal = "supporting"
    elif len(contradicts) > len(supports):
        signal = "contradicting"
    else:
        signal = "neutral"

    return {
        "disease": disease,
        "signal": signal,
        "support_strength": len(supports),
        "contradict_strength": len(contradicts),
        "matched_markers": supports,
        "contradicted_markers": contradicts,
        "uncomparable_markers": uncomparable,
    }