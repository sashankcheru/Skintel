"""
Module 5 — fusion_engine.py
Combines Module 3 (image), Module 4 (symptom + blood) signals into a
single adjusted confidence and final prediction.

v1 is RULE-BASED, not a trained cross-attention layer — there is no
labeled multimodal fusion training data yet. This combiner is designed to
be replaceable: swap combine_signals() for a learned model later without
touching the calling code, once enough verified submissions accumulate
(see Verified Index Collection, Brick 1.7).

Signal weighting rationale (see references/skintel_15_disease_dataset_plan.txt):
for the current 15-disease focus set, only 3 diseases have a genuinely
diagnostic blood marker — so blood signal is weighted lower by default
than image + symptom, and only participates at all when the systemic
gate actually triggered (Module 4's check_systemic_gate).
"""

from dataclasses import dataclass, field
from loguru import logger

# Default weights — image carries the most signal for this disease set,
# symptom pattern second, blood last (per the dataset plan's finding that
# most of these 15 diseases aren't blood-differentiated).
DEFAULT_WEIGHTS = {
    "image":   0.55,
    "symptom": 0.30,
    "blood":   0.15,
}

REFERRAL_CONFIDENCE_THRESHOLD = 0.75


@dataclass
class FusionResult:
    final_disease:       str
    final_confidence:    float
    stage1_triage:       str            # Benign | Inflammatory | Malignant | Unknown
    component_scores:    dict           # {"image": .., "symptom": .., "blood": ..}
    referral_flag:       bool
    referral_reasons:    list[str] = field(default_factory=list)


def _symptom_adjustment(symptom_result: dict) -> float:
    """
    Converts one disease's confirm_symptoms() output into a +/- adjustment.
    supporting -> positive nudge, contradicting -> negative nudge,
    neutral/insufficient_rule_data -> no adjustment (never guess).
    """
    signal = symptom_result.get("signal")
    support = symptom_result.get("support_strength", 0)
    contradict = symptom_result.get("contradict_strength", 0)

    if signal == "supporting":
        return min(0.15, 0.03 * support)
    if signal == "contradicting":
        return -min(0.25, 0.05 * contradict)
    return 0.0   # neutral or insufficient_rule_data — no adjustment, stated not guessed


def _blood_adjustment(blood_result: dict | None) -> float:
    """
    Converts confirm_blood_markers() output into a +/- adjustment.
    Returns 0.0 if blood was never collected (systemic gate didn't trigger)
    — blood NOT APPLICABLE is treated as neutral, never as evidence against.
    """
    if blood_result is None:
        return 0.0

    signal = blood_result.get("signal")
    support = blood_result.get("support_strength", 0)
    contradict = blood_result.get("contradict_strength", 0)

    if signal == "supporting":
        return min(0.10, 0.02 * support)
    if signal == "contradicting":
        return -min(0.15, 0.03 * contradict)
    return 0.0   # neutral / insufficient_rule_data


def combine_signals(
    image_prediction: dict,          # {"disease": str, "confidence": float, "top3": [...]}
    symptom_result:   dict,          # one entry from confirm_symptoms() for this disease
    blood_result:     dict | None,   # one entry from confirm_blood_markers(), or None if gate didn't trigger
    stage1_triage:    str = "Unknown",
    weights:          dict = None,
) -> FusionResult:
    """
    Main entry point. Combines all available signals for the TOP-1 predicted
    disease into a final adjusted confidence and referral decision.
    """
    weights = weights or DEFAULT_WEIGHTS
    disease = image_prediction["disease"]
    base_confidence = image_prediction["confidence"]

    symptom_adj = _symptom_adjustment(symptom_result)
    blood_adj = _blood_adjustment(blood_result)

    # Weighted combination: base image confidence adjusted by symptom/blood
    # signals, each scaled by its configured weight relative to image's weight.
    adjusted = base_confidence \
        + (symptom_adj * (weights["symptom"] / weights["image"])) \
        + (blood_adj * (weights["blood"] / weights["image"]))

    final_confidence = max(0.0, min(1.0, adjusted))

    component_scores = {
        "image":   round(base_confidence, 4),
        "symptom": round(symptom_adj, 4),
        "blood":   round(blood_adj, 4),
    }

    # Referral logic — per roadmap Part 6.3
    reasons = []
    if final_confidence < REFERRAL_CONFIDENCE_THRESHOLD:
        reasons.append(f"Confidence {final_confidence:.1%} below {REFERRAL_CONFIDENCE_THRESHOLD:.0%} threshold")
    if stage1_triage == "Malignant":
        reasons.append("Stage 1 triage returned Malignant — mandatory review regardless of confidence")
    if symptom_result.get("signal") == "contradicting":
        reasons.append("Symptom confirmation contradicts image prediction")
    if blood_result is not None and blood_result.get("signal") == "contradicting":
        reasons.append("Blood confirmation contradicts image prediction")

    referral_flag = len(reasons) > 0

    logger.info(
        f"Fusion [{disease}]: base={base_confidence:.3f} -> final={final_confidence:.3f} "
        f"(symptom_adj={symptom_adj:+.3f}, blood_adj={blood_adj:+.3f}) "
        f"referral={referral_flag}"
    )

    return FusionResult(
        final_disease=disease,
        final_confidence=round(final_confidence, 4),
        stage1_triage=stage1_triage,
        component_scores=component_scores,
        referral_flag=referral_flag,
        referral_reasons=reasons,
    )