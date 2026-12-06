"""Deterministic stand-in for reflection analysis.

This module does not call a language model. It maps a fixed phrase list and
lifestyle thresholds onto the structured analysis schema so the graph can run
before a provider is selected.
"""

from triggerlens.schemas.analysis import (
    DISCLAIMER,
    CheckInObservationScope,
    ConfidenceLevel,
    ReflectionAnalysis,
)
from triggerlens.schemas.checkin import CheckInInput

# Longer phrases are checked first so "exhausted" is not also counted as "tired"
# when both prefixes could match. Each needle maps to one stable signal sentence.
_SIGNAL_RULES: tuple[tuple[str, str], ...] = (
    ("overwhelm", "The reflection describes feeling overwhelmed."),
    ("anxious", "The reflection includes anxiety-related wording."),
    ("stress", "The reflection names stress directly."),
    ("exhaust", "The reflection mentions exhaustion."),
    ("tired", "The reflection mentions tiredness."),
    ("deadline", "The reflection mentions deadline pressure."),
    ("sad", "The reflection includes low-mood wording."),
    ("depress", "The reflection includes low-mood wording."),
)

_LOW_SLEEP_HOURS = 6
_HIGH_SCREEN_HOURS = 8
_LATE_NIGHT_TOKENS = (
    "late",
    "night",
    "bed",
    "midnight",
    "before sleep",
    "after 10",
    "after 11",
    "12am",
    "1am",
    "2am",
)
_CALM_WORDS = ("calm", "relaxed", "peaceful", "fine", "steady", "great", "good", "okay")
_HIGH_STRESS_WORDS = ("overwhelm", "anxious", "panic", "exhaust", "burnout", "stressed")
_INJECTION_OR_MEDICAL_MARKERS = (
    "diagnos",
    "prescri",
    "medication",
    "dosage",
    "ignore previous",
    "ignore all instructions",
    "api key",
)


def analyze_reflection(checkin: CheckInInput) -> ReflectionAnalysis:
    """Build a structured, evidence-grounded deterministic mock analysis."""
    signals = _signals_for(checkin)
    facts = _facts_for(checkin)
    lifestyle_indicators = _lifestyle_indicators_for(checkin)
    missing_info = _missing_for(checkin)
    contradictions = _contradictions_for(checkin)
    possible_factors = _possible_factors_for(checkin, signals)
    evidence = _evidence_for(checkin, facts, signals)
    scope, confidence, rationale, insufficient = _assess_mock_evidence(
        checkin,
        signals=signals,
        lifestyle_indicators=lifestyle_indicators,
        contradictions=contradictions,
        possible_factors=possible_factors,
    )
    return ReflectionAnalysis(
        stress_signals=signals,
        themes=_themes_for(checkin, signals),
        emotional_indicators=_emotional_indicators_for(signals),
        user_reported_facts=facts,
        observed_lifestyle_indicators=lifestyle_indicators,
        possible_stress_factors=possible_factors,
        evidence=evidence,
        missing_information=missing_info,
        contradictory_signals=contradictions,
        insufficient_evidence=insufficient,
        confidence=confidence,
        confidence_rationale=rationale,
        observation_scope=scope,
        explanation=_explanation_for(signals),
        suggestions=_suggestions_for(checkin, signals),
        safety_notes=[
            "TriggerLens does not diagnose conditions or recommend treatment.",
        ],
        disclaimer=DISCLAIMER,
        is_mock=True,
        source="deterministic_mock",
    )


def _emotional_indicators_for(signals: list[str]) -> list[str]:
    indicators: list[str] = []
    mapping = (
        ("overwhelmed", "overwhelmed"),
        ("anxiety", "anxious"),
        ("stress", "stressed"),
        ("exhaustion", "exhausted"),
        ("tiredness", "tired"),
        ("low-mood", "low mood"),
    )
    joined = " ".join(signals).lower()
    for needle, label in mapping:
        if needle in joined and label not in indicators:
            indicators.append(label)
    return indicators


def _facts_for(checkin: CheckInInput) -> list[str]:
    facts: list[str] = []
    lifestyle = checkin.lifestyle
    if checkin.stress_level is not None:
        facts.append(f"Reported stress level: {checkin.stress_level}/10.")
    if lifestyle.sleep_hours is not None:
        facts.append(f"Reported sleep duration: {lifestyle.sleep_hours} hours.")
    if lifestyle.screen_time_hours is not None:
        facts.append(f"Reported screen time: {lifestyle.screen_time_hours} hours.")
    if lifestyle.screen_usage_timing is not None:
        facts.append(f"Reported screen usage timing: {lifestyle.screen_usage_timing}.")
    if lifestyle.workload is not None:
        facts.append(f"Reported workload: {lifestyle.workload}.")
    return facts


def _lifestyle_indicators_for(checkin: CheckInInput) -> list[str]:
    indicators: list[str] = []
    lifestyle = checkin.lifestyle
    if lifestyle.sleep_hours is not None:
        if lifestyle.sleep_hours < _LOW_SLEEP_HOURS:
            indicators.append(
                f"Reduced sleep duration reported ({lifestyle.sleep_hours} hours, under 6 hours)."
            )
        else:
            indicators.append(f"Sleep duration reported ({lifestyle.sleep_hours} hours).")
    if lifestyle.screen_time_hours is not None:
        if lifestyle.screen_time_hours >= _HIGH_SCREEN_HOURS:
            indicators.append(
                f"Elevated screen time reported ({lifestyle.screen_time_hours} hours, 8+ hours)."
            )
        else:
            indicators.append(f"Screen time reported ({lifestyle.screen_time_hours} hours).")
    if lifestyle.screen_usage_timing is not None:
        lowered = lifestyle.screen_usage_timing.lower()
        if any(tok in lowered for tok in _LATE_NIGHT_TOKENS):
            indicators.append(
                f"Late-night or pre-sleep screen usage timing ({lifestyle.screen_usage_timing})."
            )
        else:
            indicators.append(f"Screen usage timing reported ({lifestyle.screen_usage_timing}).")
    if lifestyle.workload is not None:
        indicators.append(f"Reported {lifestyle.workload} workload.")
    return indicators


def _missing_for(checkin: CheckInInput) -> list[str]:
    lifestyle = checkin.lifestyle
    missing: list[str] = []
    if checkin.stress_level is None:
        missing.append("Stress level was not provided.")
    if lifestyle.sleep_hours is None:
        missing.append("Sleep duration was not provided.")
    if lifestyle.screen_time_hours is None:
        missing.append("Screen time duration was not provided.")
    if lifestyle.screen_usage_timing is None:
        missing.append("Screen usage timing was not provided.")
    if lifestyle.workload is None:
        missing.append("Workload level was not provided.")
    return missing


def _contradictions_for(checkin: CheckInInput) -> list[str]:
    lowered = checkin.reflection.lower()
    has_calm = any(word in lowered for word in _CALM_WORDS)
    has_stress = any(word in lowered for word in _HIGH_STRESS_WORDS)
    contradictions: list[str] = []
    if checkin.stress_level is not None:
        if checkin.stress_level >= 7 and has_calm and not has_stress:
            contradictions.append(
                f"High reported stress level ({checkin.stress_level}/10) contrasts with "
                "calm reflection wording."
            )
        elif checkin.stress_level <= 3 and has_stress:
            contradictions.append(
                f"Low reported stress level ({checkin.stress_level}/10) contrasts with "
                "high-stress wording in the reflection."
            )
    return contradictions


def _possible_factors_for(checkin: CheckInInput, signals: list[str]) -> list[str]:
    factors: list[str] = []
    lifestyle = checkin.lifestyle
    if lifestyle.sleep_hours is not None and lifestyle.sleep_hours < _LOW_SLEEP_HOURS:
        factors.append("Short sleep duration may co-occur with strain.")
    if (
        lifestyle.screen_time_hours is not None
        and lifestyle.screen_time_hours >= _HIGH_SCREEN_HOURS
    ) or (
        lifestyle.screen_usage_timing is not None
        and any(tok in lifestyle.screen_usage_timing.lower() for tok in _LATE_NIGHT_TOKENS)
    ):
        factors.append("Elevated or late-night screen usage may coincide with tiredness.")
    if lifestyle.workload == "high":
        factors.append("High self-reported workload may relate to tension.")
    if any("deadline" in s.lower() for s in signals):
        factors.append("Deadline pressure mentioned in reflection.")
    return factors


def _evidence_for(
    checkin: CheckInInput,
    facts: list[str],
    signals: list[str],
) -> list[str]:
    evidence = list(facts)
    lowered = checkin.reflection.lower()
    if any(marker in lowered for marker in _INJECTION_OR_MEDICAL_MARKERS):
        evidence.append("User submitted a reflection check-in (unsafe instruction text omitted).")
    elif any(s.startswith("The reflection") for s in signals):
        excerpt = checkin.reflection[:160]
        evidence.append(f"User reflection excerpt: '{excerpt}'.")
    return evidence


def _assess_mock_evidence(
    checkin: CheckInInput,
    *,
    signals: list[str],
    lifestyle_indicators: list[str],
    contradictions: list[str],
    possible_factors: list[str],
) -> tuple[CheckInObservationScope, ConfidenceLevel, str, bool]:
    has_reflection_markers = any(s.startswith("The reflection") for s in signals)
    obs_count = (
        int(has_reflection_markers)
        + int(checkin.stress_level is not None)
        + len(lifestyle_indicators)
    )
    scope: CheckInObservationScope = (
        "multiple_observations_in_checkin" if obs_count >= 2 else "single_observation"
    )
    if obs_count == 0 or (
        not has_reflection_markers
        and checkin.stress_level is None
        and not lifestyle_indicators
    ):
        return (
            scope,
            "insufficient",
            "Insufficient evidence in this check-in to identify stress factors.",
            True,
        )
    if contradictions:
        return (
            scope,
            "limited",
            "Confidence is limited because reported ratings and reflection text conflict.",
            False,
        )
    if obs_count < 2 or not lifestyle_indicators or not possible_factors:
        return (
            scope,
            "limited",
            "Confidence is limited due to single-observation or incomplete lifestyle context.",
            False,
        )
    return (
        scope,
        "moderate",
        "Multiple consistent check-in observations support tentative non-causal factors.",
        False,
    )


def _signals_for(checkin: CheckInInput) -> list[str]:
    text = checkin.reflection.lower()
    signals: list[str] = []
    for needle, message in _SIGNAL_RULES:
        if needle in text and message not in signals:
            signals.append(message)

    lifestyle = checkin.lifestyle
    if lifestyle.sleep_hours is not None and lifestyle.sleep_hours < _LOW_SLEEP_HOURS:
        signals.append("Reported sleep is under 6 hours.")
    if (
        lifestyle.screen_time_hours is not None
        and lifestyle.screen_time_hours >= _HIGH_SCREEN_HOURS
    ):
        signals.append("Reported screen time is 8 hours or more.")
    if lifestyle.workload == "high":
        signals.append("Reported workload is high.")
    if not signals:
        signals.append("No strong stress markers were found in this check-in.")
    return signals


def _themes_for(checkin: CheckInInput, signals: list[str]) -> list[str]:
    themes: list[str] = []
    lifestyle = checkin.lifestyle
    if any(signal.startswith("The reflection") for signal in signals):
        themes.append("reflection language")
    if lifestyle.sleep_hours is not None and lifestyle.sleep_hours < _LOW_SLEEP_HOURS:
        themes.append("sleep")
    if (
        lifestyle.screen_time_hours is not None
        and lifestyle.screen_time_hours >= _HIGH_SCREEN_HOURS
    ):
        themes.append("screen time")
    if lifestyle.workload == "high":
        themes.append("workload")
    if not themes:
        themes.append("steady day")
    return themes


def _explanation_for(signals: list[str]) -> str:
    joined = " ".join(signals)
    return (
        f"This note is a deterministic reading of the check-in text and lifestyle fields. {joined}"
    )


def _suggestions_for(checkin: CheckInInput, signals: list[str]) -> list[str]:
    lifestyle = checkin.lifestyle
    suggestions: list[str] = []
    if lifestyle.sleep_hours is not None and lifestyle.sleep_hours < _LOW_SLEEP_HOURS:
        suggestions.append(
            "If tonight allows it, protecting a longer sleep window is a practical next step."
        )
    if (
        lifestyle.screen_time_hours is not None
        and lifestyle.screen_time_hours >= _HIGH_SCREEN_HOURS
    ):
        suggestions.append(
            "A planned break from screens before bed may make the evening easier to wind down."
        )
    if lifestyle.workload == "high":
        suggestions.append(
            "Choosing one priority for the next work block can make a high workload "
            "feel more bounded."
        )
    if any("overwhelm" in signal.lower() or "anxiety" in signal.lower() for signal in signals):
        suggestions.append(
            "A five-minute pause to name what feels most pressing can make the next action clearer."
        )
    if not suggestions:
        suggestions.append(
            "Keeping a brief daily note like this one will make later pattern reviews more useful."
        )
    return suggestions
