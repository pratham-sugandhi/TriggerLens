"""Deterministic stand-in for reflection analysis.

This module does not call a language model. It maps a fixed phrase list and
lifestyle thresholds onto the structured analysis schema so the graph can run
before a provider is selected.
"""

from triggerlens.schemas.analysis import DISCLAIMER, ReflectionAnalysis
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


def analyze_reflection(checkin: CheckInInput) -> ReflectionAnalysis:
    """Build a structured mock analysis from one validated check-in."""
    signals = _signals_for(checkin)
    return ReflectionAnalysis(
        stress_signals=signals,
        themes=_themes_for(checkin, signals),
        explanation=_explanation_for(signals),
        suggestions=_suggestions_for(checkin, signals),
        safety_notes=[
            "TriggerLens does not diagnose conditions or recommend treatment.",
        ],
        disclaimer=DISCLAIMER,
        is_mock=True,
        source="deterministic_mock",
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
