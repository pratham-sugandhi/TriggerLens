"""Safety checks for non-medical stress-awareness output."""

from pydantic import BaseModel, ConfigDict, Field

from triggerlens.schemas.analysis import DISCLAIMER, ReflectionAnalysis

# Matched against the explanation and suggestions only. The required disclaimer
# is allowed to say "not a medical diagnosis".
_BANNED_PHRASES = (
    "diagnos",
    "prescription",
    "medication",
    "dosage",
    "antidepress",
    "you should take",
    "treatment plan",
)


class SafetyReport(BaseModel):
    """Result of the Phase 1 safety check."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    errors: list[str] = Field(default_factory=list)


def validate_output_safety(analysis: ReflectionAnalysis) -> SafetyReport:
    """Reject medical advice and mismatched source/mock flags."""
    errors: list[str] = []
    if analysis.source == "deterministic_mock" and analysis.is_mock is not True:
        errors.append("Deterministic mock analysis must have is_mock=True.")
    elif analysis.source == "gemini" and analysis.is_mock is not False:
        errors.append("Gemini analysis must have is_mock=False.")

    scanned = " ".join(
        [
            analysis.explanation,
            *analysis.suggestions,
            *analysis.emotional_indicators,
            *analysis.stress_signals,
            *analysis.possible_stress_factors,
            *analysis.evidence,
            *analysis.missing_information,
        ]
    ).lower()
    for phrase in _BANNED_PHRASES:
        if phrase in scanned:
            errors.append(f"Non-medical safety check failed: found '{phrase}'.")

    if analysis.disclaimer != DISCLAIMER:
        errors.append("Disclaimer must use the standard non-medical wording.")

    return SafetyReport(passed=not errors, errors=errors)
