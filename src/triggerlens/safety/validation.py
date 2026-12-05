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
    """Reject medical advice and any output that is not the Phase 1 mock.

    Phase 1 fixes `source` to `deterministic_mock` on the schema, so the mock
    check is a second guard for callers that build the model in code.
    """
    errors: list[str] = []
    if analysis.source != "deterministic_mock" or analysis.is_mock is not True:
        errors.append("Phase 1 analysis must be marked as a deterministic mock.")

    scanned = " ".join([analysis.explanation, *analysis.suggestions]).lower()
    for phrase in _BANNED_PHRASES:
        if phrase in scanned:
            errors.append(f"Non-medical safety check failed: found '{phrase}'.")

    if analysis.disclaimer != DISCLAIMER:
        errors.append("Disclaimer must use the standard non-medical wording.")

    return SafetyReport(passed=not errors, errors=errors)
