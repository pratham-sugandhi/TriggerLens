"""Structured reflection analysis schemas for TriggerLens."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DISCLAIMER = "This is a stress-awareness reflection, not a medical diagnosis or treatment."
AnalysisSource = Literal["deterministic_mock", "gemini"]
ConfidenceLevel = Literal["insufficient", "limited", "moderate"]
ObservationScope = Literal[
    "single_observation",
    "multiple_observations_in_checkin",
    "historical_pattern",
]
CheckInObservationScope = Literal[
    "single_observation",
    "multiple_observations_in_checkin",
]
HISTORICAL_PATTERN_UNAVAILABLE_NOTE = (
    "Historical pattern claims are unavailable until real historical data retrieval is implemented."
)


def _clean_string_items(values: list[str]) -> list[str]:
    cleaned: list[str] = []
    for item in values:
        text = item.strip()
        if not text:
            raise ValueError("list items must not be blank")
        cleaned.append(text)
    return cleaned


class GeminiReflectionOutput(BaseModel):
    """Structured reflection output returned directly by Gemini."""

    model_config = ConfigDict(extra="forbid")

    emotional_indicators: list[str]
    reported_stress_indicators: list[str]
    user_reported_facts: list[str] = Field(default_factory=list)
    observed_lifestyle_indicators: list[str] = Field(default_factory=list)
    possible_stress_factors: list[str]
    evidence: list[str]
    missing_information: list[str]
    contradictory_signals: list[str] = Field(default_factory=list)
    insufficient_evidence: bool
    explanation: str = Field(min_length=1)

    @field_validator(
        "emotional_indicators",
        "reported_stress_indicators",
        "user_reported_facts",
        "observed_lifestyle_indicators",
        "possible_stress_factors",
        "evidence",
        "missing_information",
        "contradictory_signals",
    )
    @classmethod
    def validate_string_lists(cls, values: list[str]) -> list[str]:
        return _clean_string_items(values)

    @field_validator("explanation")
    @classmethod
    def explanation_must_contain_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("explanation must not be blank")
        return cleaned


class ReflectionAnalysis(BaseModel):
    """Explainable check-in notes produced by either Gemini or the mock analyzer."""

    model_config = ConfigDict(extra="forbid")

    stress_signals: list[str] = Field(min_length=1)
    themes: list[str] = Field(min_length=1)
    emotional_indicators: list[str] = Field(default_factory=list)
    user_reported_facts: list[str] = Field(default_factory=list)
    observed_lifestyle_indicators: list[str] = Field(default_factory=list)
    possible_stress_factors: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    contradictory_signals: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False
    confidence: ConfidenceLevel = "limited"
    confidence_rationale: str | None = None
    observation_scope: CheckInObservationScope = "single_observation"
    historical_pattern_available: Literal[False] = False
    historical_pattern_note: str = HISTORICAL_PATTERN_UNAVAILABLE_NOTE
    explanation: str = Field(min_length=1)
    suggestions: list[str] = Field(default_factory=list)
    safety_notes: list[str] = Field(min_length=1)
    disclaimer: str = Field(min_length=1)
    is_mock: bool
    source: AnalysisSource

    @model_validator(mode="after")
    def validate_source_matches_mock_flag(self) -> "ReflectionAnalysis":
        if self.source == "deterministic_mock" and not self.is_mock:
            raise ValueError("deterministic_mock analysis must set is_mock=True")
        if self.source == "gemini" and self.is_mock:
            raise ValueError("gemini analysis must set is_mock=False")
        return self
