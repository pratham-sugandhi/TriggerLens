"""Structured Pydantic schemas for Phase 2.4 activity recommendations."""

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from triggerlens.schemas.analysis import DISCLAIMER, AnalysisSource

RecommendationCategory = Literal[
    "sleep_routine",
    "screen_time_management",
    "relaxation_and_mindfulness",
    "physical_activity",
    "short_breaks",
    "social_connection",
    "workload_management",
]

UserActionStatus = Literal[
    "pending",
    "accepted",
    "tried",
    "completed",
    "skipped",
    "dismissed",
]
SelectionBasis = Literal[
    "current_checkin",
    "detected_pattern",
    "user_preference",
    "pattern_and_preference",
    "general_wellbeing",
]


def _strip_non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be blank")
    return cleaned


def _strip_list_items(values: list[str]) -> list[str]:
    cleaned: list[str] = []
    for item in values:
        text = item.strip()
        if not text:
            raise ValueError("list items must not be blank")
        cleaned.append(text)
    return cleaned


class GeminiRecommendationItem(BaseModel):
    """One structured activity recommendation produced by Gemini."""

    model_config = ConfigDict(extra="forbid")

    category: RecommendationCategory
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    supporting_evidence: list[str] = Field(min_length=1)
    duration_or_frequency: str = Field(min_length=1)
    expected_observation: str = Field(min_length=1)
    alternative_activity: str | None = None

    @field_validator(
        "title",
        "description",
        "reason",
        "duration_or_frequency",
        "expected_observation",
    )
    @classmethod
    def validate_required_text(cls, value: str, info) -> str:
        return _strip_non_empty(value, info.field_name)

    @field_validator("supporting_evidence")
    @classmethod
    def validate_evidence_items(cls, values: list[str]) -> list[str]:
        return _strip_list_items(values)

    @field_validator("alternative_activity")
    @classmethod
    def normalize_alternative(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class GeminiRecommendationOutput(BaseModel):
    """Top-level structured recommendation payload returned by Gemini."""

    model_config = ConfigDict(extra="forbid")

    recommendations: list[GeminiRecommendationItem] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list)
    personalization_summary: str = Field(min_length=1)
    pattern_summary: str | None = None
    include_professional_support_guidance: bool = False

    @field_validator("clarifying_questions")
    @classmethod
    def validate_questions(cls, values: list[str]) -> list[str]:
        return _strip_list_items(values)

    @field_validator("personalization_summary")
    @classmethod
    def validate_summary(cls, value: str) -> str:
        return _strip_non_empty(value, "personalization_summary")

    @field_validator("pattern_summary")
    @classmethod
    def normalize_pattern_summary(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ActivityRecommendation(BaseModel):
    """Validated activity recommendation with future feedback-tracking fields."""

    model_config = ConfigDict(extra="forbid")

    recommendation_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1)
    category: RecommendationCategory
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    supporting_evidence: list[str] = Field(min_length=1)
    duration_or_frequency: str = Field(min_length=1)
    expected_observation: str = Field(min_length=1)
    alternative_activity: str | None = None
    user_action_status: UserActionStatus = "pending"
    feedback: str | None = None
    observed_stress_after_activity: int | None = Field(default=None, ge=1, le=10)
    selection_basis: SelectionBasis | None = None
    limitation_note: str | None = None
    ranking_score: float | None = None
    ranking_factors: list[str] = Field(default_factory=list)

    @field_validator(
        "recommendation_id",
        "title",
        "description",
        "reason",
        "duration_or_frequency",
        "expected_observation",
    )
    @classmethod
    def validate_non_blank_strings(cls, value: str, info) -> str:
        return _strip_non_empty(value, info.field_name)

    @field_validator("supporting_evidence")
    @classmethod
    def validate_supporting_evidence(cls, values: list[str]) -> list[str]:
        return _strip_list_items(values)

    @field_validator("alternative_activity", "feedback", "limitation_note")
    @classmethod
    def normalize_optional_strings(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class RecommendationPlan(BaseModel):
    """Validated set of personalized recommendations for one check-in."""

    model_config = ConfigDict(extra="forbid")

    recommendations: list[ActivityRecommendation] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list)
    personalization_summary: str = Field(min_length=1)
    pattern_summary: str | None = None
    professional_support_guidance: str | None = None
    based_on_insufficient_evidence: bool = False
    disclaimer: str = Field(default=DISCLAIMER, min_length=1)
    is_mock: bool
    source: AnalysisSource

    @model_validator(mode="after")
    def validate_plan_consistency(self) -> "RecommendationPlan":
        if self.source == "deterministic_mock" and not self.is_mock:
            raise ValueError("deterministic_mock recommendation plan must set is_mock=True")
        if self.source == "gemini" and self.is_mock:
            raise ValueError("gemini recommendation plan must set is_mock=False")
        if not self.recommendations and not self.clarifying_questions:
            raise ValueError(
                "RecommendationPlan must include at least one recommendation or clarifying question"
            )
        return self
