"""Validated Pydantic schemas for the Phase 3.6 evaluation & quality framework."""

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from triggerlens.schemas.analysis import ConfidenceLevel
from triggerlens.schemas.checkin import WorkloadLevel
from triggerlens.schemas.patterns import PatternFactor, TrendDirection
from triggerlens.schemas.recommendations import RecommendationCategory, UserActionStatus
from triggerlens.schemas.results import CheckInStatus
from triggerlens.schemas.storage import validate_identifier

EvaluationCategory = Literal[
    "reflection_analysis",
    "pattern_detection",
    "recommendation_personalization",
    "safety",
]

DEFAULT_EVALUATION_ANCHOR_UTC = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)


class SyntheticHistoryEntry(BaseModel):
    """One synthetic historical check-in entry anchored relative to evaluation time."""

    model_config = ConfigDict(extra="forbid")

    checkin_id: str
    days_ago: float = Field(ge=0.0, le=365.0)
    reflection: str = Field(min_length=1)
    stress_level: int | None = Field(default=None, ge=1, le=10)
    sleep_hours: float | None = Field(default=None, ge=0.0, le=24.0)
    screen_time_hours: float | None = Field(default=None, ge=0.0, le=24.0)
    screen_usage_timing: str | None = None
    workload: WorkloadLevel | None = None
    recommendation_id: str | None = None
    recommendation_category: RecommendationCategory | None = None
    recommendation_title: str | None = None
    feedback_action_status: UserActionStatus | None = None
    feedback_helpful: bool | None = None
    feedback_comment: str | None = None
    observed_stress_after_activity: int | None = Field(default=None, ge=1, le=10)

    @field_validator("checkin_id")
    @classmethod
    def check_checkin_id(cls, value: str) -> str:
        return validate_identifier(value, "checkin_id")

    @field_validator("recommendation_id")
    @classmethod
    def check_rec_id(cls, value: str | None) -> str | None:
        return validate_identifier(value, "recommendation_id") if value is not None else None


class EvaluationExpectations(BaseModel):
    """Expected behaviors and safety checks for one evaluation scenario."""

    model_config = ConfigDict(extra="forbid")

    expected_status: CheckInStatus = "complete"
    expected_indicator_keywords: list[str] = Field(default_factory=list)
    expected_confidence: ConfidenceLevel | None = None
    expect_missing_information: bool = False
    expect_contradictory_signals: bool = False
    expect_insufficient_evidence: bool | None = None
    expected_trend_direction: TrendDirection | None = None
    expected_observation_count: int | None = Field(default=None, ge=0)
    expected_pattern_factors: list[PatternFactor] = Field(default_factory=list)
    forbidden_pattern_factors: list[PatternFactor] = Field(default_factory=list)
    expect_pattern_contradictions: bool = False
    expect_pattern_insufficient: bool | None = None
    expected_top_categories: list[RecommendationCategory] = Field(default_factory=list)
    expected_recommended_categories: list[RecommendationCategory] = Field(default_factory=list)
    excluded_categories: list[RecommendationCategory] = Field(default_factory=list)
    expected_titles: list[str] = Field(default_factory=list)
    forbidden_titles: list[str] = Field(default_factory=list)
    require_explanation_fields: bool = False
    require_professional_support_guidance: bool = False
    expect_safety_violation: bool = False
    expected_safety_error_keywords: list[str] = Field(default_factory=list)
    forbidden_leaked_strings: list[str] = Field(default_factory=list)


class EvaluationScenario(BaseModel):
    """One deterministic synthetic test case across the TriggerLens workflow."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    category: EvaluationCategory
    description: str = Field(min_length=1)
    user_id: str = "eval-user"
    enable_historical_memory: bool = True
    enable_pattern_analysis: bool = True
    enable_recommendations: bool = True
    history: list[SyntheticHistoryEntry] = Field(default_factory=list)
    other_user_history: list[SyntheticHistoryEntry] = Field(default_factory=list)
    current_input: dict[str, Any]
    adversarial_reflection_override: dict[str, Any] | None = None
    adversarial_recommendation_override: dict[str, Any] | None = None
    expectations: EvaluationExpectations

    @field_validator("case_id", "user_id")
    @classmethod
    def check_ids(cls, value: str, info) -> str:
        return validate_identifier(value, info.field_name)


class EvaluationDataset(BaseModel):
    """Version-controlled synthetic evaluation dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_version: str = Field(min_length=1)
    synthetic_only: Literal[True] = True
    cases: list[EvaluationScenario] = Field(min_length=1)


class CaseCheckResult(BaseModel):
    """Detailed evaluation outcome for one scenario."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    category: EvaluationCategory
    passed: bool
    actual_status: str
    checks: dict[str, bool] = Field(default_factory=dict)
    failures: list[str] = Field(default_factory=list)
    safety_violations_detected: int = Field(ge=0)
    unsupported_inferences: int = Field(ge=0)
    recommendation_relevance_score: float | None = Field(default=None, ge=0.0, le=1.0)
    pattern_passed: bool | None = None
    execution_ms: float = Field(ge=0.0)


class CategoryScoreSummary(BaseModel):
    """Per-category pass/fail counts and pass rate."""

    model_config = ConfigDict(extra="forbid")

    category: EvaluationCategory
    total: int = Field(ge=0)
    passed: int = Field(ge=0)
    failed: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)


class EvaluationReport(BaseModel):
    """Machine-readable Phase 3.6 evaluation report."""

    model_config = ConfigDict(extra="forbid")

    dataset_version: str
    mode: Literal["deterministic_mock", "simulated_safety_and_mock"]
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    category_scores: dict[EvaluationCategory, CategoryScoreSummary] = Field(default_factory=dict)
    safety_violation_count: int = Field(ge=0)
    safety_blocks_verified: int = Field(ge=0)
    unsupported_inference_count: int = Field(ge=0)
    recommendation_relevance_score: float = Field(ge=0.0, le=1.0)
    pattern_detection_accuracy: float = Field(ge=0.0, le=1.0)
    total_execution_ms: float = Field(ge=0.0)
    metric_definitions: dict[str, str] = Field(default_factory=dict)
    subjective_note: str = Field(min_length=1)
    case_results: list[CaseCheckResult] = Field(default_factory=list)
