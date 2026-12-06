"""Structured Pydantic output models for Phase 3.4 deterministic pattern analysis."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from triggerlens.schemas.analysis import ConfidenceLevel
from triggerlens.schemas.memory import HistoricalDateRange
from triggerlens.schemas.storage import (
    HistoryState,
    ensure_utc_datetime,
    validate_identifier,
)

PatternFactor = Literal[
    "screen_usage_duration",
    "screen_usage_timing",
    "sleep_duration",
    "workload",
    "reported_stress_factor",
    "recommendation_follow_through",
]
TrendDirection = Literal["increasing", "decreasing", "stable", "insufficient_data"]
EvidencePolarity = Literal["supporting", "contradictory", "missing"]
DataQualityLevel = Literal["insufficient", "sparse", "fair", "good"]


class PatternEvidence(BaseModel):
    """Single timestamped historical observation linked to a pattern evaluation."""

    model_config = ConfigDict(extra="forbid")

    checkin_id: str
    observed_at: datetime
    factor: str = Field(min_length=1)
    observation: str = Field(min_length=1)
    stress_level: int | None = Field(default=None, ge=1, le=10)
    polarity: EvidencePolarity

    @field_validator("checkin_id")
    @classmethod
    def check_checkin_id(cls, value: str) -> str:
        return validate_identifier(value, "checkin_id")

    @field_validator("observed_at")
    @classmethod
    def check_observed_at(cls, value: datetime) -> datetime:
        return ensure_utc_datetime(value, "observed_at")


class PatternConfidence(BaseModel):
    """Deterministic evidence-based confidence assessment for a pattern or run."""

    model_config = ConfigDict(extra="forbid")

    level: ConfidenceLevel
    observation_count: int = Field(ge=0)
    supporting_count: int = Field(default=0, ge=0)
    contradictory_count: int = Field(default=0, ge=0)
    consistency_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    data_quality: DataQualityLevel
    rationale: str = Field(min_length=1)


class TrendSummary(BaseModel):
    """Deterministic time-aware summary of reported stress ratings."""

    model_config = ConfigDict(extra="forbid")

    direction: TrendDirection
    observation_count: int = Field(ge=0)
    total_checkins_in_period: int = Field(ge=0)
    observation_period: HistoricalDateRange | None = None
    first_timestamp: datetime | None = None
    last_timestamp: datetime | None = None
    earliest_stress_level: int | None = Field(default=None, ge=1, le=10)
    latest_stress_level: int | None = Field(default=None, ge=1, le=10)
    mean_stress_level: float | None = Field(default=None, ge=1.0, le=10.0)
    early_half_mean: float | None = Field(default=None, ge=1.0, le=10.0)
    recent_half_mean: float | None = Field(default=None, ge=1.0, le=10.0)
    delta: float | None = None
    slope_per_day: float | None = None
    irregular_spacing_detected: bool = False
    missing_stress_count: int = Field(default=0, ge=0)
    calculation_method: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("first_timestamp", "last_timestamp")
    @classmethod
    def check_timestamps(cls, value: datetime | None, info) -> datetime | None:
        return ensure_utc_datetime(value, info.field_name) if value is not None else None


class DetectedPattern(BaseModel):
    """One recurring non-causal association supported by >= 2 historical observations."""

    model_config = ConfigDict(extra="forbid")

    pattern_id: str
    factor: PatternFactor
    factor_label: str = Field(min_length=1)
    observation_period: HistoricalDateRange | None = None
    supporting_observation_count: int = Field(ge=2)
    total_evaluated_observations: int = Field(ge=2)
    supporting_evidence: list[PatternEvidence] = Field(default_factory=list)
    contradictory_evidence: list[PatternEvidence] = Field(default_factory=list)
    missing_data_count: int = Field(default=0, ge=0)
    missing_or_contradictory_notes: list[str] = Field(default_factory=list)
    confidence: ConfidenceLevel
    confidence_details: PatternConfidence
    explanation: str = Field(min_length=1)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("pattern_id")
    @classmethod
    def check_pattern_id(cls, value: str) -> str:
        return validate_identifier(value, "pattern_id")


class PatternAnalysisResult(BaseModel):
    """Top-level deterministic Phase 3.4 cross-check-in pattern & trend output."""

    model_config = ConfigDict(extra="forbid")

    implemented: bool = True
    user_id: str | None = None
    history_status: HistoryState = "NEW_USER"
    observation_period: HistoricalDateRange | None = None
    total_checkins_analyzed: int = Field(default=0, ge=0)
    insufficient_evidence: bool = True
    trend: TrendSummary
    patterns: list[DetectedPattern] = Field(default_factory=list)
    contradictory_observations: list[PatternEvidence] = Field(default_factory=list)
    missing_data_summary: dict[str, int] = Field(default_factory=dict)
    confidence: PatternConfidence
    statistical_significance_claimed: Literal[False] = False
    causation_claimed: Literal[False] = False
    limitations: list[str] = Field(default_factory=list)
    note: str = Field(min_length=1)

    @field_validator("user_id")
    @classmethod
    def check_user_id(cls, value: str | None) -> str | None:
        return validate_identifier(value, "user_id") if value is not None else None
