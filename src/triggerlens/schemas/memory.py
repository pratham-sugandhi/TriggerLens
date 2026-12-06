"""Structured Pydantic models for Phase 3.3 historical memory retrieval."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from triggerlens.schemas.analysis import ConfidenceLevel
from triggerlens.schemas.checkin import WorkloadLevel
from triggerlens.schemas.recommendations import RecommendationCategory
from triggerlens.schemas.storage import (
    DataProvenance,
    HistoryState,
    RecommendationFeedback,
    ensure_utc_datetime,
    validate_identifier,
)

SUPPORTED_HISTORY_WINDOWS = (7, 30, 90)
HistoryWindowDays = Literal[7, 30, 90]


class HistoricalDateRange(BaseModel):
    """Validated UTC retrieval window for historical check-ins."""

    model_config = ConfigDict(extra="forbid")

    window_days: HistoryWindowDays
    start: datetime
    end: datetime

    @field_validator("start", "end")
    @classmethod
    def check_utc(cls, value: datetime, info) -> datetime:
        return ensure_utc_datetime(value, info.field_name)

    @model_validator(mode="after")
    def check_bounds(self) -> "HistoricalDateRange":
        if self.end < self.start:
            raise ValueError("date_range.end must not precede date_range.start")
        return self


class HistoricalStressObservation(BaseModel):
    """Timestamped stress rating retrieved from a prior check-in."""

    model_config = ConfigDict(extra="forbid")

    checkin_id: str
    created_at: datetime
    stress_level: int = Field(ge=1, le=10)

    @field_validator("checkin_id")
    @classmethod
    def check_id(cls, value: str) -> str:
        return validate_identifier(value, "checkin_id")

    @field_validator("created_at")
    @classmethod
    def check_created_at(cls, value: datetime) -> datetime:
        return ensure_utc_datetime(value, "created_at")


class HistoricalLifestyleObservation(BaseModel):
    """Lifestyle measurements retrieved from a prior check-in."""

    model_config = ConfigDict(extra="forbid")

    checkin_id: str
    created_at: datetime
    sleep_hours: float | None = Field(default=None, ge=0, le=24)
    screen_time_hours: float | None = Field(default=None, ge=0, le=24)
    screen_usage_timing: str | None = None
    workload: WorkloadLevel | None = None
    indicators: list[str] = Field(default_factory=list)

    @field_validator("checkin_id")
    @classmethod
    def check_id(cls, value: str) -> str:
        return validate_identifier(value, "checkin_id")

    @field_validator("created_at")
    @classmethod
    def check_created_at(cls, value: datetime) -> datetime:
        return ensure_utc_datetime(value, "created_at")


class HistoricalCheckInSummary(BaseModel):
    """Compact summary of a prior check-in without duplicating raw reflection blobs."""

    model_config = ConfigDict(extra="forbid")

    checkin_id: str
    created_at: datetime
    stress_level: int | None = Field(default=None, ge=1, le=10)
    sleep_hours: float | None = Field(default=None, ge=0, le=24)
    screen_time_hours: float | None = Field(default=None, ge=0, le=24)
    screen_usage_timing: str | None = None
    workload: WorkloadLevel | None = None
    reported_stress_indicators: list[str] = Field(default_factory=list)
    possible_stress_factors: list[str] = Field(default_factory=list)
    confidence: ConfidenceLevel | None = None
    provenance: DataProvenance

    @field_validator("checkin_id")
    @classmethod
    def check_id(cls, value: str) -> str:
        return validate_identifier(value, "checkin_id")

    @field_validator("created_at")
    @classmethod
    def check_created_at(cls, value: datetime) -> datetime:
        return ensure_utc_datetime(value, "created_at")


class HistoricalRecommendationSummary(BaseModel):
    """Compact summary of recommendations issued for a prior check-in."""

    model_config = ConfigDict(extra="forbid")

    record_id: str
    checkin_id: str
    created_at: datetime
    categories: list[RecommendationCategory] = Field(default_factory=list)
    titles: list[str] = Field(default_factory=list)
    recommendation_ids: list[str] = Field(default_factory=list)
    provenance: DataProvenance

    @field_validator("record_id", "checkin_id")
    @classmethod
    def check_ids(cls, value: str, info) -> str:
        return validate_identifier(value, info.field_name)

    @field_validator("created_at")
    @classmethod
    def check_created_at(cls, value: datetime) -> datetime:
        return ensure_utc_datetime(value, "created_at")


class HistoricalContextAvailability(BaseModel):
    """Availability and boundary metadata for retrieved historical context."""

    model_config = ConfigDict(extra="forbid")

    implemented: bool = True
    context_available: bool
    retrieval_backend: str | None = None
    retrieval_limit: int = Field(ge=1)
    truncated: bool = False
    historical_pattern_analysis_implemented: Literal[False] = False
    note: str = Field(min_length=1)


class HistoricalContext(BaseModel):
    """Validated user-scoped historical context retrieved for a check-in."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    history_status: HistoryState
    total_checkins: int = Field(ge=0)
    date_range: HistoricalDateRange
    previous_checkins: list[HistoricalCheckInSummary] = Field(default_factory=list)
    previous_stress_levels: list[HistoricalStressObservation] = Field(default_factory=list)
    lifestyle_observations: list[HistoricalLifestyleObservation] = Field(default_factory=list)
    previous_recommendations: list[HistoricalRecommendationSummary] = Field(default_factory=list)
    recommendation_feedback: list[RecommendationFeedback] = Field(default_factory=list)
    availability: HistoricalContextAvailability

    @field_validator("user_id")
    @classmethod
    def check_user_id(cls, value: str) -> str:
        return validate_identifier(value, "user_id")

    @model_validator(mode="after")
    def check_user_scoping(self) -> "HistoricalContext":
        for item in self.recommendation_feedback:
            if item.user_id != self.user_id:
                raise ValueError("recommendation_feedback user_id must match HistoricalContext")
        return self
