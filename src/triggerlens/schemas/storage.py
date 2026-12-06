"""User-scoped storage, history, feedback, and provenance schemas for Phase 3.1."""

import re
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from triggerlens.schemas.analysis import AnalysisSource, ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput, UserPreferences
from triggerlens.schemas.recommendations import RecommendationPlan, UserActionStatus

DEFAULT_USER_ID = "local-user"
HistoryState = Literal["NEW_USER", "BUILDING_HISTORY", "ESTABLISHED_HISTORY"]

_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def validate_identifier(value: str, field_name: str = "id") -> str:
    """Validate that an identifier is safe, non-blank, and free of path/key characters."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    cleaned = value.strip()
    if not _IDENTIFIER_PATTERN.match(cleaned):
        raise ValueError(
            f"{field_name} must be 1-128 chars matching [A-Za-z0-9_-] "
            "and start with an alphanumeric character"
        )
    return cleaned


def ensure_utc_datetime(value: datetime | None, field_name: str = "timestamp") -> datetime:
    """Validate a timezone-aware datetime and normalize it to UTC."""
    if value is None:
        return datetime.now(UTC)
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value.astimezone(UTC)


class DataProvenance(BaseModel):
    """Provenance metadata describing how a stored analysis/plan was produced."""

    model_config = ConfigDict(extra="forbid")

    source: AnalysisSource
    is_mock: bool
    model_name: str | None = Field(default=None, max_length=128)
    fallback_used: bool = False
    run_id: str | None = None
    total_execution_ms: float | None = Field(default=None, ge=0)
    schema_version: str = "3.1"

    @field_validator("run_id")
    @classmethod
    def validate_run_id(cls, value: str | None) -> str | None:
        return validate_identifier(value, "run_id") if value is not None else None

    @model_validator(mode="after")
    def validate_source_consistency(self) -> "DataProvenance":
        if self.source == "deterministic_mock" and not self.is_mock:
            raise ValueError("deterministic_mock provenance must set is_mock=True")
        if self.source == "gemini" and self.is_mock:
            raise ValueError("gemini provenance must set is_mock=False")
        return self


class UserProfile(BaseModel):
    """User-scoped profile storing preferences and history-count state."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    preferences: UserPreferences = Field(default_factory=UserPreferences)
    history_state: HistoryState = "NEW_USER"
    checkin_count: int = Field(default=0, ge=0)
    last_checkin_at: datetime | None = None

    @field_validator("user_id")
    @classmethod
    def check_user_id(cls, value: str) -> str:
        return validate_identifier(value, "user_id")

    @field_validator("created_at", "updated_at")
    @classmethod
    def check_required_timestamps(cls, value: datetime, info) -> datetime:
        return ensure_utc_datetime(value, info.field_name)

    @field_validator("last_checkin_at")
    @classmethod
    def check_last_checkin_at(cls, value: datetime | None) -> datetime | None:
        return ensure_utc_datetime(value, "last_checkin_at") if value is not None else None

    @model_validator(mode="after")
    def check_time_order(self) -> "UserProfile":
        if self.updated_at < self.created_at:
            raise ValueError("updated_at must not precede created_at")
        return self


class ReflectionAnalysisRecord(BaseModel):
    """Persisted reflection analysis linked to one user and check-in."""

    model_config = ConfigDict(extra="forbid")

    analysis_id: str = Field(default_factory=lambda: str(uuid4()))
    checkin_id: str
    user_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    analysis: ReflectionAnalysis
    provenance: DataProvenance

    @field_validator("analysis_id", "checkin_id", "user_id")
    @classmethod
    def check_identifiers(cls, value: str, info) -> str:
        return validate_identifier(value, info.field_name)

    @field_validator("created_at")
    @classmethod
    def check_created_at(cls, value: datetime) -> datetime:
        return ensure_utc_datetime(value, "created_at")


class RecommendationRecord(BaseModel):
    """Persisted recommendation plan linked to one user and check-in."""

    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(default_factory=lambda: str(uuid4()))
    checkin_id: str
    user_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    plan: RecommendationPlan
    provenance: DataProvenance

    @field_validator("record_id", "checkin_id", "user_id")
    @classmethod
    def check_identifiers(cls, value: str, info) -> str:
        return validate_identifier(value, info.field_name)

    @field_validator("created_at")
    @classmethod
    def check_created_at(cls, value: datetime) -> datetime:
        return ensure_utc_datetime(value, "created_at")


class RecommendationFeedback(BaseModel):
    """User action and post-activity stress observation for a single recommendation."""

    model_config = ConfigDict(extra="forbid")

    feedback_id: str = Field(default_factory=lambda: str(uuid4()))
    recommendation_id: str
    checkin_id: str
    user_id: str
    user_action_status: UserActionStatus
    helpful: bool | None = None
    feedback: str | None = Field(default=None, max_length=1000)
    observed_stress_after_activity: int | None = Field(default=None, ge=1, le=10)
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("feedback_id", "recommendation_id", "checkin_id", "user_id")
    @classmethod
    def check_identifiers(cls, value: str, info) -> str:
        return validate_identifier(value, info.field_name)

    @field_validator("feedback")
    @classmethod
    def normalize_feedback(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("recorded_at")
    @classmethod
    def check_recorded_at(cls, value: datetime) -> datetime:
        return ensure_utc_datetime(value, "recorded_at")


class HistoricalMemoryMetadata(BaseModel):
    """Deterministic history volume classification for one user."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    history_state: HistoryState
    total_checkins: int = Field(ge=0)
    building_threshold: int = Field(default=1, ge=1)
    established_threshold: int = Field(default=7, ge=2)
    earliest_checkin_at: datetime | None = None
    latest_checkin_at: datetime | None = None
    historical_analysis_implemented: Literal[False] = False
    note: str = Field(min_length=1)

    @field_validator("user_id")
    @classmethod
    def check_user_id(cls, value: str) -> str:
        return validate_identifier(value, "user_id")

    @field_validator("earliest_checkin_at", "latest_checkin_at")
    @classmethod
    def check_optional_timestamps(cls, value: datetime | None, info) -> datetime | None:
        return ensure_utc_datetime(value, info.field_name) if value is not None else None

    @model_validator(mode="after")
    def check_thresholds_and_bounds(self) -> "HistoricalMemoryMetadata":
        if self.established_threshold <= self.building_threshold:
            raise ValueError("established_threshold must exceed building_threshold")
        if (
            self.earliest_checkin_at is not None
            and self.latest_checkin_at is not None
            and self.latest_checkin_at < self.earliest_checkin_at
        ):
            raise ValueError("latest_checkin_at must not precede earliest_checkin_at")
        return self


class CheckInRecord(BaseModel):
    """Complete user-scoped record for one validated check-in run."""

    model_config = ConfigDict(extra="forbid")

    checkin_id: str = Field(default_factory=lambda: str(uuid4()))
    user_id: str
    run_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    checkin: CheckInInput
    stress_level: int | None = Field(default=None, ge=1, le=10)
    analysis_record: ReflectionAnalysisRecord
    recommendation_record: RecommendationRecord | None = None
    feedback: list[RecommendationFeedback] = Field(default_factory=list)
    provenance: DataProvenance

    @field_validator("checkin_id", "user_id")
    @classmethod
    def check_required_ids(cls, value: str, info) -> str:
        return validate_identifier(value, info.field_name)

    @field_validator("run_id")
    @classmethod
    def check_run_id(cls, value: str | None) -> str | None:
        return validate_identifier(value, "run_id") if value is not None else None

    @field_validator("created_at")
    @classmethod
    def check_created_at(cls, value: datetime) -> datetime:
        return ensure_utc_datetime(value, "created_at")

    @model_validator(mode="after")
    def check_cross_record_consistency(self) -> "CheckInRecord":
        if self.stress_level is None and self.checkin.stress_level is not None:
            self.stress_level = self.checkin.stress_level
        elif (
            self.stress_level is not None
            and self.checkin.stress_level is not None
            and self.stress_level != self.checkin.stress_level
        ):
            raise ValueError("stress_level must match checkin.stress_level")

        if self.analysis_record.user_id != self.user_id:
            raise ValueError("analysis_record.user_id must match CheckInRecord.user_id")
        if self.analysis_record.checkin_id != self.checkin_id:
            raise ValueError("analysis_record.checkin_id must match CheckInRecord.checkin_id")

        if self.recommendation_record is not None:
            if self.recommendation_record.user_id != self.user_id:
                raise ValueError(
                    "recommendation_record.user_id must match CheckInRecord.user_id"
                )
            if self.recommendation_record.checkin_id != self.checkin_id:
                raise ValueError(
                    "recommendation_record.checkin_id must match CheckInRecord.checkin_id"
                )

        for item in self.feedback:
            if item.user_id != self.user_id or item.checkin_id != self.checkin_id:
                raise ValueError(
                    "RecommendationFeedback user_id and checkin_id must match CheckInRecord"
                )
        return self

    @property
    def analysis(self) -> ReflectionAnalysis:
        """Return the underlying `ReflectionAnalysis`."""
        return self.analysis_record.analysis

    @property
    def recommendation_plan(self) -> RecommendationPlan | None:
        """Return the underlying `RecommendationPlan`, if present."""
        return self.recommendation_record.plan if self.recommendation_record is not None else None


class StoredCheckIn(BaseModel):
    """Backward-compatible check-in view returned by `InMemoryCheckInStore.list_all()`."""

    model_config = ConfigDict(extra="forbid")

    checkin_id: str | None = None
    user_id: str = DEFAULT_USER_ID
    run_id: str | None = None
    created_at: datetime | None = None
    checkin: CheckInInput
    analysis: ReflectionAnalysis
    recommendation_plan: RecommendationPlan | None = None
    provenance: DataProvenance | None = None
