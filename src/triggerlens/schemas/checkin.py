"""Input contracts for a daily stress-awareness check-in."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

WorkloadLevel = Literal["low", "moderate", "high"]
REFLECTION_MAX_LENGTH = 5000


class LifestyleContext(BaseModel):
    """Optional lifestyle context supplied with a reflection.

    Values outside the documented ranges are rejected. This is self-reported
    context for awareness, not a clinical measurement.
    """

    model_config = ConfigDict(extra="forbid")

    sleep_hours: float | None = Field(default=None, ge=0, le=24)
    screen_time_hours: float | None = Field(default=None, ge=0, le=24)
    screen_usage_timing: str | None = Field(default=None, max_length=200)
    workload: WorkloadLevel | None = None

    @field_validator("screen_usage_timing")
    @classmethod
    def normalize_screen_usage_timing(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class UserPreferences(BaseModel):
    """Optional user preferences used to tailor activity recommendations."""

    model_config = ConfigDict(extra="forbid")

    preferred_categories: list[str] = Field(default_factory=list)
    excluded_categories: list[str] = Field(default_factory=list)
    available_minutes: int | None = Field(default=None, ge=1, le=240)
    notes: str | None = Field(default=None, max_length=500)

    @field_validator("preferred_categories", "excluded_categories")
    @classmethod
    def normalize_category_lists(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in values:
            text = item.strip()
            if not text:
                raise ValueError("preference category items must not be blank")
            cleaned.append(text)
        return cleaned

    @field_validator("notes")
    @classmethod
    def normalize_notes(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class CheckInInput(BaseModel):
    """A single user check-in accepted by the TriggerLens graph."""

    model_config = ConfigDict(extra="forbid")

    reflection: str = Field(min_length=1, max_length=REFLECTION_MAX_LENGTH)
    stress_level: int | None = Field(default=None, ge=1, le=10)
    lifestyle: LifestyleContext = Field(default_factory=LifestyleContext)
    preferences: UserPreferences = Field(default_factory=UserPreferences)

    @field_validator("reflection")
    @classmethod
    def reflection_must_contain_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("reflection is required")
        return cleaned
