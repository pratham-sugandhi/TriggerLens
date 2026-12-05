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
    workload: WorkloadLevel | None = None


class CheckInInput(BaseModel):
    """A single user check-in accepted by the TriggerLens graph."""

    model_config = ConfigDict(extra="forbid")

    reflection: str = Field(min_length=1, max_length=REFLECTION_MAX_LENGTH)
    stress_level: int | None = Field(default=None, ge=1, le=10)
    lifestyle: LifestyleContext = Field(default_factory=LifestyleContext)

    @field_validator("reflection")
    @classmethod
    def reflection_must_contain_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("reflection is required")
        return cleaned
