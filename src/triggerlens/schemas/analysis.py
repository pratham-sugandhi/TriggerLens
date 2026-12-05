"""Structured reflection analysis produced by the Phase 1 graph."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DISCLAIMER = "This is a stress-awareness reflection, not a medical diagnosis or treatment."


class ReflectionAnalysis(BaseModel):
    """Explainable check-in notes.

    `is_mock` and `source` are fixed in Phase 1 so a result cannot be presented
    as the output of a language model.
    """

    model_config = ConfigDict(extra="forbid")

    stress_signals: list[str] = Field(min_length=1)
    themes: list[str] = Field(min_length=1)
    explanation: str = Field(min_length=1)
    suggestions: list[str] = Field(min_length=1)
    safety_notes: list[str] = Field(min_length=1)
    disclaimer: str = Field(min_length=1)
    is_mock: Literal[True]
    source: Literal["deterministic_mock"]
