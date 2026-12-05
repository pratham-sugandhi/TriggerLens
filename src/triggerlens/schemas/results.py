"""Public result types for a TriggerLens check-in run."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from triggerlens.schemas.analysis import AnalysisSource, ReflectionAnalysis

CheckInStatus = Literal[
    "received",
    "invalid_input",
    "validated",
    "analyzed",
    "analysis_failed",
    "invalid_output",
    "complete",
]


class RunRecord(BaseModel):
    """Observability record for one graph run.

    This records what the workflow did. It is not a quality score and it does
    not claim that any model is accurate.
    """

    model_config = ConfigDict(extra="forbid")

    status: CheckInStatus
    output_valid: bool
    node_trace: list[str] = Field(default_factory=list)
    used_mock_analysis: bool
    analysis_source: AnalysisSource | None = None
    fallback_used: bool = False
    analysis_error: str | None = None
    error_count: int = Field(ge=0)


class OrchestratorResult(BaseModel):
    """Result returned by the TriggerLens orchestrator."""

    model_config = ConfigDict(extra="forbid")

    status: CheckInStatus
    output_valid: bool
    validation_errors: list[str] = Field(default_factory=list)
    output_errors: list[str] = Field(default_factory=list)
    analysis_error: str | None = None
    analysis_source: AnalysisSource | None = None
    fallback_used: bool = False
    analysis: ReflectionAnalysis | None = None
    trace: list[str] = Field(default_factory=list)
    stored: bool
    run_record: RunRecord
