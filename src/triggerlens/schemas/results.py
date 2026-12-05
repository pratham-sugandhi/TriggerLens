"""Public result types for a TriggerLens check-in run."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from triggerlens.schemas.analysis import AnalysisSource, ReflectionAnalysis
from triggerlens.schemas.recommendations import RecommendationPlan

CheckInStatus = Literal[
    "received",
    "invalid_input",
    "validated",
    "analyzed",
    "analysis_failed",
    "invalid_output",
    "recommendation_failed",
    "invalid_recommendations",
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
    recommendation_valid: bool | None = None
    recommendation_error: str | None = None
    recommendation_count: int = Field(default=0, ge=0)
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
    recommendation_valid: bool | None = None
    recommendation_error: str | None = None
    recommendation_errors: list[str] = Field(default_factory=list)
    recommendation_plan: RecommendationPlan | None = None
    trace: list[str] = Field(default_factory=list)
    stored: bool
    run_record: RunRecord
