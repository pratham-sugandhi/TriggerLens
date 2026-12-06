"""Public result types for a TriggerLens check-in run."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from triggerlens.schemas.analysis import AnalysisSource, ReflectionAnalysis
from triggerlens.schemas.memory import HistoricalContext
from triggerlens.schemas.patterns import PatternAnalysisResult
from triggerlens.schemas.recommendations import RecommendationPlan
from triggerlens.schemas.storage import HistoricalMemoryMetadata

CheckInStatus = Literal[
    "received",
    "invalid_input",
    "validated",
    "memory_retrieved",
    "analyzed",
    "invalid_output",
    "patterns_analyzed",
    "analysis_failed",
    "recommendations_generated",
    "recommendation_failed",
    "invalid_recommendations",
    "storage_failed",
    "complete",
]


class NodeTraceEntry(BaseModel):
    """Structured execution record for one LangGraph node invocation."""

    model_config = ConfigDict(extra="forbid")

    node: str = Field(min_length=1)
    status: CheckInStatus
    outcome: Literal["succeeded", "failed", "skipped"] = "succeeded"
    source: AnalysisSource | None = None
    error_type: str | None = None
    error: str | None = None
    retried: bool = False


class WorkflowErrorMetadata(BaseModel):
    """Structured metadata describing a failed workflow step."""

    model_config = ConfigDict(extra="forbid")

    failed_node: str = Field(min_length=1)
    error_type: str = Field(min_length=1)
    message: str = Field(min_length=1)


class RunRecord(BaseModel):
    """Observability record for one graph run.

    This records what the workflow did. It is not a quality score and it does
    not claim that any model is accurate.
    """

    model_config = ConfigDict(extra="forbid")

    run_id: str | None = None
    user_id: str | None = None
    checkin_id: str | None = None
    status: CheckInStatus
    output_valid: bool
    node_trace: list[str] = Field(default_factory=list)
    execution_trace: list[NodeTraceEntry] = Field(default_factory=list)
    used_mock_analysis: bool
    analysis_source: AnalysisSource | None = None
    fallback_used: bool = False
    analysis_error: str | None = None
    recommendation_valid: bool | None = None
    recommendation_error: str | None = None
    recommendation_count: int = Field(default=0, ge=0)
    error_metadata: WorkflowErrorMetadata | None = None
    total_execution_ms: float | None = Field(default=None, ge=0)
    history_metadata: HistoricalMemoryMetadata | None = None
    historical_context: HistoricalContext | None = None
    historical_context_used: bool = False
    pattern_analysis: PatternAnalysisResult | None = None
    storage_backend: str | None = None
    storage_error: str | None = None
    error_count: int = Field(ge=0)


class OrchestratorResult(BaseModel):
    """Result returned by the TriggerLens orchestrator."""

    model_config = ConfigDict(extra="forbid")

    run_id: str | None = None
    user_id: str | None = None
    checkin_id: str | None = None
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
    execution_trace: list[NodeTraceEntry] = Field(default_factory=list)
    error_metadata: WorkflowErrorMetadata | None = None
    total_execution_ms: float | None = Field(default=None, ge=0)
    history_metadata: HistoricalMemoryMetadata | None = None
    historical_context: HistoricalContext | None = None
    historical_context_used: bool = False
    pattern_analysis: PatternAnalysisResult | None = None
    storage_backend: str | None = None
    storage_error: str | None = None
    stored: bool
    run_record: RunRecord
