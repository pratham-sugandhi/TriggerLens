"""Run records for the TriggerLens workflow."""

from triggerlens.graph.state import TriggerLensState
from triggerlens.schemas.memory import HistoricalContext
from triggerlens.schemas.patterns import PatternAnalysisResult
from triggerlens.schemas.results import (
    CheckInStatus,
    NodeTraceEntry,
    RunRecord,
    WorkflowErrorMetadata,
)
from triggerlens.schemas.storage import HistoricalMemoryMetadata


def build_run_record(
    state: TriggerLensState,
    *,
    total_execution_ms: float | None = None,
    history_metadata: HistoricalMemoryMetadata | None = None,
    storage_backend: str | None = None,
    storage_error: str | None = None,
    error_metadata_override: WorkflowErrorMetadata | None = None,
    status_override: CheckInStatus | None = None,
) -> RunRecord:
    """Summarize one finished graph state for local inspection."""
    analysis = state.get("analysis") or {}
    status: CheckInStatus = status_override or state.get("status", "received")
    validation_errors = state.get("validation_errors") or []
    output_errors = state.get("output_errors") or []
    recommendation_errors = state.get("recommendation_errors") or []
    analysis_error = state.get("analysis_error")
    recommendation_error = state.get("recommendation_error")
    analysis_source = state.get("analysis_source") or analysis.get("source")
    recommendation_plan = state.get("recommendation_plan") or {}
    recommendations = recommendation_plan.get("recommendations") or []
    execution_trace = [
        NodeTraceEntry.model_validate(entry)
        for entry in (state.get("execution_trace") or [])
    ]
    raw_historical_context = state.get("historical_context")
    historical_context = (
        HistoricalContext.model_validate(raw_historical_context)
        if raw_historical_context is not None
        else None
    )
    historical_context_used = bool(
        historical_context is not None and historical_context.availability.context_available
    )
    raw_pattern_analysis = state.get("pattern_analysis")
    pattern_analysis = (
        PatternAnalysisResult.model_validate(raw_pattern_analysis)
        if raw_pattern_analysis is not None
        else None
    )
    resolved_storage_error = (
        storage_error if storage_error is not None else state.get("memory_error")
    )
    raw_error_metadata = state.get("error_metadata")
    error_metadata = (
        error_metadata_override
        if error_metadata_override is not None
        else (
            WorkflowErrorMetadata.model_validate(raw_error_metadata)
            if raw_error_metadata is not None
            else None
        )
    )
    return RunRecord(
        run_id=state.get("run_id"),
        user_id=state.get("user_id"),
        checkin_id=state.get("checkin_id"),
        status=status,
        output_valid=bool(state.get("output_valid")),
        node_trace=list(state.get("trace") or []),
        execution_trace=execution_trace,
        used_mock_analysis=bool(analysis.get("is_mock")),
        analysis_source=analysis_source,
        fallback_used=bool(state.get("fallback_used")),
        analysis_error=analysis_error,
        recommendation_valid=state.get("recommendation_valid"),
        recommendation_error=recommendation_error,
        recommendation_count=len(recommendations),
        error_metadata=error_metadata,
        total_execution_ms=total_execution_ms,
        history_metadata=history_metadata,
        historical_context=historical_context,
        historical_context_used=historical_context_used,
        pattern_analysis=pattern_analysis,
        storage_backend=storage_backend,
        storage_error=resolved_storage_error,
        error_count=(
            len(validation_errors)
            + len(output_errors)
            + len(recommendation_errors)
            + (1 if analysis_error else 0)
            + (1 if recommendation_error else 0)
            + (1 if resolved_storage_error else 0)
        ),
    )
