"""Run records for the TriggerLens workflow."""

from triggerlens.graph.state import TriggerLensState
from triggerlens.schemas.results import (
    CheckInStatus,
    NodeTraceEntry,
    RunRecord,
    WorkflowErrorMetadata,
)


def build_run_record(
    state: TriggerLensState,
    *,
    total_execution_ms: float | None = None,
) -> RunRecord:
    """Summarize one finished graph state for local inspection."""
    analysis = state.get("analysis") or {}
    status: CheckInStatus = state.get("status", "received")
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
    raw_error_metadata = state.get("error_metadata")
    error_metadata = (
        WorkflowErrorMetadata.model_validate(raw_error_metadata)
        if raw_error_metadata is not None
        else None
    )
    return RunRecord(
        run_id=state.get("run_id"),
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
        error_count=(
            len(validation_errors)
            + len(output_errors)
            + len(recommendation_errors)
            + (1 if analysis_error else 0)
            + (1 if recommendation_error else 0)
        ),
    )
