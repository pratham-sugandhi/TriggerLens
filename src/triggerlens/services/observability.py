"""Run records for the TriggerLens workflow."""

from triggerlens.graph.state import TriggerLensState
from triggerlens.schemas.results import CheckInStatus, RunRecord


def build_run_record(state: TriggerLensState) -> RunRecord:
    """Summarize one finished graph state for local inspection."""
    analysis = state.get("analysis") or {}
    status: CheckInStatus = state.get("status", "received")
    validation_errors = state.get("validation_errors") or []
    output_errors = state.get("output_errors") or []
    analysis_error = state.get("analysis_error")
    analysis_source = state.get("analysis_source") or analysis.get("source")
    return RunRecord(
        status=status,
        output_valid=bool(state.get("output_valid")),
        node_trace=list(state.get("trace") or []),
        used_mock_analysis=bool(analysis.get("is_mock")),
        analysis_source=analysis_source,
        fallback_used=bool(state.get("fallback_used")),
        analysis_error=analysis_error,
        error_count=len(validation_errors) + len(output_errors) + (1 if analysis_error else 0),
    )
