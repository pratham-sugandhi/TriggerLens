"""Run records for the Phase 1 workflow."""

from triggerlens.graph.state import TriggerLensState
from triggerlens.schemas.results import CheckInStatus, RunRecord


def build_run_record(state: TriggerLensState) -> RunRecord:
    """Summarize one finished graph state for local inspection."""
    analysis = state.get("analysis") or {}
    status: CheckInStatus = state.get("status", "received")
    validation_errors = state.get("validation_errors") or []
    output_errors = state.get("output_errors") or []
    return RunRecord(
        status=status,
        output_valid=bool(state.get("output_valid")),
        node_trace=list(state.get("trace") or []),
        used_mock_analysis=bool(analysis.get("is_mock")),
        error_count=len(validation_errors) + len(output_errors),
    )
