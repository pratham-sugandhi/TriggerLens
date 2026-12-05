"""Run records for the TriggerLens workflow."""

from triggerlens.graph.state import TriggerLensState
from triggerlens.schemas.results import CheckInStatus, RunRecord


def build_run_record(state: TriggerLensState) -> RunRecord:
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
    return RunRecord(
        status=status,
        output_valid=bool(state.get("output_valid")),
        node_trace=list(state.get("trace") or []),
        used_mock_analysis=bool(analysis.get("is_mock")),
        analysis_source=analysis_source,
        fallback_used=bool(state.get("fallback_used")),
        analysis_error=analysis_error,
        recommendation_valid=state.get("recommendation_valid"),
        recommendation_error=recommendation_error,
        recommendation_count=len(recommendations),
        error_count=(
            len(validation_errors)
            + len(output_errors)
            + len(recommendation_errors)
            + (1 if analysis_error else 0)
            + (1 if recommendation_error else 0)
        ),
    )
