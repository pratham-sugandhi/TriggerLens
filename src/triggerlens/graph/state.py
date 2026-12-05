"""Typed state carried through the TriggerLens LangGraph workflow."""

from typing import Any, Literal, TypedDict
from uuid import uuid4

from triggerlens.schemas.analysis import AnalysisSource, ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.recommendations import RecommendationPlan
from triggerlens.schemas.results import CheckInStatus, NodeTraceEntry


class TriggerLensState(TypedDict, total=False):
    """Partial state shared by every node.

    Domain objects stay validated by Pydantic models. The graph stores their
    `model_dump()` dictionaries so a later checkpointer can persist JSON
    without a custom serializer.
    """

    run_id: str
    raw_input: dict[str, Any]
    validated_input: dict[str, Any] | None
    analysis: dict[str, Any] | None
    analysis_source: AnalysisSource | None
    fallback_used: bool
    analysis_error: str | None
    validation_errors: list[str]
    output_errors: list[str]
    output_valid: bool
    recommendation_plan: dict[str, Any] | None
    recommendation_valid: bool | None
    recommendation_error: str | None
    recommendation_errors: list[str]
    error_metadata: dict[str, Any] | None
    stored: bool
    status: CheckInStatus
    trace: list[str]
    execution_trace: list[dict[str, Any]]


def initial_state(
    raw_input: dict[str, Any],
    *,
    run_id: str | None = None,
) -> TriggerLensState:
    """Build the state passed to the compiled graph."""
    return TriggerLensState(
        run_id=run_id or str(uuid4()),
        raw_input=raw_input,
        validated_input=None,
        analysis=None,
        analysis_source=None,
        fallback_used=False,
        analysis_error=None,
        validation_errors=[],
        output_errors=[],
        output_valid=False,
        recommendation_plan=None,
        recommendation_valid=None,
        recommendation_error=None,
        recommendation_errors=[],
        error_metadata=None,
        stored=False,
        status="received",
        trace=[],
        execution_trace=[],
    )


def append_trace(state: TriggerLensState, node_name: str) -> list[str]:
    """Return a new trace with `node_name` added."""
    trace = list(state.get("trace") or [])
    trace.append(node_name)
    return trace


def append_execution_trace(
    state: TriggerLensState,
    *,
    node: str,
    status: CheckInStatus,
    outcome: Literal["succeeded", "failed", "skipped"] = "succeeded",
    source: AnalysisSource | None = None,
    error_type: str | None = None,
    error: str | None = None,
    retried: bool = False,
) -> list[dict[str, Any]]:
    """Return a new structured execution trace with one `NodeTraceEntry` added."""
    entries = list(state.get("execution_trace") or [])
    entry = NodeTraceEntry(
        node=node,
        status=status,
        outcome=outcome,
        source=source,
        error_type=error_type,
        error=error,
        retried=retried,
    )
    entries.append(entry.model_dump())
    return entries


def get_validated_checkin(state: TriggerLensState) -> CheckInInput | None:
    """Parse `validated_input` into `CheckInInput` when present."""
    raw = state.get("validated_input")
    return CheckInInput.model_validate(raw) if raw is not None else None


def get_reflection_analysis(state: TriggerLensState) -> ReflectionAnalysis | None:
    """Parse `analysis` into `ReflectionAnalysis` when present."""
    raw = state.get("analysis")
    return ReflectionAnalysis.model_validate(raw) if raw is not None else None


def get_recommendation_plan(state: TriggerLensState) -> RecommendationPlan | None:
    """Parse `recommendation_plan` into `RecommendationPlan` when present."""
    raw = state.get("recommendation_plan")
    return RecommendationPlan.model_validate(raw) if raw is not None else None
