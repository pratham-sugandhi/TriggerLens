"""Typed state carried through the TriggerLens LangGraph workflow."""

from typing import Any, TypedDict

from triggerlens.schemas.analysis import AnalysisSource
from triggerlens.schemas.results import CheckInStatus


class TriggerLensState(TypedDict, total=False):
    """Partial state shared by every node.

    Domain objects stay in Pydantic models. The graph stores their
    `model_dump()` dictionaries so a later checkpointer can persist JSON
    without a custom serializer.
    """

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
    status: CheckInStatus
    trace: list[str]


def initial_state(raw_input: dict[str, Any]) -> TriggerLensState:
    """Build the state passed to the compiled graph."""
    return TriggerLensState(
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
        status="received",
        trace=[],
    )


def append_trace(state: TriggerLensState, node_name: str) -> list[str]:
    """Return a new trace with `node_name` added."""
    trace = list(state.get("trace") or [])
    trace.append(node_name)
    return trace
