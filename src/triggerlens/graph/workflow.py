"""Compile the TriggerLens check-in workflow."""

from collections.abc import Callable

from langgraph.graph import END, START, StateGraph

from triggerlens.config.settings import Settings, get_settings
from triggerlens.graph.nodes import (
    final_safety_validation,
    input_validation,
    make_recommendation_node,
    make_reflection_analysis_node,
    output_validation,
)
from triggerlens.graph.state import TriggerLensState
from triggerlens.services.gemini_client import GeminiClient


def route_after_input(state: TriggerLensState) -> str:
    """Continue only when input validation produced a check-in."""
    if state.get("status") == "validated":
        return "reflection_analysis"
    return "end"


def route_after_analysis(state: TriggerLensState) -> str:
    """Continue to output validation only when analysis succeeded."""
    if state.get("status") == "analyzed":
        return "output_validation"
    return "end"


def make_output_router(*, enable_recommendations: bool) -> Callable[[TriggerLensState], str]:
    """Route after evidence/trigger validation based on validity and evidence."""

    def _route_after_output(state: TriggerLensState) -> str:
        if not state.get("output_valid"):
            return "unsafe_or_invalid"
        if not enable_recommendations:
            return "recommendations_disabled"
        analysis = state.get("analysis") or {}
        if analysis.get("insufficient_evidence"):
            return "insufficient_evidence"
        return "sufficient_evidence"

    return _route_after_output


def route_after_recommendation(state: TriggerLensState) -> str:
    """Continue to final safety validation only when recommendations were generated."""
    if (
        state.get("status") == "recommendations_generated"
        and state.get("recommendation_plan") is not None
    ):
        return "final_safety_validation"
    return "end"


def build_checkin_graph(
    *,
    settings: Settings | None = None,
    gemini_client: GeminiClient | None = None,
    enable_recommendations: bool | None = None,
    recommendation_client: GeminiClient | None = None,
):
    """Compile the TriggerLens check-in workflow."""
    resolved_settings = settings if settings is not None else get_settings()
    recommendations_enabled = (
        enable_recommendations
        if enable_recommendations is not None
        else (recommendation_client is not None or resolved_settings.enable_recommendations)
    )
    rec_client = recommendation_client if recommendation_client is not None else gemini_client

    builder = StateGraph(TriggerLensState)
    builder.add_node("input_validation", input_validation)
    builder.add_node(
        "reflection_analysis",
        make_reflection_analysis_node(settings=resolved_settings, gemini_client=gemini_client),
    )
    builder.add_node("output_validation", output_validation)
    builder.add_node(
        "recommendation_generation",
        make_recommendation_node(settings=resolved_settings, gemini_client=rec_client),
    )
    builder.add_node("final_safety_validation", final_safety_validation)
    builder.add_edge(START, "input_validation")
    builder.add_conditional_edges(
        "input_validation",
        route_after_input,
        {
            "reflection_analysis": "reflection_analysis",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "reflection_analysis",
        route_after_analysis,
        {
            "output_validation": "output_validation",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "output_validation",
        make_output_router(enable_recommendations=recommendations_enabled),
        {
            "sufficient_evidence": "recommendation_generation",
            "insufficient_evidence": "recommendation_generation",
            "recommendations_disabled": END,
            "unsafe_or_invalid": END,
        },
    )
    builder.add_conditional_edges(
        "recommendation_generation",
        route_after_recommendation,
        {
            "final_safety_validation": "final_safety_validation",
            "end": END,
        },
    )
    builder.add_edge("final_safety_validation", END)
    return builder.compile()
