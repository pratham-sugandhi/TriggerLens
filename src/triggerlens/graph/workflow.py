"""Compile the TriggerLens check-in workflow."""

from collections.abc import Callable

from langgraph.graph import END, START, StateGraph

from triggerlens.config.settings import Settings, get_settings
from triggerlens.graph.nodes import (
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
    """Route to recommendation generation when output is valid and enabled."""

    def _route_after_output(state: TriggerLensState) -> str:
        if state.get("output_valid") and enable_recommendations:
            return "recommendation_generation"
        return "end"

    return _route_after_output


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
            "recommendation_generation": "recommendation_generation",
            "end": END,
        },
    )
    builder.add_edge("recommendation_generation", END)
    return builder.compile()
