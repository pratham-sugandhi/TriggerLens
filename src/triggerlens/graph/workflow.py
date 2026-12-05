"""Compile the TriggerLens check-in workflow."""

from langgraph.graph import END, START, StateGraph

from triggerlens.config.settings import Settings
from triggerlens.graph.nodes import (
    input_validation,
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


def build_checkin_graph(
    *,
    settings: Settings | None = None,
    gemini_client: GeminiClient | None = None,
):
    """Compile START -> validate -> analysis -> validate output -> END."""
    builder = StateGraph(TriggerLensState)
    builder.add_node("input_validation", input_validation)
    builder.add_node(
        "reflection_analysis",
        make_reflection_analysis_node(settings=settings, gemini_client=gemini_client),
    )
    builder.add_node("output_validation", output_validation)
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
    builder.add_edge("output_validation", END)
    return builder.compile()
