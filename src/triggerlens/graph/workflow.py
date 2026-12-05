"""Compile the Phase 1 check-in workflow."""

from langgraph.graph import END, START, StateGraph

from triggerlens.graph.nodes import input_validation, output_validation, reflection_analysis
from triggerlens.graph.state import TriggerLensState


def route_after_input(state: TriggerLensState) -> str:
    """Continue only when input validation produced a check-in."""
    if state.get("status") == "validated":
        return "reflection_analysis"
    return "end"


def build_checkin_graph():
    """Compile START -> validate -> mock analysis -> validate output -> END.

    The returned graph has no checkpointer and does not call a model provider.
    """
    builder = StateGraph(TriggerLensState)
    builder.add_node("input_validation", input_validation)
    builder.add_node("reflection_analysis", reflection_analysis)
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
    builder.add_edge("reflection_analysis", "output_validation")
    builder.add_edge("output_validation", END)
    return builder.compile()
