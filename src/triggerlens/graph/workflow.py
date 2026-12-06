"""Compile the TriggerLens check-in workflow."""

from collections.abc import Callable

from langgraph.graph import END, START, StateGraph

from triggerlens.config.settings import Settings, get_settings
from triggerlens.graph.nodes import (
    final_safety_validation,
    input_validation,
    make_historical_memory_node,
    make_pattern_analysis_node,
    make_recommendation_node,
    make_reflection_analysis_node,
    output_validation,
)
from triggerlens.graph.state import TriggerLensState
from triggerlens.memory.retrieval import HistoricalMemoryRetriever
from triggerlens.services.gemini_client import GeminiClient
from triggerlens.tools.pattern_analysis import PatternAnalysisTool


def route_after_input(state: TriggerLensState) -> str:
    """Continue only when input validation produced a check-in."""
    if state.get("status") == "validated":
        return "reflection_analysis"
    return "end"


def make_input_router(*, enable_historical_memory: bool) -> Callable[[TriggerLensState], str]:
    """Route after input validation to memory retrieval (if enabled) or analysis."""

    def _route_after_input(state: TriggerLensState) -> str:
        if state.get("status") != "validated":
            return "end"
        if enable_historical_memory:
            return "historical_memory_retrieval"
        return "reflection_analysis"

    return _route_after_input


def route_after_memory(state: TriggerLensState) -> str:
    """Continue to reflection analysis only when memory retrieval succeeded."""
    if state.get("status") == "memory_retrieved":
        return "reflection_analysis"
    return "end"


def route_after_analysis(state: TriggerLensState) -> str:
    """Continue to output validation only when analysis succeeded."""
    if state.get("status") == "analyzed":
        return "output_validation"
    return "end"


def make_output_router(
    *,
    enable_recommendations: bool,
    enable_pattern_analysis: bool = False,
) -> Callable[[TriggerLensState], str]:
    """Route after evidence/trigger validation based on validity, patterns, and evidence."""

    def _route_after_output(state: TriggerLensState) -> str:
        if not state.get("output_valid"):
            return "unsafe_or_invalid"
        if enable_pattern_analysis:
            return "pattern_analysis"
        if not enable_recommendations:
            return "recommendations_disabled"
        analysis = state.get("analysis") or {}
        if analysis.get("insufficient_evidence"):
            return "insufficient_evidence"
        return "sufficient_evidence"

    return _route_after_output


def make_pattern_router(*, enable_recommendations: bool) -> Callable[[TriggerLensState], str]:
    """Route after deterministic pattern analysis to recommendations or completion."""

    def _route_after_pattern(state: TriggerLensState) -> str:
        if state.get("pattern_analysis") is None or not state.get("output_valid"):
            return "end"
        if not enable_recommendations:
            return "recommendations_disabled"
        return "recommendation_generation"

    return _route_after_pattern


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
    enable_historical_memory: bool | None = None,
    memory_retriever: HistoricalMemoryRetriever | None = None,
    enable_pattern_analysis: bool | None = None,
    pattern_tool: PatternAnalysisTool | None = None,
):
    """Compile the TriggerLens check-in workflow."""
    resolved_settings = settings if settings is not None else get_settings()
    recommendations_enabled = (
        enable_recommendations
        if enable_recommendations is not None
        else (recommendation_client is not None or resolved_settings.enable_recommendations)
    )
    memory_enabled = (
        enable_historical_memory
        if enable_historical_memory is not None
        else (memory_retriever is not None or resolved_settings.enable_historical_memory)
    )
    patterns_enabled = (
        enable_pattern_analysis
        if enable_pattern_analysis is not None
        else (pattern_tool is not None or resolved_settings.enable_pattern_analysis)
    )
    rec_client = recommendation_client if recommendation_client is not None else gemini_client

    builder = StateGraph(TriggerLensState)
    builder.add_node("input_validation", input_validation)
    builder.add_node(
        "historical_memory_retrieval",
        make_historical_memory_node(
            settings=resolved_settings,
            memory_retriever=memory_retriever,
        ),
    )
    builder.add_node(
        "reflection_analysis",
        make_reflection_analysis_node(settings=resolved_settings, gemini_client=gemini_client),
    )
    builder.add_node("output_validation", output_validation)
    builder.add_node(
        "pattern_analysis",
        make_pattern_analysis_node(
            pattern_tool=pattern_tool,
            final_step=not recommendations_enabled,
        ),
    )
    builder.add_node(
        "recommendation_generation",
        make_recommendation_node(settings=resolved_settings, gemini_client=rec_client),
    )
    builder.add_node("final_safety_validation", final_safety_validation)
    builder.add_edge(START, "input_validation")
    builder.add_conditional_edges(
        "input_validation",
        make_input_router(enable_historical_memory=memory_enabled),
        {
            "historical_memory_retrieval": "historical_memory_retrieval",
            "reflection_analysis": "reflection_analysis",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "historical_memory_retrieval",
        route_after_memory,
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
        make_output_router(
            enable_recommendations=recommendations_enabled,
            enable_pattern_analysis=patterns_enabled,
        ),
        {
            "pattern_analysis": "pattern_analysis",
            "sufficient_evidence": "recommendation_generation",
            "insufficient_evidence": "recommendation_generation",
            "recommendations_disabled": END,
            "unsafe_or_invalid": END,
        },
    )
    builder.add_conditional_edges(
        "pattern_analysis",
        make_pattern_router(enable_recommendations=recommendations_enabled),
        {
            "recommendation_generation": "recommendation_generation",
            "recommendations_disabled": END,
            "end": END,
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
