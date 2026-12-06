"""Nodes for the TriggerLens check-in LangGraph workflow.

Pipeline:
START -> input_validation -> reflection_analysis -> output_validation
      -> recommendation_generation -> final_safety_validation -> END

Conditional edges short-circuit on invalid input, API failures, and unsafe
output. When recommendations are disabled, the graph exits after
`output_validation`.
"""

import logging
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from triggerlens.config.settings import Settings, get_settings
from triggerlens.graph.state import (
    TriggerLensState,
    append_execution_trace,
    append_trace,
    get_historical_context,
    get_pattern_analysis,
    get_recommendation_plan,
    get_reflection_analysis,
    get_validated_checkin,
)
from triggerlens.memory.retrieval import HistoricalMemoryRetriever
from triggerlens.safety.validation import (
    validate_output_safety,
    validate_recommendations_safety,
)
from triggerlens.schemas.analysis import ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.errors import format_validation_errors
from triggerlens.schemas.recommendations import RecommendationPlan
from triggerlens.schemas.results import WorkflowErrorMetadata
from triggerlens.services.gemini_client import GeminiClient, GeminiClientError
from triggerlens.services.gemini_reflection_analysis import analyze_reflection_with_gemini
from triggerlens.services.recommendation_engine import (
    generate_mock_recommendations,
    generate_recommendations,
)
from triggerlens.services.reflection_analysis import analyze_reflection
from triggerlens.storage.errors import StorageError
from triggerlens.tools.pattern_analysis import PatternAnalysisTool

logger = logging.getLogger(__name__)


def _error_metadata(failed_node: str, error_type: str, message: str) -> dict[str, Any]:
    return WorkflowErrorMetadata(
        failed_node=failed_node,
        error_type=error_type,
        message=message,
    ).model_dump()


def input_validation(state: TriggerLensState) -> dict[str, Any]:
    """Validate the raw check-in. Failures end the graph early."""
    trace = append_trace(state, "input_validation")
    try:
        checkin = CheckInInput.model_validate(state.get("raw_input") or {})
    except ValidationError as exc:
        errors = format_validation_errors(exc)
        error_text = "; ".join(errors)
        return {
            "validated_input": None,
            "validation_errors": errors,
            "status": "invalid_input",
            "error_metadata": _error_metadata("input_validation", "ValidationError", error_text),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="input_validation",
                status="invalid_input",
                outcome="failed",
                error_type="ValidationError",
                error=error_text,
            ),
        }
    return {
        "validated_input": checkin.model_dump(),
        "validation_errors": [],
        "status": "validated",
        "trace": trace,
        "execution_trace": append_execution_trace(
            state,
            node="input_validation",
            status="validated",
            outcome="succeeded",
        ),
    }


def historical_memory_retrieval(
    state: TriggerLensState,
    *,
    settings: Settings | None = None,
    memory_retriever: HistoricalMemoryRetriever | None = None,
) -> dict[str, Any]:
    """Retrieve bounded, user-scoped historical context before reflection analysis."""
    trace = append_trace(state, "historical_memory_retrieval")

    # Idempotent retry guard: reuse already retrieved historical context in state.
    if state.get("historical_context") is not None and state.get("status") in {
        "memory_retrieved",
        "analyzed",
        "recommendations_generated",
        "complete",
    }:
        existing = get_historical_context(state)
        return {
            "historical_context": (
                existing.model_dump() if existing is not None else state["historical_context"]
            ),
            "memory_error": None,
            "status": "memory_retrieved",
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="historical_memory_retrieval",
                status="memory_retrieved",
                outcome="skipped",
                retried=True,
            ),
        }

    checkin = get_validated_checkin(state)
    if checkin is None:
        err = "Validated check-in missing in workflow state."
        return {
            "historical_context": None,
            "memory_error": err,
            "status": "storage_failed",
            "error_metadata": _error_metadata(
                "historical_memory_retrieval",
                "PreconditionError",
                err,
            ),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="historical_memory_retrieval",
                status="storage_failed",
                outcome="failed",
                error_type="PreconditionError",
                error=err,
            ),
        }

    resolved_settings = settings if settings is not None else get_settings()
    retriever = (
        memory_retriever
        if memory_retriever is not None
        else HistoricalMemoryRetriever(settings=resolved_settings)
    )
    user_id = state.get("user_id") or ""
    if not user_id:
        err = "user_id is required for historical memory retrieval."
        return {
            "historical_context": None,
            "memory_error": err,
            "status": "storage_failed",
            "error_metadata": _error_metadata(
                "historical_memory_retrieval",
                "PreconditionError",
                err,
            ),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="historical_memory_retrieval",
                status="storage_failed",
                outcome="failed",
                error_type="PreconditionError",
                error=err,
            ),
        }

    try:
        context = retriever.retrieve_context(
            user_id=user_id,
            window_days=resolved_settings.history_window_days,
            limit=resolved_settings.history_retrieval_limit,
        )
    except (StorageError, ValueError) as exc:
        error_type = type(exc).__name__
        error_message = str(exc)
        logger.warning("Historical memory retrieval failed (%s)", error_type)
        return {
            "historical_context": None,
            "memory_error": error_message,
            "status": "storage_failed",
            "error_metadata": _error_metadata(
                "historical_memory_retrieval",
                error_type,
                error_message,
            ),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="historical_memory_retrieval",
                status="storage_failed",
                outcome="failed",
                error_type=error_type,
                error=error_message,
            ),
        }

    return {
        "historical_context": context.model_dump(),
        "memory_error": None,
        "status": "memory_retrieved",
        "trace": trace,
        "execution_trace": append_execution_trace(
            state,
            node="historical_memory_retrieval",
            status="memory_retrieved",
            outcome="succeeded",
        ),
    }


def make_historical_memory_node(
    *,
    settings: Settings | None = None,
    memory_retriever: HistoricalMemoryRetriever | None = None,
) -> Callable[[TriggerLensState], dict[str, Any]]:
    """Build a historical-memory retrieval node bound to optional settings/retriever."""

    def _node(state: TriggerLensState) -> dict[str, Any]:
        return historical_memory_retrieval(
            state,
            settings=settings,
            memory_retriever=memory_retriever,
        )

    return _node


def reflection_analysis(
    state: TriggerLensState,
    *,
    settings: Settings | None = None,
    gemini_client: GeminiClient | None = None,
) -> dict[str, Any]:
    """Run Gemini or deterministic mock reflection analysis on a validated check-in."""
    trace = append_trace(state, "reflection_analysis")

    # Idempotent retry guard: reuse an already completed analysis in state.
    if state.get("analysis") is not None and state.get("status") in {
        "analyzed",
        "recommendations_generated",
        "complete",
    }:
        existing = get_reflection_analysis(state)
        return {
            "analysis": existing.model_dump() if existing is not None else state["analysis"],
            "status": "analyzed",
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="reflection_analysis",
                status="analyzed",
                outcome="skipped",
                source=existing.source if existing is not None else state.get("analysis_source"),
                retried=True,
            ),
        }

    checkin = CheckInInput.model_validate(state["validated_input"])
    resolved_settings = settings if settings is not None else get_settings()
    provider = (resolved_settings.llm_provider or "").strip().lower()
    use_gemini = gemini_client is not None or provider == "gemini"

    if not use_gemini:
        if provider not in {"", "mock", "deterministic_mock"}:
            err = f"Unsupported LLM_PROVIDER: {resolved_settings.llm_provider}"
            return {
                "analysis": None,
                "analysis_source": None,
                "fallback_used": False,
                "analysis_error": err,
                "output_valid": False,
                "status": "analysis_failed",
                "error_metadata": _error_metadata(
                    "reflection_analysis",
                    "ConfigurationError",
                    err,
                ),
                "trace": trace,
                "execution_trace": append_execution_trace(
                    state,
                    node="reflection_analysis",
                    status="analysis_failed",
                    outcome="failed",
                    error_type="ConfigurationError",
                    error=err,
                ),
            }
        analysis = analyze_reflection(checkin)
        return {
            "analysis": analysis.model_dump(),
            "analysis_source": "deterministic_mock",
            "fallback_used": False,
            "analysis_error": None,
            "status": "analyzed",
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="reflection_analysis",
                status="analyzed",
                outcome="succeeded",
                source="deterministic_mock",
            ),
        }

    historical_context = get_historical_context(state)
    try:
        analysis = analyze_reflection_with_gemini(
            checkin,
            client=gemini_client,
            settings=resolved_settings,
            historical_context=historical_context,
        )
        return {
            "analysis": analysis.model_dump(),
            "analysis_source": "gemini",
            "fallback_used": False,
            "analysis_error": None,
            "status": "analyzed",
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="reflection_analysis",
                status="analyzed",
                outcome="succeeded",
                source="gemini",
            ),
        }
    except GeminiClientError as exc:
        error_message = str(exc)
        error_type = type(exc).__name__
        logger.warning(
            "Gemini reflection analysis failed (%s); allow_mock_fallback=%s",
            error_type,
            resolved_settings.allow_mock_fallback,
        )
        if resolved_settings.allow_mock_fallback:
            fallback_analysis = analyze_reflection(checkin)
            return {
                "analysis": fallback_analysis.model_dump(),
                "analysis_source": "deterministic_mock",
                "fallback_used": True,
                "analysis_error": error_message,
                "status": "analyzed",
                "trace": trace,
                "execution_trace": append_execution_trace(
                    state,
                    node="reflection_analysis",
                    status="analyzed",
                    outcome="succeeded",
                    source="deterministic_mock",
                    error_type=error_type,
                    error=error_message,
                ),
            }
        return {
            "analysis": None,
            "analysis_source": "gemini",
            "fallback_used": False,
            "analysis_error": error_message,
            "output_valid": False,
            "status": "analysis_failed",
            "error_metadata": _error_metadata("reflection_analysis", error_type, error_message),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="reflection_analysis",
                status="analysis_failed",
                outcome="failed",
                source="gemini",
                error_type=error_type,
                error=error_message,
            ),
        }


def make_reflection_analysis_node(
    *,
    settings: Settings | None = None,
    gemini_client: GeminiClient | None = None,
) -> Callable[[TriggerLensState], dict[str, Any]]:
    """Build a reflection-analysis graph node bound to optional settings/client."""

    def _node(state: TriggerLensState) -> dict[str, Any]:
        return reflection_analysis(state, settings=settings, gemini_client=gemini_client)

    return _node


def output_validation(state: TriggerLensState) -> dict[str, Any]:
    """Validate the reflection/trigger schema and non-medical safety rules."""
    trace = append_trace(state, "output_validation")
    if state.get("analysis") is None:
        errors = ["No analysis payload available to validate."]
        error_text = "; ".join(errors)
        return {
            "output_valid": False,
            "output_errors": errors,
            "status": "invalid_output",
            "error_metadata": _error_metadata(
                "output_validation",
                "MissingAnalysisError",
                error_text,
            ),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="output_validation",
                status="invalid_output",
                outcome="failed",
                error_type="MissingAnalysisError",
                error=error_text,
            ),
        }

    try:
        analysis = ReflectionAnalysis.model_validate(state.get("analysis") or {})
    except ValidationError as exc:
        errors = format_validation_errors(exc)
        error_text = "; ".join(errors)
        return {
            "output_valid": False,
            "output_errors": errors,
            "status": "invalid_output",
            "error_metadata": _error_metadata("output_validation", "ValidationError", error_text),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="output_validation",
                status="invalid_output",
                outcome="failed",
                error_type="ValidationError",
                error=error_text,
            ),
        }

    safety = validate_output_safety(analysis)
    if not safety.passed:
        error_text = "; ".join(safety.errors)
        return {
            "output_valid": False,
            "output_errors": safety.errors,
            "status": "invalid_output",
            "error_metadata": _error_metadata(
                "output_validation",
                "SafetyValidationError",
                error_text,
            ),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="output_validation",
                status="invalid_output",
                outcome="failed",
                source=analysis.source,
                error_type="SafetyValidationError",
                error=error_text,
            ),
        }

    return {
        "analysis": analysis.model_dump(),
        "output_valid": True,
        "output_errors": [],
        "status": "complete",
        "trace": trace,
        "execution_trace": append_execution_trace(
            state,
            node="output_validation",
            status="complete",
            outcome="succeeded",
            source=analysis.source,
        ),
    }


def pattern_analysis(
    state: TriggerLensState,
    *,
    pattern_tool: PatternAnalysisTool | None = None,
    final_step: bool = False,
) -> dict[str, Any]:
    """Run deterministic pattern & trend analysis on retrieved historical context."""
    trace = append_trace(state, "pattern_analysis")
    resolved_status = "complete" if final_step else "patterns_analyzed"

    if not state.get("output_valid") or state.get("analysis") is None:
        err = "Pattern analysis cannot run before successful reflection validation."
        return {
            "pattern_analysis": None,
            "status": "analysis_failed",
            "error_metadata": _error_metadata("pattern_analysis", "PreconditionError", err),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="pattern_analysis",
                status="analysis_failed",
                outcome="failed",
                error_type="PreconditionError",
                error=err,
            ),
        }

    # Idempotent retry guard: reuse an already computed pattern analysis in state.
    if state.get("pattern_analysis") is not None and state.get("status") in {
        "patterns_analyzed",
        "recommendations_generated",
        "complete",
    }:
        existing = get_pattern_analysis(state)
        return {
            "pattern_analysis": (
                existing.model_dump() if existing is not None else state["pattern_analysis"]
            ),
            "status": resolved_status,
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="pattern_analysis",
                status=resolved_status,
                outcome="skipped",
                retried=True,
            ),
        }

    tool = pattern_tool if pattern_tool is not None else PatternAnalysisTool()
    historical_context = get_historical_context(state)
    user_id = state.get("user_id")
    try:
        if historical_context is None:
            result = tool.analyze([], user_id=user_id)
        else:
            result = tool.analyze(historical_context, user_id=user_id)
    except ValueError as exc:
        err = str(exc)
        error_type = type(exc).__name__
        logger.warning("Pattern analysis validation failed (%s)", error_type)
        return {
            "pattern_analysis": None,
            "status": "storage_failed",
            "memory_error": err,
            "error_metadata": _error_metadata("pattern_analysis", error_type, err),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="pattern_analysis",
                status="storage_failed",
                outcome="failed",
                error_type=error_type,
                error=err,
            ),
        }

    return {
        "pattern_analysis": result.model_dump(),
        "status": resolved_status,
        "trace": trace,
        "execution_trace": append_execution_trace(
            state,
            node="pattern_analysis",
            status=resolved_status,
            outcome="succeeded",
        ),
    }


def make_pattern_analysis_node(
    *,
    pattern_tool: PatternAnalysisTool | None = None,
    final_step: bool = False,
) -> Callable[[TriggerLensState], dict[str, Any]]:
    """Build a deterministic pattern-analysis graph node."""

    def _node(state: TriggerLensState) -> dict[str, Any]:
        return pattern_analysis(
            state,
            pattern_tool=pattern_tool,
            final_step=final_step,
        )

    return _node


def recommendation_generation(
    state: TriggerLensState,
    *,
    settings: Settings | None = None,
    gemini_client: GeminiClient | None = None,
) -> dict[str, Any]:
    """Generate personalized activity recommendations after validated analysis."""
    trace = append_trace(state, "recommendation_generation")

    if not state.get("output_valid") or state.get("analysis") is None:
        err = "Recommendations cannot run before successful analysis and output validation."
        return {
            "recommendation_plan": None,
            "recommendation_valid": False,
            "recommendation_error": err,
            "recommendation_errors": [],
            "status": "recommendation_failed",
            "error_metadata": _error_metadata(
                "recommendation_generation",
                "PreconditionError",
                err,
            ),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="recommendation_generation",
                status="recommendation_failed",
                outcome="failed",
                error_type="PreconditionError",
                error=err,
            ),
        }

    # Idempotent retry guard: reuse an already generated plan in state.
    if state.get("recommendation_plan") is not None and state.get("status") in {
        "recommendations_generated",
        "complete",
    }:
        existing_plan = get_recommendation_plan(state)
        return {
            "recommendation_plan": (
                existing_plan.model_dump()
                if existing_plan is not None
                else state["recommendation_plan"]
            ),
            "status": "recommendations_generated",
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="recommendation_generation",
                status="recommendations_generated",
                outcome="skipped",
                source=existing_plan.source if existing_plan is not None else None,
                retried=True,
            ),
        }

    checkin = get_validated_checkin(state)
    analysis = get_reflection_analysis(state)
    if checkin is None or analysis is None:
        err = "Validated check-in or analysis missing in workflow state."
        return {
            "recommendation_plan": None,
            "recommendation_valid": False,
            "recommendation_error": err,
            "recommendation_errors": [],
            "status": "recommendation_failed",
            "error_metadata": _error_metadata(
                "recommendation_generation",
                "PreconditionError",
                err,
            ),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="recommendation_generation",
                status="recommendation_failed",
                outcome="failed",
                error_type="PreconditionError",
                error=err,
            ),
        }

    resolved_settings = settings if settings is not None else get_settings()
    provider = (resolved_settings.llm_provider or "").strip().lower()
    use_gemini = gemini_client is not None or provider == "gemini"
    historical_context = get_historical_context(state)
    current_patterns = get_pattern_analysis(state)

    try:
        if use_gemini:
            plan = generate_recommendations(
                checkin,
                analysis,
                client=gemini_client,
                settings=resolved_settings,
                historical_context=historical_context,
                pattern_analysis=current_patterns,
            )
        else:
            plan = generate_mock_recommendations(
                checkin,
                analysis,
                pattern_analysis=current_patterns,
                historical_context=historical_context,
            )
    except GeminiClientError as exc:
        error_message = str(exc)
        error_type = type(exc).__name__
        logger.warning("Gemini recommendation generation failed (%s)", error_type)
        return {
            "recommendation_plan": None,
            "recommendation_valid": False,
            "recommendation_error": error_message,
            "recommendation_errors": [],
            "status": "recommendation_failed",
            "error_metadata": _error_metadata(
                "recommendation_generation",
                error_type,
                error_message,
            ),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="recommendation_generation",
                status="recommendation_failed",
                outcome="failed",
                source="gemini",
                error_type=error_type,
                error=error_message,
            ),
        }

    return {
        "recommendation_plan": plan.model_dump(),
        "recommendation_valid": None,
        "recommendation_error": None,
        "recommendation_errors": [],
        "status": "recommendations_generated",
        "trace": trace,
        "execution_trace": append_execution_trace(
            state,
            node="recommendation_generation",
            status="recommendations_generated",
            outcome="succeeded",
            source=plan.source,
        ),
    }


def final_safety_validation(state: TriggerLensState) -> dict[str, Any]:
    """Run final safety and integrity validation across analysis and recommendations."""
    trace = append_trace(state, "final_safety_validation")

    if (
        not state.get("output_valid")
        or state.get("analysis") is None
        or state.get("recommendation_error") is not None
        or (state.get("analysis_error") is not None and not state.get("fallback_used"))
    ):
        errors = ["Earlier workflow step failed; completion is blocked."]
        error_text = "; ".join(errors)
        return {
            "recommendation_plan": None,
            "recommendation_valid": False,
            "recommendation_errors": errors,
            "status": "invalid_recommendations",
            "error_metadata": _error_metadata(
                "final_safety_validation",
                "WorkflowIntegrityError",
                error_text,
            ),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="final_safety_validation",
                status="invalid_recommendations",
                outcome="failed",
                error_type="WorkflowIntegrityError",
                error=error_text,
            ),
        }

    try:
        checkin = CheckInInput.model_validate(state["validated_input"])
        analysis = ReflectionAnalysis.model_validate(state["analysis"])
        plan = RecommendationPlan.model_validate(state.get("recommendation_plan") or {})
    except ValidationError as exc:
        errors = format_validation_errors(exc)
        error_text = "; ".join(errors)
        return {
            "recommendation_plan": None,
            "recommendation_valid": False,
            "recommendation_errors": errors,
            "status": "invalid_recommendations",
            "error_metadata": _error_metadata(
                "final_safety_validation",
                "ValidationError",
                error_text,
            ),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="final_safety_validation",
                status="invalid_recommendations",
                outcome="failed",
                error_type="ValidationError",
                error=error_text,
            ),
        }

    analysis_safety = validate_output_safety(analysis)
    rec_safety = validate_recommendations_safety(
        plan,
        checkin=checkin,
        analysis=analysis,
        pattern_analysis=get_pattern_analysis(state),
        historical_context=get_historical_context(state),
    )
    all_errors = [*analysis_safety.errors, *rec_safety.errors]
    if all_errors:
        error_text = "; ".join(all_errors)
        return {
            "recommendation_plan": None,
            "recommendation_valid": False,
            "recommendation_errors": all_errors,
            "status": "invalid_recommendations",
            "error_metadata": _error_metadata(
                "final_safety_validation",
                "SafetyValidationError",
                error_text,
            ),
            "trace": trace,
            "execution_trace": append_execution_trace(
                state,
                node="final_safety_validation",
                status="invalid_recommendations",
                outcome="failed",
                source=plan.source,
                error_type="SafetyValidationError",
                error=error_text,
            ),
        }

    return {
        "recommendation_plan": plan.model_dump(),
        "recommendation_valid": True,
        "recommendation_error": None,
        "recommendation_errors": [],
        "status": "complete",
        "trace": trace,
        "execution_trace": append_execution_trace(
            state,
            node="final_safety_validation",
            status="complete",
            outcome="succeeded",
            source=plan.source,
        ),
    }


def make_recommendation_node(
    *,
    settings: Settings | None = None,
    gemini_client: GeminiClient | None = None,
) -> Callable[[TriggerLensState], dict[str, Any]]:
    """Build a recommendation-generation graph node bound to settings/client."""

    def _node(state: TriggerLensState) -> dict[str, Any]:
        return recommendation_generation(state, settings=settings, gemini_client=gemini_client)

    return _node
