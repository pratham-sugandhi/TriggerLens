"""Nodes for the TriggerLens check-in graph.

START -> input_validation -> reflection_analysis -> output_validation -> END

Invalid input stops after input validation. Reflection analysis uses Gemini
when configured (`LLM_PROVIDER=gemini` or injected client) and preserves the
deterministic mock for mock mode or explicit fallback.
"""

import logging
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from triggerlens.config.settings import Settings, get_settings
from triggerlens.graph.state import TriggerLensState, append_trace
from triggerlens.safety.validation import (
    validate_output_safety,
    validate_recommendations_safety,
)
from triggerlens.schemas.analysis import ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.errors import format_validation_errors
from triggerlens.services.gemini_client import GeminiClient, GeminiClientError
from triggerlens.services.gemini_reflection_analysis import analyze_reflection_with_gemini
from triggerlens.services.recommendation_engine import (
    generate_mock_recommendations,
    generate_recommendations,
)
from triggerlens.services.reflection_analysis import analyze_reflection

logger = logging.getLogger(__name__)


def input_validation(state: TriggerLensState) -> dict[str, Any]:
    """Validate the raw check-in. Failures end the graph early."""
    trace = append_trace(state, "input_validation")
    try:
        checkin = CheckInInput.model_validate(state.get("raw_input") or {})
    except ValidationError as exc:
        return {
            "validated_input": None,
            "validation_errors": format_validation_errors(exc),
            "status": "invalid_input",
            "trace": trace,
        }
    return {
        "validated_input": checkin.model_dump(),
        "validation_errors": [],
        "status": "validated",
        "trace": trace,
    }


def reflection_analysis(
    state: TriggerLensState,
    *,
    settings: Settings | None = None,
    gemini_client: GeminiClient | None = None,
) -> dict[str, Any]:
    """Run Gemini or deterministic mock reflection analysis on a validated check-in."""
    trace = append_trace(state, "reflection_analysis")
    checkin = CheckInInput.model_validate(state["validated_input"])
    resolved_settings = settings if settings is not None else get_settings()
    provider = (resolved_settings.llm_provider or "").strip().lower()
    use_gemini = gemini_client is not None or provider == "gemini"

    if not use_gemini:
        if provider not in {"", "mock", "deterministic_mock"}:
            return {
                "analysis": None,
                "analysis_source": None,
                "fallback_used": False,
                "analysis_error": f"Unsupported LLM_PROVIDER: {resolved_settings.llm_provider}",
                "output_valid": False,
                "status": "analysis_failed",
                "trace": trace,
            }
        analysis = analyze_reflection(checkin)
        return {
            "analysis": analysis.model_dump(),
            "analysis_source": "deterministic_mock",
            "fallback_used": False,
            "analysis_error": None,
            "status": "analyzed",
            "trace": trace,
        }

    try:
        analysis = analyze_reflection_with_gemini(
            checkin,
            client=gemini_client,
            settings=resolved_settings,
        )
        return {
            "analysis": analysis.model_dump(),
            "analysis_source": "gemini",
            "fallback_used": False,
            "analysis_error": None,
            "status": "analyzed",
            "trace": trace,
        }
    except GeminiClientError as exc:
        error_message = str(exc)
        logger.warning(
            "Gemini reflection analysis failed (%s); allow_mock_fallback=%s",
            type(exc).__name__,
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
            }
        return {
            "analysis": None,
            "analysis_source": "gemini",
            "fallback_used": False,
            "analysis_error": error_message,
            "output_valid": False,
            "status": "analysis_failed",
            "trace": trace,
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
    """Validate the analysis schema and the non-medical safety rules."""
    trace = append_trace(state, "output_validation")
    try:
        analysis = ReflectionAnalysis.model_validate(state.get("analysis") or {})
    except ValidationError as exc:
        return {
            "output_valid": False,
            "output_errors": format_validation_errors(exc),
            "status": "invalid_output",
            "trace": trace,
        }

    safety = validate_output_safety(analysis)
    if not safety.passed:
        return {
            "output_valid": False,
            "output_errors": safety.errors,
            "status": "invalid_output",
            "trace": trace,
        }

    return {
        "analysis": analysis.model_dump(),
        "output_valid": True,
        "output_errors": [],
        "status": "complete",
        "trace": trace,
    }


def recommendation_generation(
    state: TriggerLensState,
    *,
    settings: Settings | None = None,
    gemini_client: GeminiClient | None = None,
) -> dict[str, Any]:
    """Generate and safety-validate personalized activity recommendations."""
    trace = append_trace(state, "recommendation_generation")
    checkin = CheckInInput.model_validate(state["validated_input"])
    analysis = ReflectionAnalysis.model_validate(state["analysis"])
    resolved_settings = settings if settings is not None else get_settings()
    provider = (resolved_settings.llm_provider or "").strip().lower()
    use_gemini = gemini_client is not None or provider == "gemini"

    try:
        if use_gemini:
            plan = generate_recommendations(
                checkin,
                analysis,
                client=gemini_client,
                settings=resolved_settings,
            )
        else:
            plan = generate_mock_recommendations(checkin, analysis)
    except GeminiClientError as exc:
        logger.warning("Gemini recommendation generation failed (%s)", type(exc).__name__)
        return {
            "recommendation_plan": None,
            "recommendation_valid": False,
            "recommendation_error": str(exc),
            "recommendation_errors": [],
            "status": "recommendation_failed",
            "trace": trace,
        }

    safety = validate_recommendations_safety(plan, checkin=checkin, analysis=analysis)
    if not safety.passed:
        return {
            "recommendation_plan": None,
            "recommendation_valid": False,
            "recommendation_error": None,
            "recommendation_errors": safety.errors,
            "status": "invalid_recommendations",
            "trace": trace,
        }

    return {
        "recommendation_plan": plan.model_dump(),
        "recommendation_valid": True,
        "recommendation_error": None,
        "recommendation_errors": [],
        "status": "complete",
        "trace": trace,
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
