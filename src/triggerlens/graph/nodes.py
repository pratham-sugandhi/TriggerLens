"""Nodes for the Phase 1 check-in graph.

START -> input_validation -> reflection_analysis -> output_validation -> END

Invalid input stops after input validation. Reflection analysis is a
deterministic mock, not a language-model call.
"""

from typing import Any

from pydantic import ValidationError

from triggerlens.graph.state import TriggerLensState, append_trace
from triggerlens.safety.validation import validate_output_safety
from triggerlens.schemas.analysis import ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.errors import format_validation_errors
from triggerlens.services.reflection_analysis import analyze_reflection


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


def reflection_analysis(state: TriggerLensState) -> dict[str, Any]:
    """Run the deterministic mock analyzer on a validated check-in."""
    trace = append_trace(state, "reflection_analysis")
    checkin = CheckInInput.model_validate(state["validated_input"])
    analysis = analyze_reflection(checkin)
    return {
        "analysis": analysis.model_dump(),
        "status": "analyzed",
        "trace": trace,
    }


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
