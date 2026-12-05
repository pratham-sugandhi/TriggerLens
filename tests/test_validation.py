"""Schema tests for check-in input, analysis output, and safety."""

import pytest
from pydantic import ValidationError

from triggerlens.graph.nodes import output_validation
from triggerlens.schemas.analysis import DISCLAIMER, ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.services.reflection_analysis import analyze_reflection


def test_valid_input_is_accepted() -> None:
    checkin = CheckInInput.model_validate(
        {
            "reflection": "  I felt calm and finished my tasks.  ",
            "lifestyle": {
                "sleep_hours": 7.5,
                "screen_time_hours": 3,
                "workload": "moderate",
            },
        }
    )
    assert checkin.reflection == "I felt calm and finished my tasks."
    assert checkin.lifestyle.sleep_hours == 7.5
    assert checkin.lifestyle.workload == "moderate"


def test_missing_reflection_is_rejected() -> None:
    with pytest.raises(ValidationError) as exc_info:
        CheckInInput.model_validate({"lifestyle": {"sleep_hours": 7}})
    assert any(error["loc"] == ("reflection",) for error in exc_info.value.errors())


def test_blank_reflection_is_rejected() -> None:
    with pytest.raises(ValidationError) as exc_info:
        CheckInInput.model_validate({"reflection": "   "})
    assert "reflection is required" in str(exc_info.value)


def test_invalid_lifestyle_values_are_rejected() -> None:
    with pytest.raises(ValidationError) as exc_info:
        CheckInInput.model_validate(
            {
                "reflection": "A long day.",
                "lifestyle": {
                    "sleep_hours": -1,
                    "screen_time_hours": 30,
                    "workload": "extreme",
                },
            }
        )
    locations = {error["loc"] for error in exc_info.value.errors()}
    assert ("lifestyle", "sleep_hours") in locations
    assert ("lifestyle", "screen_time_hours") in locations
    assert ("lifestyle", "workload") in locations


def test_structured_output_requires_complete_analysis() -> None:
    with pytest.raises(ValidationError):
        ReflectionAnalysis.model_validate({"stress_signals": ["one signal"]})


def test_structured_output_rejects_a_non_mock_source() -> None:
    checkin = CheckInInput.model_validate({"reflection": "Today felt steady."})
    payload = analyze_reflection(checkin).model_dump()
    payload["source"] = "language_model"
    with pytest.raises(ValidationError):
        ReflectionAnalysis.model_validate(payload)


def test_output_validation_rejects_medical_suggestion() -> None:
    checkin = CheckInInput.model_validate({"reflection": "Today felt steady."})
    payload = analyze_reflection(checkin).model_dump()
    payload["suggestions"] = ["You should take medication tonight."]
    state = output_validation(
        {
            "analysis": payload,
            "trace": ["input_validation", "reflection_analysis"],
        }
    )
    assert state["status"] == "invalid_output"
    assert state["output_valid"] is False
    assert any("medication" in error for error in state["output_errors"])
    assert payload["disclaimer"] == DISCLAIMER
