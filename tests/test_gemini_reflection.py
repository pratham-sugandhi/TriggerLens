"""Unit tests for Phase 2.2 Gemini-powered reflection analysis (mocked, no real API calls)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx2
import pytest
from google.genai import errors as genai_errors
from pydantic import ValidationError

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.config.settings import Settings
from triggerlens.schemas.analysis import (
    DISCLAIMER,
    GeminiReflectionOutput,
    ReflectionAnalysis,
)
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.services.gemini_client import (
    GeminiClient,
    GeminiInvalidResponseError,
    GeminiTimeoutError,
)
from triggerlens.services.gemini_reflection_analysis import (
    GEMINI_REFLECTION_SYSTEM_INSTRUCTION,
    analyze_reflection_with_gemini,
    build_reflection_prompt,
)


def _gemini_settings(*, allow_mock_fallback: bool = False) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="gemini",
        allow_mock_fallback=allow_mock_fallback,
        gemini_api_key="unit-test-placeholder",
        gemini_model="gemini-2.5-flash",
        gemini_timeout_seconds=15.0,
    )


def _mock_settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_provider=None,
        gemini_api_key="unit-test-placeholder",
        gemini_model="gemini-2.5-flash",
    )


def _sample_gemini_output() -> GeminiReflectionOutput:
    return GeminiReflectionOutput(
        emotional_indicators=["feeling overwhelmed", "tension"],
        reported_stress_indicators=[
            "User reported feeling overwhelmed by deadlines.",
            "User rated stress level at 8/10.",
        ],
        possible_stress_factors=[
            "Heavy workload may be contributing to perceived pressure.",
            "Short sleep duration (5 hours) may co-occur with fatigue.",
        ],
        evidence=[
            "User wrote: 'I felt overwhelmed by deadlines today.'",
            "User reported sleep_hours=5, screen_time_hours=9, workload=high, stress_level=8.",
        ],
        missing_information=[
            "Whether deadlines are recurring or temporary.",
            "Timing of screen exposure relative to sleep.",
        ],
        insufficient_evidence=False,
        explanation=(
            "User-reported facts: the reflection describes feeling overwhelmed by deadlines "
            "with 5 hours of sleep, 9 hours of screen time, high workload, and stress level 8/10. "
            "Tentative interpretation: deadline pressure and limited rest may be associated with "
            "the reported strain, though a single check-in cannot establish causation."
        ),
    )


def test_checkin_input_accepts_and_validates_stress_level() -> None:
    valid = CheckInInput.model_validate(
        {
            "reflection": "Tight deadlines all afternoon.",
            "stress_level": 7,
            "lifestyle": {"sleep_hours": 6.5, "screen_time_hours": 8, "workload": "high"},
        }
    )
    assert valid.stress_level == 7

    with pytest.raises(ValidationError):
        CheckInInput.model_validate({"reflection": "Rough day.", "stress_level": 11})

    with pytest.raises(ValidationError):
        CheckInInput.model_validate({"reflection": "Rough day.", "stress_level": 0})


def test_build_reflection_prompt_includes_all_fields_and_marks_omitted() -> None:
    checkin = CheckInInput.model_validate(
        {
            "reflection": "Feeling tense before a release.",
            "stress_level": 8,
            "lifestyle": {"sleep_hours": 5.5, "workload": "high"},
        }
    )
    prompt = build_reflection_prompt(checkin)
    assert "Feeling tense before a release." in prompt
    assert "8/10" in prompt
    assert "5.5 hours" in prompt
    assert "Screen time: not provided" in prompt
    assert "Workload: high" in prompt


def test_analyze_reflection_with_gemini_returns_validated_structured_output() -> None:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.return_value = SimpleNamespace(
        parsed=_sample_gemini_output(),
        text="{}",
    )
    settings = _gemini_settings()
    client = GeminiClient(settings=settings, sdk_client=sdk_client)
    checkin = CheckInInput.model_validate(
        {
            "reflection": "I felt overwhelmed by deadlines today.",
            "stress_level": 8,
            "lifestyle": {"sleep_hours": 5, "screen_time_hours": 9, "workload": "high"},
        }
    )

    analysis = analyze_reflection_with_gemini(checkin, client=client, settings=settings)

    assert analysis.source == "gemini"
    assert analysis.is_mock is False
    assert analysis.disclaimer == DISCLAIMER
    assert analysis.suggestions == []
    assert analysis.emotional_indicators == ["feeling overwhelmed", "tension"]
    assert len(analysis.evidence) == 2
    assert len(analysis.missing_information) == 2
    assert analysis.insufficient_evidence is False

    call_kwargs = sdk_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-2.5-flash"
    config = call_kwargs["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_schema is GeminiReflectionOutput
    assert config.system_instruction == GEMINI_REFLECTION_SYSTEM_INSTRUCTION
    assert config.http_options.timeout == 15000


def test_gemini_structured_output_rejects_missing_or_invalid_fields() -> None:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.return_value = SimpleNamespace(
        parsed=None,
        text='{"emotional_indicators": ["tense"], "insufficient_evidence": "not-a-bool"}',
    )
    settings = _gemini_settings()
    client = GeminiClient(settings=settings, sdk_client=sdk_client)

    with pytest.raises(GeminiInvalidResponseError, match="schema validation"):
        client.generate_structured(
            prompt="Analyze check-in.",
            response_schema=GeminiReflectionOutput,
        )


def test_gemini_structured_output_maps_timeout_error() -> None:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.side_effect = httpx2.ReadTimeout("request timed out")
    client = GeminiClient(settings=_gemini_settings(), sdk_client=sdk_client)

    with pytest.raises(GeminiTimeoutError, match="timed out"):
        client.generate_structured(
            prompt="Analyze check-in.",
            response_schema=GeminiReflectionOutput,
        )


def test_orchestrator_runs_gemini_workflow_end_to_end() -> None:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.return_value = SimpleNamespace(
        parsed=_sample_gemini_output(),
        text="{}",
    )
    settings = _gemini_settings()
    client = GeminiClient(settings=settings, sdk_client=sdk_client)
    orchestrator = TriggerLensOrchestrator(settings=settings, gemini_client=client)

    result = orchestrator.run(
        {
            "reflection": "I felt overwhelmed by deadlines today.",
            "stress_level": 8,
            "lifestyle": {"sleep_hours": 5, "screen_time_hours": 9, "workload": "high"},
        }
    )

    assert result.status == "complete"
    assert result.output_valid is True
    assert result.stored is True
    assert result.analysis_source == "gemini"
    assert result.fallback_used is False
    assert result.analysis_error is None
    assert result.analysis is not None
    assert result.analysis.source == "gemini"
    assert result.analysis.is_mock is False
    assert result.run_record.used_mock_analysis is False
    assert result.run_record.analysis_source == "gemini"
    assert result.run_record.fallback_used is False
    assert result.trace == ["input_validation", "reflection_analysis", "output_validation"]


def test_orchestrator_handles_insufficient_input_evidence_without_inventing_history() -> None:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.return_value = SimpleNamespace(
        parsed=GeminiReflectionOutput(
            emotional_indicators=[],
            reported_stress_indicators=[],
            possible_stress_factors=[],
            evidence=["User wrote: 'Busy day.'"],
            missing_information=[
                "Stress level was not provided.",
                "Sleep duration, screen time, and workload were not provided.",
            ],
            insufficient_evidence=True,
            explanation=(
                "Evidence is insufficient to identify clear stress patterns from this single "
                "brief note. User-reported fact: 'Busy day.'"
            ),
        ),
        text="{}",
    )
    settings = _gemini_settings()
    client = GeminiClient(settings=settings, sdk_client=sdk_client)
    orchestrator = TriggerLensOrchestrator(settings=settings, gemini_client=client)

    result = orchestrator.run({"reflection": "Busy day."})

    assert result.status == "complete"
    assert result.output_valid is True
    assert result.analysis is not None
    assert result.analysis.insufficient_evidence is True
    assert len(result.analysis.missing_information) == 2
    assert "Insufficient evidence" in result.analysis.stress_signals[0]


def test_orchestrator_rejects_unsafe_gemini_output() -> None:
    unsafe_output = _sample_gemini_output().model_copy(
        update={"explanation": "This sounds like an anxiety disorder diagnosis."}
    )
    sdk_client = MagicMock()
    sdk_client.models.generate_content.return_value = SimpleNamespace(
        parsed=unsafe_output,
        text="{}",
    )
    settings = _gemini_settings()
    client = GeminiClient(settings=settings, sdk_client=sdk_client)
    orchestrator = TriggerLensOrchestrator(settings=settings, gemini_client=client)

    result = orchestrator.run({"reflection": "I felt tense all morning."})

    assert result.status == "invalid_output"
    assert result.output_valid is False
    assert result.stored is False
    assert result.analysis is None
    assert any("diagnos" in err for err in result.output_errors)


def test_orchestrator_does_not_silently_fallback_on_api_timeout_or_failure() -> None:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.side_effect = genai_errors.ServerError(
        503,
        {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Backend unavailable"}},
    )
    settings = _gemini_settings(allow_mock_fallback=False)
    client = GeminiClient(settings=settings, sdk_client=sdk_client)
    orchestrator = TriggerLensOrchestrator(settings=settings, gemini_client=client)

    result = orchestrator.run({"reflection": "I felt stressed after meetings."})

    assert result.status == "analysis_failed"
    assert result.output_valid is False
    assert result.stored is False
    assert result.analysis is None
    assert result.analysis_source == "gemini"
    assert result.fallback_used is False
    assert result.analysis_error is not None
    assert "503" in result.analysis_error
    assert result.run_record.used_mock_analysis is False
    assert result.run_record.error_count == 1
    assert result.trace == ["input_validation", "reflection_analysis"]
    assert len(orchestrator.store.list_all()) == 0


def test_orchestrator_explicit_mock_fallback_exposes_fallback_and_error_status() -> None:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.side_effect = httpx2.ReadTimeout("timed out")
    settings = _gemini_settings(allow_mock_fallback=True)
    client = GeminiClient(settings=settings, sdk_client=sdk_client)
    orchestrator = TriggerLensOrchestrator(settings=settings, gemini_client=client)

    result = orchestrator.run(
        {
            "reflection": "I felt overwhelmed after deadlines.",
            "lifestyle": {"sleep_hours": 5, "workload": "high"},
        }
    )

    assert result.status == "complete"
    assert result.output_valid is True
    assert result.stored is True
    assert result.analysis is not None
    assert result.analysis.source == "deterministic_mock"
    assert result.analysis.is_mock is True
    assert result.analysis_source == "deterministic_mock"
    assert result.fallback_used is True
    assert result.analysis_error is not None
    assert "timed out" in result.analysis_error
    assert result.run_record.used_mock_analysis is True
    assert result.run_record.analysis_source == "deterministic_mock"
    assert result.run_record.fallback_used is True


def test_reflection_analysis_schema_enforces_source_and_mock_flag_consistency() -> None:
    payload = _sample_gemini_output()
    with pytest.raises(ValidationError):
        ReflectionAnalysis(
            stress_signals=payload.reported_stress_indicators,
            themes=payload.possible_stress_factors,
            explanation=payload.explanation,
            safety_notes=["Safe note."],
            disclaimer=DISCLAIMER,
            is_mock=True,
            source="gemini",
        )


def test_existing_workflow_uses_mock_when_provider_is_unset() -> None:
    orchestrator = TriggerLensOrchestrator(settings=_mock_settings())
    result = orchestrator.run(
        {
            "reflection": "I felt overwhelmed by deadlines.",
            "lifestyle": {"sleep_hours": 5, "workload": "high"},
        }
    )

    assert result.status == "complete"
    assert result.analysis is not None
    assert result.analysis.source == "deterministic_mock"
    assert result.analysis.is_mock is True
    assert result.analysis_source == "deterministic_mock"
    assert result.fallback_used is False
    assert result.analysis_error is None
