"""Phase 2 QA tests: metadata, logging privacy, SDK edge cases, and synthetic evaluation."""

import logging
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors as genai_errors

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.config.settings import Settings
from triggerlens.schemas.analysis import GeminiReflectionOutput
from triggerlens.schemas.recommendations import (
    GeminiRecommendationItem,
    GeminiRecommendationOutput,
)
from triggerlens.services.gemini_client import GeminiClient, GeminiInvalidResponseError


def _gemini_settings(*, enable_recommendations: bool = True) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="gemini",
        enable_recommendations=enable_recommendations,
        allow_mock_fallback=False,
        gemini_api_key="qa-secret-placeholder-key",
        gemini_model="gemini-2.5-flash",
    )


def test_orchestrator_records_execution_time_and_full_metadata() -> None:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.side_effect = [
        SimpleNamespace(
            parsed=GeminiReflectionOutput(
                emotional_indicators=["overwhelmed"],
                reported_stress_indicators=["Feeling overwhelmed."],
                user_reported_facts=["Slept 5 hours."],
                observed_lifestyle_indicators=["Short sleep."],
                possible_stress_factors=["Short sleep may relate to strain."],
                evidence=["User wrote: 'Feeling overwhelmed after 5 hours sleep.'"],
                missing_information=[],
                insufficient_evidence=False,
                explanation="User-reported facts: 5 hours sleep and feeling overwhelmed.",
            ),
            text="{}",
        ),
        SimpleNamespace(
            parsed=GeminiRecommendationOutput(
                recommendations=[
                    GeminiRecommendationItem(
                        category="sleep_routine",
                        title="Evening wind-down",
                        description="Step away from bright screens before sleep.",
                        reason="Gentle routine support after short sleep.",
                        supporting_evidence=["Reported sleep duration: 5 hours."],
                        duration_or_frequency="20 minutes tonight",
                        expected_observation="Note next-morning alertness.",
                    )
                ],
                personalization_summary="Tailored to sleep routine.",
            ),
            text="{}",
        ),
    ]
    settings = _gemini_settings()
    client = GeminiClient(settings=settings, sdk_client=sdk_client)
    result = TriggerLensOrchestrator(settings=settings, gemini_client=client).run(
        {"reflection": "Feeling overwhelmed after 5 hours sleep.", "lifestyle": {"sleep_hours": 5}}
    )

    assert result.status == "complete"
    assert result.total_execution_ms is not None
    assert result.total_execution_ms >= 0.0
    assert result.run_record.total_execution_ms == result.total_execution_ms
    assert result.analysis_source == "gemini"
    assert result.fallback_used is False
    assert result.error_metadata is None
    assert len(result.execution_trace) == 5


def test_logging_does_not_expose_api_key_or_reflection_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "super-secret-api-key-999"
    private_reflection = "Private journal entry: feeling anxious about quarterly review."
    sdk_client = MagicMock()
    sdk_client.models.generate_content.side_effect = genai_errors.APIError(
        401,
        {"error": {"code": 401, "status": "UNAUTHENTICATED", "message": f"Bad {secret_key}"}},
    )
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        allow_mock_fallback=False,
        gemini_api_key=secret_key,
        gemini_model="gemini-2.5-flash",
    )
    client = GeminiClient(settings=settings, sdk_client=sdk_client)

    with caplog.at_level(logging.DEBUG, logger="triggerlens"):
        result = TriggerLensOrchestrator(settings=settings, gemini_client=client).run(
            {"reflection": private_reflection}
        )

    assert result.status == "analysis_failed"
    assert secret_key not in caplog.text
    assert private_reflection not in caplog.text
    assert secret_key not in (result.analysis_error or "")


def test_gemini_client_maps_unknown_api_response_error() -> None:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.side_effect = genai_errors.UnknownApiResponseError(
        "Unexpected non-JSON payload"
    )
    client = GeminiClient(settings=_gemini_settings(), sdk_client=sdk_client)

    with pytest.raises(GeminiInvalidResponseError, match="unreadable"):
        client.generate_text("Hello")


def test_reproducible_synthetic_evaluation_suite_passes_all_cases() -> None:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "evaluate_phase2.py"
    namespace = runpy.run_path(str(script_path))
    report = namespace["run_phase2_evaluation"]()

    assert report["mode"] == "deterministic_mocked_gemini"
    assert report["cases_total"] == 8
    assert report["cases_passed"] == 8
    for metric in report["metrics"].values():
        assert metric["passed"] == metric["total"]
