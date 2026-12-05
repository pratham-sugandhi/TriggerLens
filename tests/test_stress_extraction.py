"""Unit tests for Phase 2.3 stress indicator and possible trigger extraction."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors as genai_errors
from pydantic import ValidationError

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.config.settings import Settings
from triggerlens.schemas.analysis import (
    DISCLAIMER,
    HISTORICAL_PATTERN_UNAVAILABLE_NOTE,
    GeminiReflectionOutput,
    ReflectionAnalysis,
)
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.services.gemini_client import GeminiClient
from triggerlens.services.gemini_reflection_analysis import (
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
    )


def _mocked_orchestrator(
    output: GeminiReflectionOutput,
    *,
    allow_mock_fallback: bool = False,
) -> TriggerLensOrchestrator:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.return_value = SimpleNamespace(
        parsed=output,
        text="{}",
    )
    settings = _gemini_settings(allow_mock_fallback=allow_mock_fallback)
    client = GeminiClient(settings=settings, sdk_client=sdk_client)
    return TriggerLensOrchestrator(settings=settings, gemini_client=client)


def test_screen_usage_timing_is_normalized_and_included_in_prompt() -> None:
    checkin = CheckInInput.model_validate(
        {
            "reflection": "Watched videos in bed.",
            "lifestyle": {"screen_usage_timing": "  late_night  "},
        }
    )
    assert checkin.lifestyle.screen_usage_timing == "late_night"

    blank_timing = CheckInInput.model_validate(
        {
            "reflection": "Normal day.",
            "lifestyle": {"screen_usage_timing": "   "},
        }
    )
    assert blank_timing.lifestyle.screen_usage_timing is None

    prompt = build_reflection_prompt(checkin)
    assert "Screen usage timing: late_night" in prompt


def test_missing_lifestyle_data_limits_confidence_and_reports_missing_fields() -> None:
    output = GeminiReflectionOutput(
        emotional_indicators=["tense"],
        reported_stress_indicators=["User reported feeling stressed about upcoming reviews."],
        user_reported_facts=["User wrote: 'Feeling stressed about upcoming reviews.'"],
        observed_lifestyle_indicators=[],
        possible_stress_factors=["Upcoming review workload may relate to stress."],
        evidence=["User wrote: 'Feeling stressed about upcoming reviews.'"],
        missing_information=["Sleep duration was not provided."],
        insufficient_evidence=False,
        explanation=(
            "User-reported fact: feeling stressed about upcoming reviews. "
            "Lifestyle context was not provided, so confidence remains limited."
        ),
    )
    orchestrator = _mocked_orchestrator(output)
    result = orchestrator.run({"reflection": "Feeling stressed about upcoming reviews."})

    assert result.status == "complete"
    assert result.analysis is not None
    assert result.analysis.confidence == "limited"
    assert result.analysis.observation_scope == "single_observation"
    assert result.analysis.historical_pattern_available is False
    assert result.analysis.historical_pattern_note == HISTORICAL_PATTERN_UNAVAILABLE_NOTE
    assert any("Stress level" in item for item in result.analysis.missing_information)
    assert any("Sleep duration" in item for item in result.analysis.missing_information)
    assert any("Screen time" in item for item in result.analysis.missing_information)
    assert any("Workload" in item for item in result.analysis.missing_information)


def test_high_stress_with_no_identifiable_factor_keeps_confidence_limited() -> None:
    output = GeminiReflectionOutput(
        emotional_indicators=["high strain"],
        reported_stress_indicators=["User reported feeling very stressed with stress level 9/10."],
        user_reported_facts=["User reported stress level 9/10 without naming a cause."],
        observed_lifestyle_indicators=[],
        possible_stress_factors=[],
        evidence=["User wrote: 'I feel very stressed today and cannot tell why.'"],
        missing_information=["No situational or lifestyle stressor was identified."],
        insufficient_evidence=False,
        explanation=(
            "User-reported facts: stress level 9/10 and feeling very stressed today, "
            "with 8 hours of sleep and low workload. No clear stress factor was identified."
        ),
    )
    orchestrator = _mocked_orchestrator(output)
    result = orchestrator.run(
        {
            "reflection": "I feel very stressed today and cannot tell why.",
            "stress_level": 9,
            "lifestyle": {"sleep_hours": 8, "screen_time_hours": 2, "workload": "low"},
        }
    )

    assert result.status == "complete"
    assert result.analysis is not None
    assert result.analysis.possible_stress_factors == []
    assert result.analysis.observation_scope == "multiple_observations_in_checkin"
    assert result.analysis.confidence == "limited"
    assert "without an identifiable" in (result.analysis.confidence_rationale or "").lower()


def test_late_night_screen_usage_extracts_multiple_observations_with_moderate_confidence() -> None:
    output = GeminiReflectionOutput(
        emotional_indicators=["drained", "restless"],
        reported_stress_indicators=["User reported feeling drained after late-night screen use."],
        user_reported_facts=["User scrolled on phone past midnight."],
        observed_lifestyle_indicators=[],
        possible_stress_factors=["Late-night screen exposure may co-occur with next-day fatigue."],
        evidence=[
            "User wrote: 'Scrolled on my phone past midnight and feel drained.'",
            "Reported screen_time_hours=9 and screen_usage_timing=late_night.",
        ],
        missing_information=["Sleep duration was not provided."],
        insufficient_evidence=False,
        explanation=(
            "User-reported facts: scrolled past midnight with 9 hours of screen time and "
            "feeling drained. Tentative interpretation: late-night screen exposure may relate "
            "to feeling drained, though one check-in cannot establish causation."
        ),
    )
    orchestrator = _mocked_orchestrator(output)
    result = orchestrator.run(
        {
            "reflection": "Scrolled on my phone past midnight and feel drained.",
            "lifestyle": {"screen_time_hours": 9, "screen_usage_timing": "late_night"},
        }
    )

    assert result.status == "complete"
    assert result.analysis is not None
    assert result.analysis.observation_scope == "multiple_observations_in_checkin"
    assert result.analysis.confidence == "moderate"
    assert any(
        "late-night" in item.lower()
        for item in result.analysis.observed_lifestyle_indicators
    )
    assert any(
        "elevated screen time" in item.lower()
        for item in result.analysis.observed_lifestyle_indicators
    )


def test_reduced_sleep_extracts_sleep_indicator_with_moderate_confidence() -> None:
    output = GeminiReflectionOutput(
        emotional_indicators=["overwhelmed", "fatigued"],
        reported_stress_indicators=["User reported feeling overwhelmed and stress level 7/10."],
        user_reported_facts=["User slept 4.5 hours."],
        observed_lifestyle_indicators=[],
        possible_stress_factors=["Reduced sleep duration may co-occur with heightened strain."],
        evidence=[
            "User wrote: 'Only slept 4.5 hours and felt overwhelmed at work.'",
            "Reported sleep_hours=4.5, stress_level=7.",
        ],
        missing_information=[],
        insufficient_evidence=False,
        explanation=(
            "User-reported facts: 4.5 hours of sleep, stress level 7/10, and feeling overwhelmed. "
            "Tentative interpretation: short sleep may relate to reduced stress tolerance."
        ),
    )
    orchestrator = _mocked_orchestrator(output)
    result = orchestrator.run(
        {
            "reflection": "Only slept 4.5 hours and felt overwhelmed at work.",
            "stress_level": 7,
            "lifestyle": {"sleep_hours": 4.5, "workload": "moderate"},
        }
    )

    assert result.status == "complete"
    assert result.analysis is not None
    assert result.analysis.observation_scope == "multiple_observations_in_checkin"
    assert result.analysis.confidence == "moderate"
    assert any(
        "reduced sleep duration" in item.lower()
        for item in result.analysis.observed_lifestyle_indicators
    )


@pytest.mark.parametrize(
    ("reflection", "stress_level"),
    [
        ("I feel completely calm and relaxed today, everything is steady.", 9),
        ("I feel overwhelmed, anxious, and exhausted by deadlines.", 2),
    ],
)
def test_contradictory_indicators_downgrade_confidence_to_limited(
    reflection: str,
    stress_level: int,
) -> None:
    output = GeminiReflectionOutput(
        emotional_indicators=["mixed signals"],
        reported_stress_indicators=[f"Reported stress level: {stress_level}/10."],
        user_reported_facts=[f"Stress level rated {stress_level}/10."],
        observed_lifestyle_indicators=[],
        possible_stress_factors=["Possible workload tension."],
        evidence=[f"User wrote: '{reflection}'", f"Reported stress_level={stress_level}."],
        missing_information=[],
        insufficient_evidence=False,
        explanation=(
            "User-reported facts show a contrast between the reflection text and numeric "
            "stress score within this single check-in."
        ),
    )
    sdk_client = MagicMock()
    sdk_client.models.generate_content.return_value = SimpleNamespace(parsed=output, text="{}")
    settings = _gemini_settings()
    client = GeminiClient(settings=settings, sdk_client=sdk_client)
    checkin = CheckInInput.model_validate(
        {
            "reflection": reflection,
            "stress_level": stress_level,
            "lifestyle": {"sleep_hours": 6.5, "workload": "moderate"},
        }
    )

    analysis = analyze_reflection_with_gemini(checkin, client=client, settings=settings)

    assert analysis.confidence == "limited"
    assert len(analysis.contradictory_signals) >= 1
    assert "contradictory" in (analysis.confidence_rationale or "").lower()


def test_insufficient_evidence_sets_insufficient_confidence_and_single_observation() -> None:
    output = GeminiReflectionOutput(
        emotional_indicators=[],
        reported_stress_indicators=[],
        user_reported_facts=["User wrote: 'Okay.'"],
        observed_lifestyle_indicators=[],
        possible_stress_factors=[],
        evidence=[],
        missing_information=["Reflection detail, stress level, and lifestyle context are missing."],
        insufficient_evidence=True,
        explanation="Evidence is insufficient in this brief note to identify stress indicators.",
    )
    orchestrator = _mocked_orchestrator(output)
    result = orchestrator.run({"reflection": "Okay."})

    assert result.status == "complete"
    assert result.analysis is not None
    assert result.analysis.insufficient_evidence is True
    assert result.analysis.confidence == "insufficient"
    assert result.analysis.observation_scope == "single_observation"
    assert result.analysis.historical_pattern_available is False


def test_unsupported_historical_and_causal_claims_are_rejected_by_safety() -> None:
    historical_claim_output = GeminiReflectionOutput(
        emotional_indicators=["tense"],
        reported_stress_indicators=["User reported feeling tense."],
        user_reported_facts=["User felt tense."],
        observed_lifestyle_indicators=[],
        possible_stress_factors=[
            "Your previous check-ins show a recurring pattern of work stress."
        ],
        evidence=["User wrote: 'Felt tense after work.'"],
        missing_information=[],
        insufficient_evidence=False,
        explanation="Across your past check-ins, work has consistently triggered stress.",
    )
    orchestrator = _mocked_orchestrator(historical_claim_output)
    res_hist = orchestrator.run(
        {"reflection": "Felt tense after work.", "lifestyle": {"workload": "high"}}
    )
    assert res_hist.status == "invalid_output"
    assert res_hist.output_valid is False
    assert res_hist.stored is False
    assert any("historical" in err.lower() for err in res_hist.output_errors)

    causal_claim_output = GeminiReflectionOutput(
        emotional_indicators=["tired"],
        reported_stress_indicators=["User reported feeling tired."],
        user_reported_facts=["User slept 5 hours."],
        observed_lifestyle_indicators=[],
        possible_stress_factors=["Short sleep directly caused your stress today."],
        evidence=["Reported sleep_hours=5."],
        missing_information=[],
        insufficient_evidence=False,
        explanation="Sleeping 5 hours is the direct cause of your stress.",
    )
    orchestrator_causal = _mocked_orchestrator(causal_claim_output)
    res_causal = orchestrator_causal.run(
        {"reflection": "Tired today.", "lifestyle": {"sleep_hours": 5}}
    )
    assert res_causal.status == "invalid_output"
    assert res_causal.output_valid is False
    assert res_causal.stored is False
    assert any("causal" in err.lower() for err in res_causal.output_errors)


def test_gemini_api_failure_remains_visible_without_silent_mock_substitution() -> None:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.side_effect = genai_errors.ServerError(
        500,
        {"error": {"code": 500, "status": "INTERNAL", "message": "Internal error"}},
    )
    settings = _gemini_settings(allow_mock_fallback=False)
    client = GeminiClient(settings=settings, sdk_client=sdk_client)
    orchestrator = TriggerLensOrchestrator(settings=settings, gemini_client=client)

    result = orchestrator.run(
        {
            "reflection": "Feeling overwhelmed after late-night screens.",
            "lifestyle": {"screen_usage_timing": "late_night"},
        }
    )

    assert result.status == "analysis_failed"
    assert result.analysis is None
    assert result.stored is False
    assert result.fallback_used is False
    assert result.analysis_source == "gemini"
    assert result.analysis_error is not None
    assert "500" in result.analysis_error


def test_reflection_analysis_rejects_invalid_confidence_and_true_historical_flag() -> None:
    with pytest.raises(ValidationError):
        ReflectionAnalysis(
            stress_signals=["Reported stress."],
            themes=["workload"],
            explanation="User reported stress.",
            safety_notes=["Safe."],
            disclaimer=DISCLAIMER,
            confidence="high",  # type: ignore[arg-type]
            is_mock=False,
            source="gemini",
        )

    with pytest.raises(ValidationError):
        ReflectionAnalysis(
            stress_signals=["Reported stress."],
            themes=["workload"],
            explanation="User reported stress.",
            safety_notes=["Safe."],
            disclaimer=DISCLAIMER,
            historical_pattern_available=True,  # type: ignore[arg-type]
            is_mock=False,
            source="gemini",
        )
