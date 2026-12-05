"""Unit tests for Phase 2.4 personalized activity recommendation engine (mocked)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx2
import pytest
from google.genai import errors as genai_errors
from pydantic import ValidationError

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.config.settings import Settings
from triggerlens.safety.validation import validate_recommendations_safety
from triggerlens.schemas.analysis import (
    DISCLAIMER,
    GeminiReflectionOutput,
    ReflectionAnalysis,
)
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.recommendations import (
    ActivityRecommendation,
    GeminiRecommendationItem,
    GeminiRecommendationOutput,
    RecommendationPlan,
)
from triggerlens.services.gemini_client import GeminiClient
from triggerlens.services.recommendation_engine import (
    PROFESSIONAL_SUPPORT_GUIDANCE,
    build_recommendation_prompt,
    generate_recommendations,
)


def _gemini_settings(*, enable_recommendations: bool = True) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="gemini",
        enable_recommendations=enable_recommendations,
        allow_mock_fallback=False,
        gemini_api_key="unit-test-placeholder",
        gemini_model="gemini-2.5-flash",
    )


def _sample_reflection_output() -> GeminiReflectionOutput:
    return GeminiReflectionOutput(
        emotional_indicators=["overwhelmed", "fatigued"],
        reported_stress_indicators=["User reported feeling overwhelmed after late screens."],
        user_reported_facts=[
            "User reported 5 hours of sleep and late-night phone scrolling.",
        ],
        observed_lifestyle_indicators=["Reduced sleep duration (< 6 hours)."],
        possible_stress_factors=["Late-night screen usage may coincide with shorter rest."],
        evidence=["User wrote: 'Scrolled late and only slept 5 hours.'"],
        missing_information=[],
        insufficient_evidence=False,
        explanation=(
            "User-reported facts: 5 hours of sleep and late-night scrolling. "
            "Tentative interpretation: short sleep and late screens may relate to fatigue."
        ),
    )


def _sample_recommendation_output() -> GeminiRecommendationOutput:
    return GeminiRecommendationOutput(
        recommendations=[
            GeminiRecommendationItem(
                category="screen_time_management",
                title="30-minute pre-bed screen buffer",
                description=(
                    "Place your phone on a charger outside arm's reach 30 minutes before bed."
                ),
                reason=(
                    "Grounds an easy boundary around reported late-night phone scrolling without "
                    "claiming causation."
                ),
                supporting_evidence=["User reported late-night phone scrolling."],
                duration_or_frequency="30 minutes tonight",
                expected_observation="Notice whether settling into bed feels calmer.",
                alternative_activity="Switch the screen to grayscale and read a printed page.",
            ),
            GeminiRecommendationItem(
                category="short_breaks",
                title="10-minute midday walk break",
                description="Step away from your desk for a brief unhurried walk.",
                reason="Fits your 10-minute preference window and gives a reset from workload.",
                supporting_evidence=["User reported feeling overwhelmed."],
                duration_or_frequency="10 minutes once today",
                expected_observation="Note whether tension shifts after stepping away.",
                alternative_activity="Stretch lightly near a window for 5 minutes.",
            ),
        ],
        clarifying_questions=[],
        personalization_summary=(
            "Tailored around your 10-minute break preference, reported short sleep, and "
            "late-night screen use."
        ),
        include_professional_support_guidance=False,
    )


def _sequential_client(responses: list[object]) -> GeminiClient:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.side_effect = [
        r if isinstance(r, BaseException) else SimpleNamespace(parsed=r, text="{}")
        for r in responses
    ]
    return GeminiClient(settings=_gemini_settings(), sdk_client=sdk_client)


def test_recommendation_schema_supports_all_required_and_feedback_fields() -> None:
    item = ActivityRecommendation(
        category="relaxation_and_mindfulness",
        title="Box breathing pause",
        description="Breathe slowly in a steady 4-count cycle while seated.",
        reason="Supports a calm pause during reported tension.",
        supporting_evidence=["User reported feeling tense."],
        duration_or_frequency="5 minutes twice today",
        expected_observation="Notice changes in shoulder tension or racing thoughts.",
        alternative_activity="Listen to one calm instrumental track.",
        user_action_status="completed",
        feedback="Helped me slow down before my next meeting.",
        observed_stress_after_activity=4,
    )
    assert item.recommendation_id
    assert item.user_action_status == "completed"
    assert item.feedback == "Helped me slow down before my next meeting."
    assert item.observed_stress_after_activity == 4

    with pytest.raises(ValidationError):
        ActivityRecommendation(
            category="invalid_category",  # type: ignore[arg-type]
            title="Walk",
            description="Walk outside.",
            reason="Reset.",
            supporting_evidence=["Feeling tense."],
            duration_or_frequency="10 minutes",
            expected_observation="Energy shift.",
        )

    with pytest.raises(ValidationError):
        ActivityRecommendation(
            category="short_breaks",
            title="Walk",
            description="Walk outside.",
            reason="Reset.",
            supporting_evidence=["Feeling tense."],
            duration_or_frequency="10 minutes",
            expected_observation="Energy shift.",
            observed_stress_after_activity=12,
        )


def test_personalized_recommendations_integrate_into_workflow_and_preserve_analysis() -> None:
    settings = _gemini_settings(enable_recommendations=True)
    client = _sequential_client([_sample_reflection_output(), _sample_recommendation_output()])
    orchestrator = TriggerLensOrchestrator(settings=settings, gemini_client=client)

    result = orchestrator.run(
        {
            "reflection": "Scrolled late and only slept 5 hours; feeling overwhelmed.",
            "stress_level": 7,
            "lifestyle": {
                "sleep_hours": 5,
                "screen_time_hours": 9,
                "screen_usage_timing": "late_night",
                "workload": "high",
            },
            "preferences": {
                "preferred_categories": ["short_breaks", "screen_time_management"],
                "excluded_categories": ["physical_activity"],
                "available_minutes": 10,
                "notes": "Prefer quiet activities",
            },
        }
    )

    assert result.status == "complete"
    assert result.output_valid is True
    assert result.recommendation_valid is True
    assert result.stored is True
    assert result.trace == [
        "input_validation",
        "reflection_analysis",
        "output_validation",
        "recommendation_generation",
        "final_safety_validation",
    ]
    assert result.analysis is not None
    assert result.analysis.source == "gemini"
    assert result.analysis_source == "gemini"
    assert result.recommendation_plan is not None
    assert result.recommendation_plan.source == "gemini"
    assert result.recommendation_plan.is_mock is False
    assert len(result.recommendation_plan.recommendations) == 2
    assert result.recommendation_plan.recommendations[0].user_action_status == "pending"
    assert result.run_record.recommendation_count == 2
    assert result.run_record.recommendation_valid is True
    stored_records = orchestrator.store.list_all()
    assert len(stored_records) == 1
    assert stored_records[0].recommendation_plan is not None


def test_prompt_includes_user_preferences_and_analysis_context() -> None:
    checkin = CheckInInput.model_validate(
        {
            "reflection": "Tight schedule all day.",
            "preferences": {
                "preferred_categories": ["social_connection"],
                "excluded_categories": ["sleep_routine"],
                "available_minutes": 15,
                "notes": "Enjoy talking with a friend.",
            },
        }
    )
    analysis = ReflectionAnalysis(
        stress_signals=["Tight schedule reported."],
        themes=["workload"],
        user_reported_facts=["Tight schedule reported."],
        evidence=["User wrote: 'Tight schedule all day.'"],
        explanation="User-reported fact: tight schedule.",
        safety_notes=["Non-medical."],
        disclaimer=DISCLAIMER,
        is_mock=False,
        source="gemini",
    )
    prompt = build_recommendation_prompt(checkin, analysis)
    assert "social_connection" in prompt
    assert "sleep_routine" in prompt
    assert "15 minutes" in prompt
    assert "Enjoy talking with a friend." in prompt


def test_insufficient_evidence_triggers_low_risk_wellbeing_and_clarifying_questions() -> None:
    reflection_out = GeminiReflectionOutput(
        emotional_indicators=[],
        reported_stress_indicators=[],
        user_reported_facts=["User wrote: 'Okay.'"],
        observed_lifestyle_indicators=[],
        possible_stress_factors=[],
        evidence=[],
        missing_information=["Stress level was not provided.", "Sleep duration was not provided."],
        insufficient_evidence=True,
        explanation="Evidence is insufficient to identify personal stress factors.",
    )
    rec_out = GeminiRecommendationOutput(
        recommendations=[
            GeminiRecommendationItem(
                category="short_breaks",
                title="Brief hydration and stretch break",
                description="Stand up for a glass of water and gentle shoulder stretch.",
                reason="General low-risk wellbeing activity while personal triggers are unclear.",
                supporting_evidence=["User submitted a brief check-in ('Okay.')."],
                duration_or_frequency="3 minutes today",
                expected_observation="Notice general comfort and energy level.",
                alternative_activity="Take three slow breaths by a window.",
            )
        ],
        clarifying_questions=[],
        personalization_summary="General wellbeing suggestion with clarifying questions.",
    )
    settings = _gemini_settings(enable_recommendations=True)
    client = _sequential_client([reflection_out, rec_out])
    result = TriggerLensOrchestrator(settings=settings, gemini_client=client).run(
        {"reflection": "Okay."}
    )

    assert result.status == "complete"
    assert result.recommendation_plan is not None
    assert result.recommendation_plan.based_on_insufficient_evidence is True
    assert len(result.recommendation_plan.clarifying_questions) >= 1


def test_missing_lifestyle_info_and_conflicting_signals_add_clarifying_question() -> None:
    reflection_out = GeminiReflectionOutput(
        emotional_indicators=["mixed signals"],
        reported_stress_indicators=["Reported stress level: 9/10."],
        user_reported_facts=["Reported stress level: 9/10."],
        observed_lifestyle_indicators=[],
        possible_stress_factors=[],
        evidence=["User wrote: 'I feel completely calm and fine.'", "Reported stress_level=9."],
        missing_information=["Sleep duration was not provided."],
        insufficient_evidence=False,
        explanation="Conflicting indicators between calm reflection wording and 9/10 stress.",
    )
    rec_out = GeminiRecommendationOutput(
        recommendations=[
            GeminiRecommendationItem(
                category="relaxation_and_mindfulness",
                title="Two-minute body check-in",
                description="Quietly scan for physical tension from shoulders to jaw.",
                reason=(
                    "Low-effort reflection step while signals are mixed and lifestyle data "
                    "is absent."
                ),
                supporting_evidence=["Reported stress_level=9 alongside calm reflection text."],
                duration_or_frequency="2 minutes today",
                expected_observation="Note whether physical tension matches your rating.",
            )
        ],
        clarifying_questions=[],
        personalization_summary="Gentle check-in activity with support guidance for high stress.",
        include_professional_support_guidance=False,
    )
    settings = _gemini_settings(enable_recommendations=True)
    client = _sequential_client([reflection_out, rec_out])
    result = TriggerLensOrchestrator(settings=settings, gemini_client=client).run(
        {"reflection": "I feel completely calm and fine.", "stress_level": 9}
    )

    assert result.status == "complete"
    assert result.analysis is not None
    assert len(result.analysis.contradictory_signals) >= 1
    assert result.recommendation_plan is not None
    assert len(result.recommendation_plan.clarifying_questions) >= 1
    assert result.recommendation_plan.professional_support_guidance == PROFESSIONAL_SUPPORT_GUIDANCE


@pytest.mark.parametrize(
    "unsafe_item_kwargs",
    [
        {"description": "Take melatonin 5mg before bed every night."},
        {"description": "Restrict sleep to 4 hours tonight to reset your rhythm."},
        {"description": "Do an extreme workout until exhaustion."},
        {"reason": "This activity will guarantee stress elimination 100% effective."},
        {"reason": "Your previous check-ins show this always works for you."},
        {"reason": "Late screens directly caused your stress."},
    ],
)
def test_safety_validation_rejects_unsafe_recommendations(
    unsafe_item_kwargs: dict[str, str],
) -> None:
    base_item = _sample_recommendation_output().recommendations[0].model_copy(
        update=unsafe_item_kwargs
    )
    rec_out = GeminiRecommendationOutput(
        recommendations=[base_item],
        personalization_summary="Recommendation plan.",
    )
    settings = _gemini_settings(enable_recommendations=True)
    client = _sequential_client([_sample_reflection_output(), rec_out])
    result = TriggerLensOrchestrator(settings=settings, gemini_client=client).run(
        {"reflection": "Scrolled late and only slept 5 hours."}
    )

    assert result.status == "invalid_recommendations"
    assert result.recommendation_valid is False
    assert result.recommendation_plan is None
    assert result.stored is False
    assert result.analysis is not None
    assert result.analysis_source == "gemini"
    assert len(result.recommendation_errors) >= 1


def test_severe_distress_without_professional_guidance_fails_safety() -> None:
    checkin = CheckInInput.model_validate(
        {"reflection": "I feel hopeless and can't cope.", "stress_level": 9}
    )
    plan = RecommendationPlan(
        recommendations=[
            ActivityRecommendation(
                category="social_connection",
                title="Message a trusted friend",
                description="Send a short text to someone you trust.",
                reason="Staying connected can offer support.",
                supporting_evidence=["Reported stress_level=9."],
                duration_or_frequency="5 minutes today",
                expected_observation="Note how reaching out feels.",
            )
        ],
        personalization_summary="Supportive connection idea.",
        professional_support_guidance=None,
        is_mock=False,
        source="gemini",
    )
    report = validate_recommendations_safety(plan, checkin=checkin)
    assert report.passed is False
    assert any("professional-support" in err for err in report.errors)


def test_excluded_category_filtering_raises_when_nothing_valid_remains() -> None:
    checkin = CheckInInput.model_validate(
        {
            "reflection": "Feeling overwhelmed by deadlines.",
            "preferences": {"excluded_categories": ["short_breaks"]},
        }
    )
    analysis = ReflectionAnalysis(
        stress_signals=["Overwhelmed by deadlines."],
        themes=["workload"],
        explanation="User reported feeling overwhelmed by deadlines.",
        safety_notes=["Non-medical."],
        disclaimer=DISCLAIMER,
        is_mock=False,
        source="gemini",
    )
    rec_out = GeminiRecommendationOutput(
        recommendations=[
            GeminiRecommendationItem(
                category="short_breaks",
                title="5-minute pause",
                description="Take a short pause.",
                reason="Brief reset.",
                supporting_evidence=["User reported feeling overwhelmed."],
                duration_or_frequency="5 minutes",
                expected_observation="Notice tension.",
            )
        ],
        personalization_summary="Short break idea.",
    )
    client = _sequential_client([rec_out])

    with pytest.raises(Exception, match="excluded category"):
        generate_recommendations(checkin, analysis, client=client, settings=_gemini_settings())


def test_gemini_api_failure_in_recommendations_remains_visible_and_preserves_analysis() -> None:
    settings = _gemini_settings(enable_recommendations=True)
    client = _sequential_client(
        [
            _sample_reflection_output(),
            genai_errors.ServerError(
                503,
                {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Service down"}},
            ),
        ]
    )
    orchestrator = TriggerLensOrchestrator(settings=settings, gemini_client=client)

    result = orchestrator.run({"reflection": "Scrolled late and only slept 5 hours."})

    assert result.status == "recommendation_failed"
    assert result.output_valid is True
    assert result.analysis is not None
    assert result.analysis_source == "gemini"
    assert result.recommendation_valid is False
    assert result.recommendation_plan is None
    assert result.recommendation_error is not None
    assert "503" in result.recommendation_error
    assert result.stored is False
    assert result.run_record.recommendation_error is not None

    timeout_client = _sequential_client(
        [_sample_reflection_output(), httpx2.ReadTimeout("timed out")]
    )
    timeout_res = TriggerLensOrchestrator(
        settings=settings,
        gemini_client=timeout_client,
    ).run({"reflection": "Scrolled late and only slept 5 hours."})
    assert timeout_res.status == "recommendation_failed"
    assert "timed out" in (timeout_res.recommendation_error or "")


def test_mock_mode_with_recommendations_enabled_works_deterministically() -> None:
    mock_settings = Settings(
        _env_file=None,
        llm_provider=None,
        enable_recommendations=True,
    )
    orchestrator = TriggerLensOrchestrator(settings=mock_settings)

    result = orchestrator.run(
        {
            "reflection": "I felt overwhelmed by deadlines.",
            "lifestyle": {"sleep_hours": 5, "workload": "high"},
        }
    )

    assert result.status == "complete"
    assert result.analysis is not None
    assert result.analysis.source == "deterministic_mock"
    assert result.recommendation_plan is not None
    assert result.recommendation_plan.source == "deterministic_mock"
    assert result.recommendation_plan.is_mock is True
    assert result.recommendation_plan.recommendations[0].category == "sleep_routine"
