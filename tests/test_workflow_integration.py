"""End-to-end integration tests for Phase 2.5 complete LangGraph workflow."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from google.genai import errors as genai_errors

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.config.settings import Settings
from triggerlens.graph.nodes import (
    final_safety_validation,
    recommendation_generation,
    reflection_analysis,
)
from triggerlens.graph.state import initial_state
from triggerlens.graph.workflow import make_output_router
from triggerlens.schemas.analysis import GeminiReflectionOutput
from triggerlens.schemas.recommendations import (
    GeminiRecommendationItem,
    GeminiRecommendationOutput,
)
from triggerlens.services.gemini_client import GeminiClient


def _settings(*, provider: str | None = "gemini", enable_recommendations: bool = True) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider=provider,
        enable_recommendations=enable_recommendations,
        allow_mock_fallback=False,
        gemini_api_key="unit-test-placeholder",
        gemini_model="gemini-2.5-flash",
    )


def _reflection_output(*, insufficient: bool = False, explanation: str | None = None):
    return GeminiReflectionOutput(
        emotional_indicators=[] if insufficient else ["overwhelmed"],
        reported_stress_indicators=[]
        if insufficient
        else ["User reported feeling overwhelmed after short sleep."],
        user_reported_facts=["User wrote a check-in."],
        observed_lifestyle_indicators=[],
        possible_stress_factors=[] if insufficient else ["Short sleep may co-occur with strain."],
        evidence=[] if insufficient else ["User wrote: 'Slept 5 hours and felt overwhelmed.'"],
        missing_information=["Sleep duration was not provided."] if insufficient else [],
        insufficient_evidence=insufficient,
        explanation=explanation
        or (
            "Insufficient evidence in this check-in."
            if insufficient
            else "User-reported facts: 5 hours of sleep and feeling overwhelmed."
        ),
    )


def _recommendation_output(*, title: str = "20-minute evening wind-down"):
    return GeminiRecommendationOutput(
        recommendations=[
            GeminiRecommendationItem(
                category="sleep_routine",
                title=title,
                description="Dim screens and step away from tasks 20 minutes before bed.",
                reason="Supports a steadier evening transition given reported short sleep.",
                supporting_evidence=["Reported sleep duration: 5 hours."],
                duration_or_frequency="20 minutes tonight",
                expected_observation="Note how rested you feel tomorrow morning.",
                alternative_activity="Listen to calm audio for 10 minutes.",
            )
        ],
        clarifying_questions=[],
        personalization_summary="Tailored to short sleep and evening routine.",
    )


def _client_with_responses(responses: list[object]) -> tuple[GeminiClient, MagicMock]:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.side_effect = [
        r if isinstance(r, BaseException) else SimpleNamespace(parsed=r, text="{}")
        for r in responses
    ]
    return GeminiClient(settings=_settings(), sdk_client=sdk_client), sdk_client


def test_complete_phase_2_5_workflow_runs_all_five_nodes_with_execution_trace() -> None:
    client, _ = _client_with_responses([_reflection_output(), _recommendation_output()])
    orchestrator = TriggerLensOrchestrator(settings=_settings(), gemini_client=client)

    result = orchestrator.run(
        {
            "reflection": "Slept 5 hours and felt overwhelmed.",
            "stress_level": 7,
            "lifestyle": {"sleep_hours": 5, "workload": "high"},
        }
    )

    assert result.status == "complete"
    assert result.output_valid is True
    assert result.recommendation_valid is True
    assert result.stored is True
    assert result.error_metadata is None
    assert result.analysis_source == "gemini"
    assert result.fallback_used is False
    assert result.trace == [
        "input_validation",
        "reflection_analysis",
        "output_validation",
        "recommendation_generation",
        "final_safety_validation",
    ]
    assert [entry.node for entry in result.execution_trace] == result.trace
    assert all(entry.outcome == "succeeded" for entry in result.execution_trace)
    assert result.run_record.execution_trace == result.execution_trace
    assert result.run_record.run_id == result.run_id


def test_invalid_input_short_circuits_and_records_error_metadata() -> None:
    client, sdk_client = _client_with_responses([])
    orchestrator = TriggerLensOrchestrator(settings=_settings(), gemini_client=client)

    result = orchestrator.run({"reflection": "   "})

    assert result.status == "invalid_input"
    assert result.trace == ["input_validation"]
    assert result.stored is False
    assert result.error_metadata is not None
    assert result.error_metadata.failed_node == "input_validation"
    assert result.error_metadata.error_type == "ValidationError"
    assert result.execution_trace[0].outcome == "failed"
    sdk_client.models.generate_content.assert_not_called()


def test_gemini_failure_short_circuits_before_recommendations() -> None:
    client, sdk_client = _client_with_responses(
        [
            genai_errors.ServerError(
                503,
                {"error": {"code": 503, "status": "UNAVAILABLE", "message": "API down"}},
            )
        ]
    )
    orchestrator = TriggerLensOrchestrator(settings=_settings(), gemini_client=client)

    result = orchestrator.run({"reflection": "Overwhelmed with deadlines."})

    assert result.status == "analysis_failed"
    assert result.trace == ["input_validation", "reflection_analysis"]
    assert result.output_valid is False
    assert result.recommendation_plan is None
    assert result.stored is False
    assert result.error_metadata is not None
    assert result.error_metadata.failed_node == "reflection_analysis"
    assert result.error_metadata.error_type == "GeminiAPIError"
    assert sdk_client.models.generate_content.call_count == 1


def test_unsafe_analysis_output_blocks_recommendation_generation() -> None:
    unsafe_analysis = _reflection_output(
        explanation="This pattern indicates a clinical anxiety disorder diagnosis."
    )
    client, sdk_client = _client_with_responses([unsafe_analysis, _recommendation_output()])
    orchestrator = TriggerLensOrchestrator(settings=_settings(), gemini_client=client)

    result = orchestrator.run({"reflection": "Feeling tense today."})

    assert result.status == "invalid_output"
    assert result.trace == ["input_validation", "reflection_analysis", "output_validation"]
    assert result.recommendation_plan is None
    assert result.stored is False
    assert result.error_metadata is not None
    assert result.error_metadata.failed_node == "output_validation"
    assert result.error_metadata.error_type == "SafetyValidationError"
    assert sdk_client.models.generate_content.call_count == 1


def test_insufficient_evidence_routes_distinctly_and_completes_safely() -> None:
    router = make_output_router(enable_recommendations=True)
    assert (
        router({"output_valid": True, "analysis": {"insufficient_evidence": True}})
        == "insufficient_evidence"
    )
    assert (
        router({"output_valid": True, "analysis": {"insufficient_evidence": False}})
        == "sufficient_evidence"
    )
    assert router({"output_valid": False, "analysis": {}}) == "unsafe_or_invalid"

    client, _ = _client_with_responses(
        [_reflection_output(insufficient=True), _recommendation_output()]
    )
    orchestrator = TriggerLensOrchestrator(settings=_settings(), gemini_client=client)
    result = orchestrator.run({"reflection": "Okay."})

    assert result.status == "complete"
    assert result.analysis is not None
    assert result.analysis.insufficient_evidence is True
    assert result.recommendation_plan is not None
    assert result.recommendation_plan.based_on_insufficient_evidence is True
    assert len(result.recommendation_plan.clarifying_questions) >= 1


def test_recommendation_failure_preserves_analysis_and_blocks_completion() -> None:
    client, _ = _client_with_responses(
        [
            _reflection_output(),
            genai_errors.ServerError(
                502,
                {"error": {"code": 502, "status": "BAD_GATEWAY", "message": "Gateway error"}},
            ),
        ]
    )
    orchestrator = TriggerLensOrchestrator(settings=_settings(), gemini_client=client)

    result = orchestrator.run(
        {"reflection": "Slept 5 hours and felt overwhelmed.", "lifestyle": {"sleep_hours": 5}}
    )

    assert result.status == "recommendation_failed"
    assert result.output_valid is True
    assert result.analysis is not None
    assert result.analysis_source == "gemini"
    assert result.recommendation_valid is False
    assert result.recommendation_plan is None
    assert result.stored is False
    assert result.error_metadata is not None
    assert result.error_metadata.failed_node == "recommendation_generation"
    assert result.trace == [
        "input_validation",
        "reflection_analysis",
        "output_validation",
        "recommendation_generation",
    ]


def test_final_safety_validation_blocks_completion_when_earlier_step_failed() -> None:
    state = initial_state({"reflection": "Tired today."})
    state["output_valid"] = False
    state["analysis_error"] = "Upstream API failure"
    result = final_safety_validation(state)

    assert result["status"] == "invalid_recommendations"
    assert result["recommendation_valid"] is False
    assert result["recommendation_plan"] is None
    assert result["error_metadata"]["failed_node"] == "final_safety_validation"


def test_node_retries_and_duplicate_run_ids_do_not_duplicate_calls_or_storage() -> None:
    client, sdk_client = _client_with_responses([_reflection_output(), _recommendation_output()])
    settings = _settings()
    orchestrator = TriggerLensOrchestrator(settings=settings, gemini_client=client)

    first = orchestrator.run(
        {"reflection": "Slept 5 hours and felt overwhelmed.", "lifestyle": {"sleep_hours": 5}},
        run_id="run-123",
    )
    assert first.stored is True
    assert len(orchestrator.store.list_all()) == 1
    assert sdk_client.models.generate_content.call_count == 2

    # Retrying with the same run_id does not store a duplicate check-in.
    client_retry, _ = _client_with_responses([_reflection_output(), _recommendation_output()])
    orchestrator_retry = TriggerLensOrchestrator(
        store=orchestrator.store,
        settings=settings,
        gemini_client=client_retry,
    )
    orchestrator_retry.run(
        {"reflection": "Slept 5 hours and felt overwhelmed.", "lifestyle": {"sleep_hours": 5}},
        run_id="run-123",
    )
    assert len(orchestrator.store.list_all()) == 1

    # Retrying reflection_analysis or recommendation_generation nodes on populated state
    # does not trigger duplicate Gemini calls.
    populated_state = initial_state({"reflection": "Slept 5 hours."})
    populated_state["validated_input"] = {"reflection": "Slept 5 hours."}
    populated_state["analysis"] = first.analysis.model_dump()  # type: ignore[union-attr]
    populated_state["analysis_source"] = "gemini"
    populated_state["output_valid"] = True
    populated_state["recommendation_plan"] = (
        first.recommendation_plan.model_dump()  # type: ignore[union-attr]
    )
    populated_state["status"] = "complete"

    retried_analysis = reflection_analysis(
        populated_state,
        settings=settings,
        gemini_client=client,
    )
    retried_recs = recommendation_generation(
        populated_state,
        settings=settings,
        gemini_client=client,
    )
    assert retried_analysis["execution_trace"][-1]["retried"] is True
    assert retried_recs["execution_trace"][-1]["retried"] is True
    assert sdk_client.models.generate_content.call_count == 2


def test_mock_mode_compatibility_with_and_without_recommendations() -> None:
    payload = {
        "reflection": "I felt overwhelmed by deadlines.",
        "lifestyle": {"sleep_hours": 5, "workload": "high"},
    }

    phase1_like = TriggerLensOrchestrator(
        settings=_settings(provider=None, enable_recommendations=False)
    ).run(payload)
    assert phase1_like.status == "complete"
    assert phase1_like.trace == ["input_validation", "reflection_analysis", "output_validation"]
    assert phase1_like.recommendation_plan is None

    full_mock = TriggerLensOrchestrator(
        settings=_settings(provider=None, enable_recommendations=True)
    ).run(payload)
    assert full_mock.status == "complete"
    assert full_mock.trace == [
        "input_validation",
        "reflection_analysis",
        "output_validation",
        "recommendation_generation",
        "final_safety_validation",
    ]
    assert full_mock.analysis is not None
    assert full_mock.analysis.is_mock is True
    assert full_mock.recommendation_plan is not None
    assert full_mock.recommendation_plan.is_mock is True
