"""Tests for Phase 3.3 user-scoped historical memory retrieval and workflow integration."""

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.config.settings import Settings
from triggerlens.graph.nodes import historical_memory_retrieval
from triggerlens.graph.state import initial_state
from triggerlens.graph.workflow import build_checkin_graph
from triggerlens.memory.prompt_context import format_historical_context_for_prompt
from triggerlens.memory.retrieval import HistoricalMemoryRetriever
from triggerlens.schemas.analysis import GeminiReflectionOutput, ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.recommendations import (
    ActivityRecommendation,
    GeminiRecommendationItem,
    GeminiRecommendationOutput,
    RecommendationPlan,
)
from triggerlens.schemas.storage import (
    CheckInRecord,
    DataProvenance,
    RecommendationFeedback,
    RecommendationRecord,
    ReflectionAnalysisRecord,
)
from triggerlens.services.gemini_reflection_analysis import (
    analyze_reflection_with_gemini,
    build_reflection_prompt,
)
from triggerlens.services.recommendation_engine import (
    build_recommendation_prompt,
    generate_recommendations,
)
from triggerlens.services.reflection_analysis import analyze_reflection
from triggerlens.storage import InMemoryCheckInStore, InMemoryRecommendationRepository
from triggerlens.storage.errors import StorageError


def _make_record(
    *,
    user_id: str = "user-1",
    checkin_id: str = "chk-1",
    run_id: str | None = None,
    created_at: datetime,
    reflection: str = "I felt tense after late work.",
    stress_level: int | None = 7,
    sleep_hours: float | None = 6.0,
    screen_time_hours: float | None = 9.0,
    screen_usage_timing: str | None = "late night before sleep",
    workload: str | None = "high",
    include_recommendation: bool = False,
    feedback: list[RecommendationFeedback] | None = None,
) -> CheckInRecord:
    checkin = CheckInInput.model_validate(
        {
            "reflection": reflection,
            "stress_level": stress_level,
            "lifestyle": {
                "sleep_hours": sleep_hours,
                "screen_time_hours": screen_time_hours,
                "screen_usage_timing": screen_usage_timing,
                "workload": workload,
            },
        }
    )
    analysis: ReflectionAnalysis = analyze_reflection(checkin)
    provenance = DataProvenance(
        source=analysis.source,
        is_mock=analysis.is_mock,
        run_id=run_id,
    )
    analysis_record = ReflectionAnalysisRecord(
        checkin_id=checkin_id,
        user_id=user_id,
        created_at=created_at,
        analysis=analysis,
        provenance=provenance,
    )
    rec_record = None
    if include_recommendation:
        plan = RecommendationPlan(
            recommendations=[
                ActivityRecommendation(
                    recommendation_id=f"rec-{checkin_id}",
                    category="screen_time_management",
                    title="Set a 30-minute pre-sleep screen buffer",
                    description="Pause phone and laptop use 30 minutes before bed.",
                    reason="Late-night screen use and high stress were reported together.",
                    supporting_evidence=["Screen timing: late night before sleep"],
                    duration_or_frequency="30 minutes tonight",
                    expected_observation="Notice whether settling into sleep feels easier.",
                )
            ],
            personalization_summary="Grounded in reported late-night screen timing and stress.",
            source="deterministic_mock",
            is_mock=True,
        )
        rec_record = RecommendationRecord(
            record_id=f"rec-rec-{checkin_id}",
            checkin_id=checkin_id,
            user_id=user_id,
            created_at=created_at,
            plan=plan,
            provenance=provenance,
        )
    return CheckInRecord(
        checkin_id=checkin_id,
        user_id=user_id,
        run_id=run_id,
        created_at=created_at,
        checkin=checkin,
        stress_level=stress_level,
        analysis_record=analysis_record,
        recommendation_record=rec_record,
        feedback=feedback or [],
        provenance=provenance,
    )


class _CapturingGeminiClient:
    """Deterministic fake Gemini client capturing prompts and returning typed schemas."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.system_instructions: list[str | None] = []

    def generate_structured(
        self,
        prompt: str,
        response_schema,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ):
        del temperature
        self.prompts.append(prompt)
        self.system_instructions.append(system_instruction)
        if response_schema is GeminiRecommendationOutput:
            return GeminiRecommendationOutput(
                recommendations=[
                    GeminiRecommendationItem(
                        category="sleep_routine",
                        title="Keep a consistent lights-out cue",
                        description="Dim screens and step away from work 30 minutes before bed.",
                        reason="You reported 6.0 hours of sleep and late-night screen use.",
                        supporting_evidence=[
                            "User stress level: 7/10",
                            "Sleep duration: 6.0 hours",
                        ],
                        duration_or_frequency="30 minutes tonight",
                        expected_observation="Track how rested you feel the next morning.",
                    )
                ],
                personalization_summary=(
                    "Recommendations grounded in current check-in stress and sleep details."
                ),
            )

        return GeminiReflectionOutput(
            emotional_indicators=["tense", "tired"],
            reported_stress_indicators=["Tension after late work"],
            user_reported_facts=[
                "Stress level reported at 7/10",
                "Reflection describes feeling tense after late work",
            ],
            observed_lifestyle_indicators=[
                "Sleep duration: 6.0 hours",
                "Screen timing: late night before sleep",
            ],
            possible_stress_factors=["Late-night screen exposure", "High workload"],
            evidence=[
                "User reflection mentions late work tension",
                "Reported 6.0 hours of sleep",
            ],
            missing_information=[],
            insufficient_evidence=False,
            explanation=(
                "Current check-in notes elevated tension alongside reduced sleep "
                "and late-night screen exposure."
            ),
        )


def test_new_user_zero_history_retrieval() -> None:
    store = InMemoryCheckInStore()
    retriever = HistoricalMemoryRetriever(checkin_repository=store)
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)

    context = retriever.retrieve_context(user_id="new-user", now=now)
    assert context.user_id == "new-user"
    assert context.history_status == "NEW_USER"
    assert context.total_checkins == 0
    assert context.previous_checkins == []
    assert context.previous_stress_levels == []
    assert context.lifestyle_observations == []
    assert context.previous_recommendations == []
    assert context.recommendation_feedback == []
    assert context.availability.implemented is True
    assert context.availability.context_available is False
    assert "NEW_USER" in context.availability.note
    assert format_historical_context_for_prompt(context) == ""


def test_single_and_multiple_checkins_classify_history_and_sort_chronologically() -> None:
    store = InMemoryCheckInStore()
    retriever = HistoricalMemoryRetriever(checkin_repository=store)
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)

    store.save_record(
        _make_record(user_id="u-single", checkin_id="c1", created_at=now - timedelta(days=2))
    )
    single_ctx = retriever.retrieve_context(user_id="u-single", now=now)
    assert single_ctx.history_status == "BUILDING_HISTORY"
    assert single_ctx.total_checkins == 1
    assert single_ctx.availability.context_available is True

    # Save out of chronological order for u-multi (7+ check-ins => ESTABLISHED_HISTORY).
    offsets = [12, 2, 10, 5, 18, 7, 15]
    for idx, day_offset in enumerate(offsets, start=1):
        store.save_record(
            _make_record(
                user_id="u-multi",
                checkin_id=f"c-{day_offset}d",
                run_id=f"r-{idx}",
                created_at=now - timedelta(days=day_offset),
                stress_level=idx if idx <= 10 else 4,
            )
        )

    multi_ctx = retriever.retrieve_context(user_id="u-multi", now=now)
    assert multi_ctx.history_status == "ESTABLISHED_HISTORY"
    assert multi_ctx.total_checkins == 7
    expected_ids = ["c-18d", "c-15d", "c-12d", "c-10d", "c-7d", "c-5d", "c-2d"]
    assert [item.checkin_id for item in multi_ctx.previous_checkins] == expected_ids
    assert [item.checkin_id for item in multi_ctx.previous_stress_levels] == expected_ids


def test_date_window_filtering_and_retrieval_limit_truncation() -> None:
    store = InMemoryCheckInStore()
    retriever = HistoricalMemoryRetriever(checkin_repository=store)
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)

    for day_offset in (100, 45, 15, 3, 1):
        store.save_record(
            _make_record(
                user_id="u-win",
                checkin_id=f"c-{day_offset}d",
                run_id=f"r-{day_offset}",
                created_at=now - timedelta(days=day_offset),
            )
        )

    ctx_7 = retriever.retrieve_context(user_id="u-win", window_days=7, now=now)
    assert ctx_7.total_checkins == 2
    assert [c.checkin_id for c in ctx_7.previous_checkins] == ["c-3d", "c-1d"]

    ctx_30 = retriever.retrieve_context(user_id="u-win", window_days=30, now=now)
    assert ctx_30.total_checkins == 3
    assert [c.checkin_id for c in ctx_30.previous_checkins] == ["c-15d", "c-3d", "c-1d"]

    ctx_90_limited = retriever.retrieve_context(user_id="u-win", window_days=90, limit=2, now=now)
    assert ctx_90_limited.total_checkins == 4
    assert ctx_90_limited.availability.truncated is True
    assert ctx_90_limited.availability.retrieval_limit == 2
    assert [c.checkin_id for c in ctx_90_limited.previous_checkins] == ["c-3d", "c-1d"]

    with pytest.raises(ValueError):
        retriever.retrieve_context(user_id="u-win", window_days=14, now=now)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        retriever.retrieve_context(user_id="u-win", limit=0, now=now)


def test_cross_user_isolation_and_defensive_filtering() -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    record_a = _make_record(
        user_id="user-a",
        checkin_id="chk-a",
        created_at=now - timedelta(days=1),
    )
    record_b = _make_record(
        user_id="user-b",
        checkin_id="chk-b",
        created_at=now - timedelta(days=1),
        reflection="USER_B_PRIVATE_REFLECTION",
        include_recommendation=True,
    )

    # Even if a faulty repository returned both users' records, retriever drops non-matching users.
    leaky_checkin_repo = MagicMock()
    leaky_checkin_repo.list_by_date_range.return_value = [record_a, record_b]
    retriever = HistoricalMemoryRetriever(checkin_repository=leaky_checkin_repo)

    ctx_a = retriever.retrieve_context(user_id="user-a", now=now)
    assert ctx_a.user_id == "user-a"
    assert ctx_a.total_checkins == 1
    assert [item.checkin_id for item in ctx_a.previous_checkins] == ["chk-a"]
    assert ctx_a.previous_recommendations == []


def test_missing_recommendations_and_feedback_deduplication() -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    store = InMemoryCheckInStore()
    rec_repo = InMemoryRecommendationRepository()
    retriever = HistoricalMemoryRetriever(
        checkin_repository=store,
        recommendation_repository=rec_repo,
    )

    fb1 = RecommendationFeedback(
        feedback_id="fb-1",
        recommendation_id="rec-chk-2",
        checkin_id="chk-2",
        user_id="u-rec",
        user_action_status="completed",
        observed_stress_after_activity=4,
        recorded_at=now - timedelta(days=1),
    )
    r1 = _make_record(
        user_id="u-rec",
        checkin_id="chk-1",
        run_id="r-1",
        created_at=now - timedelta(days=4),
        include_recommendation=False,
    )
    r2 = _make_record(
        user_id="u-rec",
        checkin_id="chk-2",
        run_id="r-2",
        created_at=now - timedelta(days=2),
        include_recommendation=True,
        feedback=[fb1],
    )
    store.save_record(r1)
    store.save_record(r2)
    assert r2.recommendation_record is not None
    rec_repo.save_recommendation_record(r2.recommendation_record)
    rec_repo.record_feedback(fb1)

    ctx = retriever.retrieve_context(user_id="u-rec", now=now)
    assert len(ctx.previous_recommendations) == 1
    assert ctx.previous_recommendations[0].checkin_id == "chk-2"
    assert len(ctx.recommendation_feedback) == 1
    assert ctx.recommendation_feedback[0].feedback_id == "fb-1"


def test_repository_failure_surfaces_storage_failed_in_graph_and_orchestrator() -> None:
    failing_repo = MagicMock()
    failing_repo.list_by_date_range.side_effect = StorageError("RTDB read timeout")
    retriever = HistoricalMemoryRetriever(checkin_repository=failing_repo)
    client = _CapturingGeminiClient()

    graph = build_checkin_graph(
        settings=Settings(llm_provider="gemini", gemini_api_key="test-key"),
        gemini_client=client,
        enable_recommendations=True,
        enable_historical_memory=True,
        memory_retriever=retriever,
    )
    final_state = graph.invoke(
        initial_state(
            {"reflection": "Feeling stretched before the release.", "stress_level": 7},
            user_id="user-err",
        )
    )
    assert final_state["status"] == "storage_failed"
    assert final_state["trace"] == ["input_validation", "historical_memory_retrieval"]
    assert final_state["error_metadata"]["failed_node"] == "historical_memory_retrieval"
    assert "RTDB read timeout" in final_state["memory_error"]
    assert client.prompts == []

    # Orchestrator also exposes storage_failed cleanly if retriever fails mid-workflow.
    orchestrator = TriggerLensOrchestrator(
        store=InMemoryCheckInStore(),
        settings=Settings(llm_provider="gemini", gemini_api_key="test-key"),
        gemini_client=client,
        enable_recommendations=True,
        enable_historical_memory=True,
        memory_retriever=retriever,
    )
    result = orchestrator.run(
        {"reflection": "Feeling stretched before the release.", "stress_level": 7},
        user_id="user-err",
    )
    assert result.status == "storage_failed"
    assert result.stored is False
    assert result.storage_error is not None
    assert "RTDB read timeout" in result.storage_error
    assert result.run_record.error_metadata is not None
    assert result.run_record.error_metadata.failed_node == "historical_memory_retrieval"


def test_prompts_bound_context_and_never_include_raw_historical_reflection() -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    store = InMemoryCheckInStore()
    secret_raw_text = "SECRET_RAW_REFLECTION_TEXT_DO_NOT_LEAK"
    for idx in range(1, 5):
        store.save_record(
            _make_record(
                user_id="u-prompt",
                checkin_id=f"chk-{idx}",
                run_id=f"r-{idx}",
                created_at=now - timedelta(days=5 - idx),
                reflection=f"{secret_raw_text} #{idx}",
                stress_level=4 + idx,
                include_recommendation=(idx == 4),
                feedback=(
                    [
                        RecommendationFeedback(
                            feedback_id="fb-4",
                            recommendation_id="rec-chk-4",
                            checkin_id="chk-4",
                            user_id="u-prompt",
                            user_action_status="completed",
                            observed_stress_after_activity=5,
                            recorded_at=now - timedelta(hours=12),
                        )
                    ]
                    if idx == 4
                    else None
                ),
            )
        )

    retriever = HistoricalMemoryRetriever(checkin_repository=store)
    context = retriever.retrieve_context(user_id="u-prompt", now=now)
    checkin = CheckInInput.model_validate(
        {"reflection": "Current reflection about tight deadlines.", "stress_level": 7}
    )

    reflection_prompt = build_reflection_prompt(
        checkin,
        historical_context=context,
        history_max_items=2,
    )
    assert "<historical_context_data>" in reflection_prompt
    assert "</historical_context_data>" in reflection_prompt
    assert secret_raw_text not in reflection_prompt
    # Bounded to the most recent 2 check-ins inside previous_checkins.
    assert reflection_prompt.count("- date=") == 2

    client = _CapturingGeminiClient()
    settings = Settings(
        llm_provider="gemini",
        gemini_api_key="test-key",
        history_prompt_max_items=2,
    )
    analysis = analyze_reflection_with_gemini(
        checkin,
        client=client,
        settings=settings,
        historical_context=context,
    )
    rec_prompt = build_recommendation_prompt(
        checkin,
        analysis,
        historical_context=context,
        history_max_items=2,
    )
    assert "<historical_context_data>" in rec_prompt
    assert "previous_recommendations:" in rec_prompt
    assert "recommendation_feedback:" in rec_prompt
    assert secret_raw_text not in rec_prompt

    generate_recommendations(
        checkin,
        analysis,
        client=client,
        settings=settings,
        historical_context=context,
    )
    assert len(client.prompts) == 2
    assert "<historical_context_data>" in client.prompts[0]
    assert "<historical_context_data>" in client.prompts[1]


def test_full_six_node_workflow_orchestrator_and_retry_idempotency() -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    store = InMemoryCheckInStore()
    rec_repo = InMemoryRecommendationRepository()
    store.save_record(
        _make_record(
            user_id="u-flow",
            checkin_id="prior-1",
            run_id="prior-run-1",
            created_at=now - timedelta(days=2),
            reflection="Prior private reflection text",
            stress_level=6,
            include_recommendation=True,
        )
    )
    prior_rec = store.get_by_id(user_id="u-flow", checkin_id="prior-1")
    assert prior_rec is not None and prior_rec.recommendation_record is not None
    rec_repo.save_recommendation_record(prior_rec.recommendation_record)

    client = _CapturingGeminiClient()
    settings = Settings(
        llm_provider="gemini",
        gemini_api_key="test-key",
        enable_recommendations=True,
        enable_historical_memory=True,
        history_prompt_max_items=3,
    )
    orchestrator = TriggerLensOrchestrator(
        store=store,
        recommendation_repository=rec_repo,
        settings=settings,
        gemini_client=client,
    )
    result = orchestrator.run(
        {
            "reflection": "Feeling tense after late work.",
            "stress_level": 7,
            "lifestyle": {
                "sleep_hours": 6.0,
                "screen_time_hours": 9.0,
                "screen_usage_timing": "late night before sleep",
                "workload": "high",
            },
        },
        user_id="u-flow",
        run_id="run-phase33",
    )

    assert result.status == "complete"
    assert result.stored is True
    assert result.trace == [
        "input_validation",
        "historical_memory_retrieval",
        "reflection_analysis",
        "output_validation",
        "recommendation_generation",
        "final_safety_validation",
    ]
    assert result.historical_context is not None
    assert result.historical_context.history_status == "BUILDING_HISTORY"
    assert result.historical_context.total_checkins == 1
    assert result.historical_context_used is True
    assert result.run_record.historical_context_used is True
    assert "Prior private reflection text" not in client.prompts[0]
    assert "<historical_context_data>" in client.prompts[0]
    assert "<historical_context_data>" in client.prompts[1]

    # Retry guard skips redundant repository query when historical_context is already retrieved.
    mock_retriever = MagicMock()
    retried_state = initial_state({"reflection": "Still tired."}, user_id="u-flow")
    retried_state["validated_input"] = {"reflection": "Still tired."}
    retried_state["historical_context"] = result.historical_context.model_dump()
    retried_state["status"] = "memory_retrieved"
    retry_update = historical_memory_retrieval(retried_state, memory_retriever=mock_retriever)
    mock_retriever.retrieve_context.assert_not_called()
    assert retry_update["status"] == "memory_retrieved"
    assert retry_update["execution_trace"][-1]["retried"] is True
    assert retry_update["execution_trace"][-1]["outcome"] == "skipped"

    # Default settings preserve non-memory graph trace compatibility.
    default_settings = Settings(llm_provider="mock", enable_recommendations=False)
    assert default_settings.enable_historical_memory is False
    compat_result = TriggerLensOrchestrator(
        store=InMemoryCheckInStore(),
        settings=default_settings,
    ).run({"reflection": "Quick check-in with no history node.", "stress_level": 4})
    assert compat_result.status == "complete"
    assert compat_result.trace == [
        "input_validation",
        "reflection_analysis",
        "output_validation",
    ]
    assert compat_result.historical_context is None
    assert compat_result.historical_context_used is False
