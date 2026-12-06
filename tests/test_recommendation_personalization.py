"""Tests for Phase 3.5 recommendation personalization, ranking, and feedback loop."""

import copy
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.config.settings import Settings
from triggerlens.memory.prompt_context import format_recommendation_personalization_for_prompt
from triggerlens.memory.retrieval import HistoricalMemoryRetriever
from triggerlens.safety.validation import validate_recommendations_safety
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
from triggerlens.services.recommendation_engine import (
    build_recommendation_prompt,
    generate_mock_recommendations,
    generate_recommendations,
)
from triggerlens.services.recommendation_personalization import (
    build_recommendation_history_profile,
    personalize_and_rank_recommendations,
)
from triggerlens.services.reflection_analysis import analyze_reflection
from triggerlens.storage import (
    FirebaseCheckInRepository,
    FirebaseRealtimeDatabase,
    FirebaseRecommendationRepository,
    InMemoryCheckInStore,
    InMemoryRecommendationRepository,
)
from triggerlens.tools.pattern_analysis import PatternAnalysisTool


def _make_checkin_with_rec(
    *,
    user_id: str = "user-1",
    checkin_id: str,
    created_at: datetime,
    reflection: str = "Felt stretched after late screen work and poor sleep.",
    stress_level: int | None = 8,
    sleep_hours: float | None = 5.0,
    screen_time_hours: float | None = 9.0,
    screen_usage_timing: str | None = "late night before bed",
    workload: str | None = "high",
    rec_id: str | None = None,
    rec_category: str = "screen_time_management",
    rec_title: str = "30-minute pre-sleep screen buffer",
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
    provenance = DataProvenance(source=analysis.source, is_mock=analysis.is_mock)
    rec_record = None
    if rec_id is not None:
        plan = RecommendationPlan(
            recommendations=[
                ActivityRecommendation(
                    recommendation_id=rec_id,
                    category=rec_category,  # type: ignore[arg-type]
                    title=rec_title,
                    description="Sample prior activity description.",
                    reason="Grounded in prior check-in context.",
                    supporting_evidence=["Reported evening stress."],
                    duration_or_frequency="20 minutes tonight",
                    expected_observation="Note evening wind-down ease.",
                )
            ],
            personalization_summary="Prior plan.",
            is_mock=True,
            source="deterministic_mock",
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
        created_at=created_at,
        checkin=checkin,
        stress_level=stress_level,
        analysis_record=ReflectionAnalysisRecord(
            checkin_id=checkin_id,
            user_id=user_id,
            created_at=created_at,
            analysis=analysis,
            provenance=provenance,
        ),
        recommendation_record=rec_record,
        feedback=feedback or [],
        provenance=provenance,
    )


class _CapturingGeminiClient:
    """Deterministic fake Gemini client returning configurable recommendations."""

    def __init__(self, *, rec_items: list[GeminiRecommendationItem] | None = None) -> None:
        self.prompts: list[str] = []
        self._rec_items = rec_items

    def generate_structured(
        self,
        prompt: str,
        response_schema,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ):
        del system_instruction, temperature
        self.prompts.append(prompt)
        if response_schema is GeminiRecommendationOutput:
            items = self._rec_items or [
                GeminiRecommendationItem(
                    category="screen_time_management",
                    title="30-minute pre-sleep screen buffer",
                    description="Place phone away 30 minutes before bed.",
                    reason="Addresses evening screen exposure.",
                    supporting_evidence=["Late-night screen timing reported."],
                    duration_or_frequency="30 minutes tonight",
                    expected_observation="Notice if bedtime feels calmer.",
                    alternative_activity="Switch display to grayscale.",
                ),
                GeminiRecommendationItem(
                    category="sleep_routine",
                    title="Consistent 20-minute wind-down window",
                    description="Protect a steady calm wind-down before sleep.",
                    reason="Supports rest alongside reported short sleep.",
                    supporting_evidence=["Sleep duration under 6 hours reported."],
                    duration_or_frequency="20 minutes tonight",
                    expected_observation="Notice next-morning alertness.",
                    alternative_activity="Dim lights 30 minutes before bed.",
                ),
            ]
            return GeminiRecommendationOutput(
                recommendations=items,
                personalization_summary=(
                    "Ranked using preferences, detected patterns, and prior feedback."
                ),
                pattern_summary=(
                    "Observed historical association between short sleep/late screens and "
                    "elevated stress without claiming causation."
                ),
            )
        return GeminiReflectionOutput(
            emotional_indicators=["tense"],
            reported_stress_indicators=["Feeling stretched before bed"],
            user_reported_facts=["Stress level 8/10"],
            observed_lifestyle_indicators=["Sleep 5.0h; late-night screens"],
            possible_stress_factors=["Late-night screen timing"],
            evidence=["User wrote about late screens and poor sleep."],
            missing_information=[],
            insufficient_evidence=False,
            explanation="User-reported late screen work and short sleep alongside tension.",
        )


def test_preference_based_ranking_and_excluded_categories() -> None:
    checkin = CheckInInput.model_validate(
        {
            "reflection": "Tight schedule and feeling tense today.",
            "stress_level": 7,
            "lifestyle": {"sleep_hours": 5.0, "workload": "high"},
            "preferences": {
                "preferred_categories": ["social_connection"],
                "excluded_categories": ["sleep_routine"],
            },
        }
    )
    analysis = analyze_reflection(checkin)
    plan = generate_mock_recommendations(checkin, analysis)
    assert len(plan.recommendations) >= 1
    assert all(item.category != "sleep_routine" for item in plan.recommendations)
    assert plan.recommendations[0].category == "social_connection"
    assert plan.recommendations[0].selection_basis == "user_preference"
    assert plan.recommendations[0].ranking_score is not None
    assert any(
        "preferred_category:social_connection" in f
        for f in plan.recommendations[0].ranking_factors
    )
    assert plan.recommendations[0].limitation_note is not None


def test_helpful_feedback_boosts_ranking_without_causal_proof() -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    store = InMemoryCheckInStore()
    rec_repo = InMemoryRecommendationRepository()

    fb_helpful = RecommendationFeedback(
        feedback_id="fb-help",
        recommendation_id="rec-old-1",
        checkin_id="c-1",
        user_id="u-pos",
        user_action_status="completed",
        helpful=True,
        feedback="Very calming before dinner.",
        observed_stress_after_activity=4,
        recorded_at=now - timedelta(days=1, hours=20),
    )
    r1 = _make_checkin_with_rec(
        user_id="u-pos",
        checkin_id="c-1",
        created_at=now - timedelta(days=2),
        rec_id="rec-old-1",
        rec_category="physical_activity",
        rec_title="10-minute gentle walk",
        feedback=[fb_helpful],
    )
    store.save_record(r1)
    assert r1.recommendation_record is not None
    rec_repo.save_recommendation_record(r1.recommendation_record)
    rec_repo.record_feedback(fb_helpful)

    ctx = HistoricalMemoryRetriever(
        checkin_repository=store,
        recommendation_repository=rec_repo,
    ).retrieve_context(user_id="u-pos", now=now)
    profile = build_recommendation_history_profile(historical_context=ctx)
    assert profile.by_title["10-minute gentle walk"].helpful_count == 1
    assert profile.by_title["10-minute gentle walk"].stress_decreased_observations == 1

    checkin = CheckInInput.model_validate(
        {"reflection": "Feeling stressed after work.", "stress_level": 7}
    )
    analysis = analyze_reflection(checkin)
    c1 = ActivityRecommendation(
        category="physical_activity",
        title="Five-minute desk stretch sequence",
        description="Stretch neck and shoulders gently.",
        reason="Gentle movement break.",
        supporting_evidence=["User reported feeling stressed."],
        duration_or_frequency="5 minutes",
        expected_observation="Notice shoulder tension.",
    )
    c2 = ActivityRecommendation(
        category="social_connection",
        title="Brief check-in message to a trusted friend",
        description="Send a short note to a friend.",
        reason="Brief connection.",
        supporting_evidence=["User reported feeling stressed."],
        duration_or_frequency="5 minutes",
        expected_observation="Notice mood shift.",
    )
    ranked = personalize_and_rank_recommendations(
        candidates=[c2, c1],
        checkin=checkin,
        analysis=analysis,
        historical_context=ctx,
        history_profile=profile,
    )
    assert ranked[0].category == "physical_activity"
    assert any("prior_helpful_category" in f for f in ranked[0].ranking_factors)
    assert "not proven efficacy" in (ranked[0].limitation_note or "").lower()


def test_unhelpful_and_skipped_feedback_reduce_rank_or_swap_alternative() -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    store = InMemoryCheckInStore()

    fb_unhelpful = RecommendationFeedback(
        feedback_id="fb-bad",
        recommendation_id="rec-u1",
        checkin_id="c-u1",
        user_id="u-neg",
        user_action_status="tried",
        helpful=False,
        feedback="Did not help me settle down.",
        recorded_at=now - timedelta(days=2),
    )
    fb_skipped = RecommendationFeedback(
        feedback_id="fb-skip",
        recommendation_id="rec-u2",
        checkin_id="c-u2",
        user_id="u-neg",
        user_action_status="skipped",
        recorded_at=now - timedelta(days=1),
    )
    store.save_record(
        _make_checkin_with_rec(
            user_id="u-neg",
            checkin_id="c-u1",
            created_at=now - timedelta(days=3),
            rec_id="rec-u1",
            rec_category="screen_time_management",
            rec_title="30-minute pre-sleep screen buffer",
            feedback=[fb_unhelpful],
        )
    )
    store.save_record(
        _make_checkin_with_rec(
            user_id="u-neg",
            checkin_id="c-u2",
            created_at=now - timedelta(days=2),
            rec_id="rec-u2",
            rec_category="short_breaks",
            rec_title="Five-minute screen-free pause",
            feedback=[fb_skipped],
        )
    )

    ctx = HistoricalMemoryRetriever(checkin_repository=store).retrieve_context(
        user_id="u-neg",
        now=now,
    )
    profile = build_recommendation_history_profile(historical_context=ctx)
    assert profile.by_title["30-minute pre-sleep screen buffer"].unhelpful_count == 1
    assert profile.by_title["five-minute screen-free pause"].skipped_count == 1

    # When Gemini proposes the unhelpful and skipped titles, personalization replaces/outranks them.
    checkin = CheckInInput.model_validate(
        {
            "reflection": "Late screen evening again.",
            "stress_level": 7,
            "lifestyle": {"sleep_hours": 5.0, "screen_usage_timing": "late night"},
        }
    )
    analysis = analyze_reflection(checkin)
    client = _CapturingGeminiClient(
        rec_items=[
            GeminiRecommendationItem(
                category="screen_time_management",
                title="30-minute pre-sleep screen buffer",
                description="Put phone away 30 minutes before bed.",
                reason="Addresses late screens.",
                supporting_evidence=["Late night screen usage."],
                duration_or_frequency="30 minutes",
                expected_observation="Sleep ease.",
            ),
            GeminiRecommendationItem(
                category="short_breaks",
                title="Five-minute screen-free pause",
                description="Step away from tasks.",
                reason="Short pause.",
                supporting_evidence=["Stress level 7/10."],
                duration_or_frequency="5 minutes",
                expected_observation="Calmness.",
            ),
        ]
    )
    plan = generate_recommendations(
        checkin,
        analysis,
        client=client,
        settings=Settings(llm_provider="gemini", gemini_api_key="test-key"),
        historical_context=ctx,
    )
    titles = {item.title for item in plan.recommendations}
    assert "30-minute pre-sleep screen buffer" not in titles
    assert "<recommendation_personalization_context>" in client.prompts[0]
    assert "previously_unhelpful_or_dismissed_propose_alternatives" in client.prompts[0]


def test_missing_feedback_is_neutral_and_not_penalized() -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    store = InMemoryCheckInStore()
    store.save_record(
        _make_checkin_with_rec(
            user_id="u-miss",
            checkin_id="c-m1",
            created_at=now - timedelta(days=2),
            rec_id="rec-m1",
            rec_category="short_breaks",
            rec_title="Old activity with no feedback",
            feedback=[],
        )
    )
    ctx = HistoricalMemoryRetriever(checkin_repository=store).retrieve_context(
        user_id="u-miss",
        now=now,
    )
    profile = build_recommendation_history_profile(historical_context=ctx)
    assert profile.missing_feedback_total == 1
    stats = profile.by_title["old activity with no feedback"]
    assert stats.missing_feedback_count == 1
    assert stats.unhelpful_count == 0

    # A fresh item in the same category receives NO negative category penalty from missing feedback.
    checkin = CheckInInput.model_validate(
        {"reflection": "Busy morning.", "stress_level": 6}
    )
    analysis = analyze_reflection(checkin)
    fresh_same_cat = ActivityRecommendation(
        category="short_breaks",
        title="Midday hydration and window-gaze reset",
        description="Take 3 minutes for water and distant gaze.",
        reason="Brief pause.",
        supporting_evidence=["Busy morning."],
        duration_or_frequency="3 minutes",
        expected_observation="Eye relaxation.",
    )
    ranked = personalize_and_rank_recommendations(
        candidates=[fresh_same_cat],
        checkin=checkin,
        analysis=analysis,
        historical_context=ctx,
        history_profile=profile,
    )
    assert not any("unhelpful" in f or "skipped" in f for f in ranked[0].ranking_factors)


def test_repeated_recommendation_suppression_and_justified_repeat_exception() -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    store = InMemoryCheckInStore()
    # 5 prior check-ins yielding a moderate sleep_duration pattern without helpfulness feedback.
    for idx in range(5):
        store.save_record(
            _make_checkin_with_rec(
                user_id="u-rep",
                checkin_id=f"r-{idx}",
                created_at=now - timedelta(days=5 - idx),
                stress_level=8,
                sleep_hours=5.0,
                rec_id=f"rec-rep-{idx}" if idx == 4 else None,
                rec_category="sleep_routine",
                rec_title="Consistent 20-minute wind-down window",
            )
        )
    ctx = HistoricalMemoryRetriever(checkin_repository=store).retrieve_context(
        user_id="u-rep",
        now=now,
    )
    patterns = PatternAnalysisTool().analyze(ctx)
    profile_unhelpful = build_recommendation_history_profile(historical_context=ctx)

    checkin = CheckInInput.model_validate(
        {
            "reflection": "Short sleep again.",
            "stress_level": 8,
            "lifestyle": {"sleep_hours": 5.0},
        }
    )
    analysis = analyze_reflection(checkin)
    repeated_item = ActivityRecommendation(
        category="sleep_routine",
        title="Consistent 20-minute wind-down window",
        description="Wind down 20 minutes before bed.",
        reason="Sleep pattern.",
        supporting_evidence=["Sleep 5.0h."],
        duration_or_frequency="20 minutes",
        expected_observation="Morning rest.",
    )
    fresh_item = ActivityRecommendation(
        category="sleep_routine",
        title="Fixed wake-anchor and calm room transition",
        description="Keep tomorrow's wake time steady and dim lights.",
        reason="Fresh sleep routine variation.",
        supporting_evidence=["Sleep 5.0h."],
        duration_or_frequency="15 minutes",
        expected_observation="Sleep transition.",
    )
    ranked_unjustified = personalize_and_rank_recommendations(
        candidates=[repeated_item, fresh_item],
        checkin=checkin,
        analysis=analysis,
        pattern_analysis=patterns,
        historical_context=ctx,
        history_profile=profile_unhelpful,
    )
    # Without prior helpful feedback, fresh item outranks & suppresses repeated item.
    assert ranked_unjustified[0].title == "Fixed wake-anchor and calm room transition"
    assert "Consistent 20-minute wind-down window" not in {
        r.title for r in ranked_unjustified
    }

    # Add explicit helpful=True -> active sleep pattern + helpfulness justifies repeat.
    fb_helpful = RecommendationFeedback(
        feedback_id="fb-just",
        recommendation_id="rec-rep-4",
        checkin_id="r-4",
        user_id="u-rep",
        user_action_status="completed",
        helpful=True,
        recorded_at=now - timedelta(hours=5),
    )
    profile_helpful = build_recommendation_history_profile(
        historical_context=ctx,
        prior_feedback=[fb_helpful],
    )
    ranked_justified = personalize_and_rank_recommendations(
        candidates=[repeated_item, fresh_item],
        checkin=checkin,
        analysis=analysis,
        pattern_analysis=patterns,
        historical_context=ctx,
        history_profile=profile_helpful,
    )
    titles_justified = {r.title for r in ranked_justified}
    assert "Consistent 20-minute wind-down window" in titles_justified
    repeated_justified = next(
        r for r in ranked_justified if r.title == "Consistent 20-minute wind-down window"
    )
    assert any(
        "repeat_justified_by_helpful_and_pattern" in f
        for f in repeated_justified.ranking_factors
    )
    assert repeated_justified.selection_basis == "detected_pattern"


def test_pattern_aware_selection_and_insufficient_evidence_behavior() -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    store = InMemoryCheckInStore()
    for idx in range(5):
        store.save_record(
            _make_checkin_with_rec(
                user_id="u-pat",
                checkin_id=f"p-{idx}",
                created_at=now - timedelta(days=5 - idx),
                stress_level=8,
                sleep_hours=5.0,
                screen_time_hours=9.0,
                screen_usage_timing="late night",
            )
        )
    ctx = HistoricalMemoryRetriever(checkin_repository=store).retrieve_context(
        user_id="u-pat",
        now=now,
    )
    patterns = PatternAnalysisTool().analyze(ctx)
    checkin = CheckInInput.model_validate(
        {
            "reflection": "Feeling stretched today.",
            "stress_level": 7,
            "preferences": {"preferred_categories": ["sleep_routine"]},
        }
    )
    analysis = analyze_reflection(checkin)
    plan = generate_mock_recommendations(
        checkin,
        analysis,
        pattern_analysis=patterns,
        historical_context=ctx,
    )
    assert plan.recommendations[0].category == "sleep_routine"
    assert plan.recommendations[0].selection_basis == "pattern_and_preference"
    assert any("sleep_duration" in f for f in plan.recommendations[0].ranking_factors)

    # Insufficient historical + current evidence produces low-risk wellbeing & clarifying questions.
    sparse_checkin = CheckInInput.model_validate({"reflection": "Okay."})
    sparse_analysis = ReflectionAnalysis(
        stress_signals=["Minimal detail provided."],
        themes=["general reflection"],
        insufficient_evidence=True,
        confidence="insufficient",
        explanation="Current check-in has insufficient detail.",
        safety_notes=["Non-medical."],
        disclaimer=(
            "TriggerLens provides self-reflection insights only and is not a medical "
            "diagnosis or treatment tool."
        ),
        is_mock=True,
        source="deterministic_mock",
    )
    sparse_plan = generate_mock_recommendations(
        sparse_checkin,
        sparse_analysis,
        pattern_analysis=PatternAnalysisTool().analyze([]),
    )
    assert sparse_plan.based_on_insufficient_evidence is True
    assert len(sparse_plan.clarifying_questions) >= 1
    assert sparse_plan.recommendations[0].selection_basis == "general_wellbeing"
    assert "sparse" in (sparse_plan.recommendations[0].limitation_note or "").lower()


def test_user_isolation_enforced_in_personalization_and_prompt() -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    store = InMemoryCheckInStore()
    store.save_record(
        _make_checkin_with_rec(
            user_id="user-a",
            checkin_id="a1",
            created_at=now - timedelta(days=1),
            rec_id="rec-a1",
            rec_title="User A activity",
        )
    )
    ctx_a = HistoricalMemoryRetriever(checkin_repository=store).retrieve_context(
        user_id="user-a",
        now=now,
    )
    with pytest.raises(ValueError, match="Cross-user"):
        build_recommendation_history_profile(user_id="user-b", historical_context=ctx_a)

    foreign_fb = RecommendationFeedback(
        feedback_id="fb-b",
        recommendation_id="rec-a1",
        checkin_id="a1",
        user_id="user-b",
        user_action_status="completed",
        helpful=True,
        recorded_at=now,
    )
    with pytest.raises(ValueError, match="Cross-user"):
        build_recommendation_history_profile(
            user_id="user-a",
            historical_context=ctx_a,
            prior_feedback=[foreign_fb],
        )

    profile_a = build_recommendation_history_profile(historical_context=ctx_a)
    prompt_block = format_recommendation_personalization_for_prompt(profile_a)
    assert "user a activity" in prompt_block
    full_prompt = build_recommendation_prompt(
        CheckInInput.model_validate({"reflection": "Daily note."}),
        analyze_reflection(CheckInInput.model_validate({"reflection": "Daily note."})),
        historical_context=ctx_a,
        history_profile=profile_a,
    )
    assert "<recommendation_personalization_context>" in full_prompt


def test_firebase_and_in_memory_compatibility_with_seven_node_workflow() -> None:
    """Verify full 7-node workflow + feedback persistence works identically on memory & Firebase."""

    class _FakeQuery:
        def __init__(self, snapshot: Any, limit_last: int | None = None) -> None:
            self._snapshot = snapshot
            self._limit_last = limit_last

        def start_at(self, value: Any) -> "_FakeQuery":
            del value
            return self

        def end_at(self, value: Any) -> "_FakeQuery":
            del value
            return self

        def limit_to_last(self, limit: int) -> "_FakeQuery":
            return _FakeQuery(self._snapshot, limit_last=limit)

        def get(self) -> Any:
            return copy.deepcopy(self._snapshot)

    class _FakeRef:
        def __init__(self, root: dict[str, Any], parts: list[str]) -> None:
            self._root = root
            self._parts = parts

        def child(self, path: str) -> "_FakeRef":
            extra = [p for p in path.split("/") if p]
            return _FakeRef(self._root, [*self._parts, *extra])

        def _get_raw(self) -> Any:
            cur: Any = self._root
            for part in self._parts:
                if not isinstance(cur, dict) or part not in cur:
                    return None
                cur = cur[part]
            return copy.deepcopy(cur)

        def get(self) -> Any:
            return self._get_raw()

        def set(self, value: Any) -> None:
            cur = self._root
            for part in self._parts[:-1]:
                cur = cur.setdefault(part, {})
            cur[self._parts[-1]] = copy.deepcopy(value)

        def delete(self) -> None:
            cur: Any = self._root
            for part in self._parts[:-1]:
                if not isinstance(cur, dict) or part not in cur:
                    return
                cur = cur[part]
            if isinstance(cur, dict):
                cur.pop(self._parts[-1], None)

        def transaction(self, fn):
            result = fn(self._get_raw())
            self.set(result)
            return copy.deepcopy(result)

        def order_by_child(self, key: str) -> _FakeQuery:
            del key
            return _FakeQuery(self._get_raw())

    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    backends = [
        (
            "memory",
            InMemoryCheckInStore(),
            InMemoryRecommendationRepository(),
        ),
    ]
    fake_root: dict[str, Any] = {}
    fake_db = FirebaseRealtimeDatabase(root_reference=_FakeRef(fake_root, []))
    backends.append(
        (
            "firebase",
            FirebaseCheckInRepository(fake_db),
            FirebaseRecommendationRepository(fake_db),
        )
    )

    for backend_name, checkin_repo, rec_repo in backends:
        for idx in range(1, 4):
            rec = _make_checkin_with_rec(
                user_id="u-compat",
                checkin_id=f"c-{idx}",
                created_at=now - timedelta(days=4 - idx),
                stress_level=8,
                sleep_hours=5.0,
                rec_id=f"rec-{idx}",
                rec_category="sleep_routine",
                rec_title="Consistent 20-minute wind-down window",
            )
            checkin_repo.save_record(rec)
            assert rec.recommendation_record is not None
            rec_repo.save_recommendation_record(rec.recommendation_record)
            rec_repo.record_feedback(
                RecommendationFeedback(
                    feedback_id=f"fb-{idx}",
                    recommendation_id=f"rec-{idx}",
                    checkin_id=f"c-{idx}",
                    user_id="u-compat",
                    user_action_status="tried",
                    helpful=True,
                    feedback="Helpful wind-down cue.",
                    observed_stress_after_activity=5,
                    recorded_at=now - timedelta(days=4 - idx, hours=-1),
                )
            )

        settings = Settings(
            llm_provider="gemini",
            gemini_api_key="test-key",
            enable_historical_memory=True,
            enable_pattern_analysis=True,
            enable_recommendations=True,
            storage_backend=backend_name,  # type: ignore[arg-type]
        )
        orchestrator = TriggerLensOrchestrator(
            store=checkin_repo,
            recommendation_repository=rec_repo,
            settings=settings,
            gemini_client=_CapturingGeminiClient(),
        )
        res = orchestrator.run(
            {
                "reflection": "Late screens and short sleep again.",
                "stress_level": 8,
                "lifestyle": {"sleep_hours": 5.0, "screen_usage_timing": "late night"},
            },
            user_id="u-compat",
            run_id=f"run-{backend_name}",
        )
        assert res.status == "complete"
        assert res.stored is True
        assert res.trace == [
            "input_validation",
            "historical_memory_retrieval",
            "reflection_analysis",
            "output_validation",
            "pattern_analysis",
            "recommendation_generation",
            "final_safety_validation",
        ]
        assert res.recommendation_plan is not None
        assert res.recommendation_plan.recommendations[0].ranking_score is not None

    # Safety continues rejecting medical / treatment / efficacy claims on personalized plans.
    unsafe_plan = RecommendationPlan(
        recommendations=[
            ActivityRecommendation(
                category="short_breaks",
                title="5-minute pause",
                description="This activity treats stress and is proven to work.",
                reason="Brief reset.",
                supporting_evidence=["User tension."],
                duration_or_frequency="5 minutes",
                expected_observation="Tension shift.",
            )
        ],
        personalization_summary="Plan.",
        is_mock=True,
        source="deterministic_mock",
    )
    assert validate_recommendations_safety(unsafe_plan).passed is False
