"""Tests for Phase 3.4 deterministic pattern & trend analysis and workflow integration."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.config.settings import Settings
from triggerlens.graph.nodes import pattern_analysis as pattern_analysis_node
from triggerlens.graph.state import initial_state
from triggerlens.memory.prompt_context import format_pattern_analysis_for_prompt
from triggerlens.memory.retrieval import HistoricalMemoryRetriever
from triggerlens.safety.validation import validate_recommendations_safety
from triggerlens.schemas.analysis import DISCLAIMER, GeminiReflectionOutput, ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.patterns import PatternAnalysisResult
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
    ReflectionAnalysisRecord,
)
from triggerlens.services.pattern_explanation import (
    PatternExplanationOutput,
    explain_pattern_analysis_with_gemini,
)
from triggerlens.services.reflection_analysis import analyze_reflection
from triggerlens.storage import InMemoryCheckInStore, InMemoryRecommendationRepository
from triggerlens.tools.pattern_analysis import PatternAnalysisTool


def _make_checkin_record(
    *,
    user_id: str = "user-1",
    checkin_id: str,
    created_at: datetime,
    reflection: str = "Feeling stretched by deadlines and late evenings.",
    stress_level: int | None = 7,
    sleep_hours: float | None = None,
    screen_time_hours: float | None = None,
    screen_usage_timing: str | None = None,
    workload: str | None = None,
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
        feedback=feedback or [],
        provenance=provenance,
    )


class _CapturingGeminiClient:
    """Fake Gemini client capturing prompts and returning typed schemas."""

    def __init__(self, *, pattern_summary: str | None = None) -> None:
        self.prompts: list[str] = []
        self.system_instructions: list[str | None] = []
        self.pattern_summary = pattern_summary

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
        if response_schema is PatternExplanationOutput:
            return PatternExplanationOutput(
                plain_language_summary=(
                    "Across your past check-ins, elevated stress often occurred alongside "
                    "late-night screen use and high workload, though some days conflicted."
                ),
                key_facts=["5 historical check-ins recorded."],
                tentative_associations=["Late-night screen timing co-occurred with stress >= 7."],
                contradictions_and_limitations=["Temporal overlap does not prove causation."],
            )
        if response_schema is GeminiRecommendationOutput:
            return GeminiRecommendationOutput(
                recommendations=[
                    GeminiRecommendationItem(
                        category="screen_time_management",
                        title="Create a 30-minute screen wind-down",
                        description="Step away from bright screens 30 minutes before sleep.",
                        reason="Recent records showed late-night screen timing with higher stress.",
                        supporting_evidence=["User stress level: 7/10"],
                        duration_or_frequency="30 minutes tonight",
                        expected_observation="Note whether evening tension eases before bed.",
                    )
                ],
                personalization_summary=(
                    "Tailored to current evening tension and observed historical patterns."
                ),
                pattern_summary=self.pattern_summary
                or (
                    "Across your past check-ins, higher stress often overlapped with late-night "
                    "screen use, though this is an association rather than proof of cause."
                ),
            )
        return GeminiReflectionOutput(
            emotional_indicators=["tense", "tired"],
            reported_stress_indicators=["Tension before bedtime"],
            user_reported_facts=["Reported stress level 7/10"],
            observed_lifestyle_indicators=["Late-night screen timing"],
            possible_stress_factors=["Late-night screen exposure"],
            evidence=["User reflection describes evening tension"],
            missing_information=[],
            insufficient_evidence=False,
            explanation="Current check-in reflects elevated evening stress.",
        )


def test_empty_history_and_single_observation_never_claim_patterns() -> None:
    tool = PatternAnalysisTool()
    empty_res = tool.analyze([])
    assert empty_res.implemented is True
    assert empty_res.total_checkins_analyzed == 0
    assert empty_res.insufficient_evidence is True
    assert empty_res.trend.direction == "insufficient_data"
    assert empty_res.confidence.level == "insufficient"
    assert empty_res.patterns == []
    assert empty_res.causation_claimed is False
    assert empty_res.statistical_significance_claimed is False

    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    single_record = _make_checkin_record(
        checkin_id="chk-1",
        created_at=now - timedelta(days=1),
        stress_level=8,
        sleep_hours=5.0,
        screen_time_hours=9.0,
        screen_usage_timing="late night",
        workload="high",
    )
    single_res = tool.analyze([single_record])
    assert single_res.total_checkins_analyzed == 1
    assert single_res.insufficient_evidence is True
    assert single_res.patterns == []
    assert single_res.trend.direction == "insufficient_data"
    assert single_res.confidence.level == "insufficient"


def test_stress_trends_increasing_decreasing_stable_and_irregular_spacing() -> None:
    tool = PatternAnalysisTool()
    base = datetime(2026, 11, 20, 10, 0, tzinfo=UTC)

    inc_records = [
        _make_checkin_record(checkin_id="i1", created_at=base, stress_level=3),
        _make_checkin_record(checkin_id="i2", created_at=base + timedelta(days=1), stress_level=5),
        _make_checkin_record(checkin_id="i3", created_at=base + timedelta(days=6), stress_level=7),
        _make_checkin_record(checkin_id="i4", created_at=base + timedelta(days=10), stress_level=9),
    ]
    inc = tool.analyze(inc_records)
    assert inc.trend.direction == "increasing"
    assert inc.trend.delta is not None and inc.trend.delta > 1.0
    assert inc.trend.slope_per_day is not None and inc.trend.slope_per_day > 0
    assert inc.trend.irregular_spacing_detected is True
    assert inc.insufficient_evidence is False

    dec_records = [
        _make_checkin_record(checkin_id="d1", created_at=base, stress_level=9),
        _make_checkin_record(checkin_id="d2", created_at=base + timedelta(days=2), stress_level=7),
        _make_checkin_record(checkin_id="d3", created_at=base + timedelta(days=4), stress_level=5),
        _make_checkin_record(checkin_id="d4", created_at=base + timedelta(days=6), stress_level=3),
    ]
    dec = tool.analyze(dec_records)
    assert dec.trend.direction == "decreasing"
    assert dec.trend.delta is not None and dec.trend.delta < -1.0
    assert dec.trend.slope_per_day is not None and dec.trend.slope_per_day < 0
    assert dec.trend.irregular_spacing_detected is False

    stable_records = [
        _make_checkin_record(checkin_id="s1", created_at=base, stress_level=5),
        _make_checkin_record(checkin_id="s2", created_at=base + timedelta(days=2), stress_level=6),
        _make_checkin_record(checkin_id="s3", created_at=base + timedelta(days=4), stress_level=5),
        _make_checkin_record(checkin_id="s4", created_at=base + timedelta(days=6), stress_level=5),
    ]
    stable = tool.analyze(stable_records)
    assert stable.trend.direction == "stable"
    assert stable.trend.delta is not None and abs(stable.trend.delta) < 1.0


def test_missing_values_are_excluded_never_zeroed_and_insufficient_detected() -> None:
    tool = PatternAnalysisTool()
    base = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)

    # 3 check-ins missing stress_level -> excluded, never converted to 0 -> insufficient trend.
    missing_stress_records = [
        _make_checkin_record(
            checkin_id="m1",
            created_at=base,
            reflection="Daily note.",
            stress_level=None,
            sleep_hours=7.0,
        ),
        _make_checkin_record(
            checkin_id="m2",
            created_at=base + timedelta(days=1),
            reflection="Daily note.",
            stress_level=None,
        ),
        _make_checkin_record(
            checkin_id="m3",
            created_at=base + timedelta(days=2),
            reflection="Daily note.",
            stress_level=7,
        ),
    ]
    res = tool.analyze(missing_stress_records)
    assert res.trend.direction == "insufficient_data"
    assert res.trend.observation_count == 1
    assert res.trend.missing_stress_count == 2
    assert res.trend.mean_stress_level == 7.0
    assert res.missing_data_summary["stress_level"] == 2
    assert res.missing_data_summary["sleep_hours"] == 2
    assert res.insufficient_evidence is True
    assert res.confidence.level == "insufficient"
    assert any("sleep quality" in lim.lower() for lim in res.limitations)


def test_contradiction_detection_surfaces_conflicts_and_reduces_confidence() -> None:
    tool = PatternAnalysisTool()
    base = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)

    # Exact Section 5 contradiction example: Mon 3h/8, Tue 3h/3, Wed 1h/8.
    mon_tue_wed = [
        _make_checkin_record(
            checkin_id="mon",
            created_at=base,
            reflection="Daily log.",
            stress_level=8,
            screen_time_hours=3.0,
        ),
        _make_checkin_record(
            checkin_id="tue",
            created_at=base + timedelta(days=1),
            reflection="Daily log.",
            stress_level=3,
            screen_time_hours=3.0,
        ),
        _make_checkin_record(
            checkin_id="wed",
            created_at=base + timedelta(days=2),
            reflection="Daily log.",
            stress_level=8,
            screen_time_hours=1.0,
        ),
    ]
    conflict_res = tool.analyze(mon_tue_wed)
    assert conflict_res.patterns == []
    assert len(conflict_res.contradictory_observations) == 2
    assert {obs.checkin_id for obs in conflict_res.contradictory_observations} == {"tue", "wed"}
    assert conflict_res.confidence.level == "insufficient"

    # Larger mixed sample: >= 2 supporting plus conflicting evidence downgrades confidence.
    mixed_records = [
        _make_checkin_record(
            checkin_id="x1",
            created_at=base,
            stress_level=8,
            screen_time_hours=8.0,
        ),
        _make_checkin_record(
            checkin_id="x2",
            created_at=base + timedelta(days=1),
            stress_level=8,
            screen_time_hours=8.5,
        ),
        _make_checkin_record(
            checkin_id="x3",
            created_at=base + timedelta(days=2),
            stress_level=3,
            screen_time_hours=8.5,
        ),
        _make_checkin_record(
            checkin_id="x4",
            created_at=base + timedelta(days=3),
            stress_level=8,
            screen_time_hours=2.0,
        ),
    ]
    mixed_res = tool.analyze(mixed_records)
    screen_patterns = [p for p in mixed_res.patterns if p.factor == "screen_usage_duration"]
    assert len(screen_patterns) == 1
    pat = screen_patterns[0]
    assert pat.supporting_observation_count == 2
    assert len(pat.contradictory_evidence) == 2
    assert pat.confidence == "limited"
    assert mixed_res.confidence.level == "limited"


def test_consistent_multi_factor_patterns_reach_moderate_confidence_without_causation() -> None:
    tool = PatternAnalysisTool()
    base = datetime(2026, 11, 25, 22, 0, tzinfo=UTC)
    records = [
        _make_checkin_record(
            checkin_id=f"c-{i}",
            created_at=base + timedelta(days=i),
            stress_level=8,
            sleep_hours=5.0,
            screen_time_hours=9.0,
            screen_usage_timing="late night before bed",
            workload="high",
        )
        for i in range(5)
    ]
    res = tool.analyze(records)
    assert res.insufficient_evidence is False
    assert res.confidence.level == "moderate"
    assert res.causation_claimed is False
    assert res.statistical_significance_claimed is False
    factors = {p.factor for p in res.patterns}
    assert {
        "screen_usage_duration",
        "screen_usage_timing",
        "sleep_duration",
        "workload",
        "reported_stress_factor",
    }.issubset(factors)


def test_user_isolation_and_invalid_timestamps_rejected() -> None:
    tool = PatternAnalysisTool()
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    r_a = _make_checkin_record(user_id="user-a", checkin_id="a1", created_at=now)
    r_b = _make_checkin_record(
        user_id="user-b",
        checkin_id="b1",
        created_at=now + timedelta(days=1),
    )

    with pytest.raises(ValueError, match="mix records from multiple users"):
        tool.analyze([r_a, r_b])

    with pytest.raises(ValueError, match="Cross-user"):
        tool.analyze([r_a], user_id="user-b")

    # Context user mismatch is also rejected.
    store = InMemoryCheckInStore()
    store.save_record(r_a)
    ctx_a = HistoricalMemoryRetriever(checkin_repository=store).retrieve_context(
        user_id="user-a",
        now=now + timedelta(hours=1),
    )
    with pytest.raises(ValueError, match="Cross-user"):
        tool.analyze(ctx_a, user_id="user-b")

    # Naive (non-UTC / un-timezoned) timestamps fail validation cleanly.
    naive_record = SimpleNamespace(
        checkin_id="bad-ts",
        user_id="user-a",
        created_at=datetime(2026, 12, 5, 10, 0),
        stress_level=7,
        checkin=r_a.checkin,
        analysis=r_a.analysis,
        feedback=[],
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        tool.analyze([naive_record])  # type: ignore[list-item]


def test_recommendation_outcome_interpretation_is_non_causal() -> None:
    tool = PatternAnalysisTool()
    base = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
    records = []
    for idx in range(1, 4):
        cid = f"rec-c-{idx}"
        fb = RecommendationFeedback(
            feedback_id=f"fb-{idx}",
            recommendation_id=f"rec-{idx}",
            checkin_id=cid,
            user_id="u-fb",
            user_action_status="completed",
            observed_stress_after_activity=4,
            recorded_at=base + timedelta(days=idx, hours=2),
        )
        records.append(
            _make_checkin_record(
                user_id="u-fb",
                checkin_id=cid,
                created_at=base + timedelta(days=idx),
                stress_level=8,
                feedback=[fb],
            )
        )

    res = tool.analyze(records)
    rec_patterns = [p for p in res.patterns if p.factor == "recommendation_follow_through"]
    assert len(rec_patterns) == 1
    pat = rec_patterns[0]
    assert pat.supporting_observation_count == 3
    assert "does not prove" in pat.explanation.lower()
    assert any("never be interpreted as proof" in lim.lower() for lim in pat.limitations)


def test_gemini_integration_safety_seven_node_workflow_and_compatibility() -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    store = InMemoryCheckInStore()
    rec_repo = InMemoryRecommendationRepository()
    for idx in range(1, 5):
        store.save_record(
            _make_checkin_record(
                user_id="u-workflow",
                checkin_id=f"hist-{idx}",
                created_at=now - timedelta(days=5 - idx),
                stress_level=4 + idx,
                sleep_hours=5.5,
                screen_time_hours=8.5,
                screen_usage_timing="late night before bed",
                workload="high",
            )
        )

    client = _CapturingGeminiClient()
    settings = Settings(
        llm_provider="gemini",
        gemini_api_key="test-key",
        enable_historical_memory=True,
        enable_pattern_analysis=True,
        enable_recommendations=True,
    )
    orchestrator = TriggerLensOrchestrator(
        store=store,
        recommendation_repository=rec_repo,
        settings=settings,
        gemini_client=client,
    )
    result = orchestrator.run(
        {
            "reflection": "Evening work and late screens again left me tense.",
            "stress_level": 7,
            "lifestyle": {
                "sleep_hours": 5.5,
                "screen_time_hours": 8.0,
                "screen_usage_timing": "late night",
                "workload": "high",
            },
        },
        user_id="u-workflow",
        run_id="run-p34-full",
    )

    assert result.status == "complete"
    assert result.stored is True
    assert result.trace == [
        "input_validation",
        "historical_memory_retrieval",
        "reflection_analysis",
        "output_validation",
        "pattern_analysis",
        "recommendation_generation",
        "final_safety_validation",
    ]
    assert result.pattern_analysis is not None
    assert result.pattern_analysis.total_checkins_analyzed == 4
    assert result.pattern_analysis.trend.direction == "increasing"
    assert result.recommendation_plan is not None
    assert result.recommendation_plan.pattern_summary is not None
    assert "<pattern_analysis_data>" in client.prompts[1]

    # Standalone Gemini explanation service formats pattern data safely.
    explanation = explain_pattern_analysis_with_gemini(
        result.pattern_analysis,
        client=client,
        settings=settings,
    )
    assert "late-night screen use" in explanation.plain_language_summary.lower()
    assert "<pattern_analysis_data>" in format_pattern_analysis_for_prompt(result.pattern_analysis)

    # Safety blocks fabricated recurring patterns when pattern_analysis found none.
    empty_patterns = PatternAnalysisTool().analyze([])
    fabricated_plan = RecommendationPlan(
        recommendations=[
            ActivityRecommendation(
                category="short_breaks",
                title="Take a pause",
                description="Pause for 5 minutes.",
                reason="Recurring pattern observed across past check-ins.",
                supporting_evidence=["User reported tension."],
                duration_or_frequency="5 minutes",
                expected_observation="Check energy afterwards.",
            )
        ],
        personalization_summary="Recurring pattern found across past check-ins.",
        disclaimer=DISCLAIMER,
        is_mock=False,
        source="gemini",
    )
    safety = validate_recommendations_safety(fabricated_plan, pattern_analysis=empty_patterns)
    assert safety.passed is False

    # Sparse/empty history inside 7-node workflow returns insufficient_evidence & completes safely.
    sparse_result = TriggerLensOrchestrator(
        store=InMemoryCheckInStore(),
        settings=settings,
        gemini_client=_CapturingGeminiClient(
            pattern_summary="Insufficient historical check-ins to identify patterns yet."
        ),
    ).run(
        {"reflection": "First check-in, feeling stretched.", "stress_level": 7},
        user_id="u-new",
        run_id="run-p34-empty",
    )
    assert sparse_result.status == "complete"
    assert sparse_result.pattern_analysis is not None
    assert sparse_result.pattern_analysis.insufficient_evidence is True
    assert sparse_result.pattern_analysis.patterns == []

    # Pattern node retry idempotency avoids re-running PatternAnalysisTool.
    cached_state = initial_state({"reflection": "Check"}, user_id="u-workflow")
    cached_state["output_valid"] = True
    cached_state["analysis"] = result.analysis.model_dump() if result.analysis else {}
    cached_state["pattern_analysis"] = result.pattern_analysis.model_dump()
    cached_state["status"] = "patterns_analyzed"
    retry_out = pattern_analysis_node(cached_state)
    assert retry_out["execution_trace"][-1]["retried"] is True
    assert retry_out["execution_trace"][-1]["outcome"] == "skipped"

    # Existing default workflow compatibility remains unchanged.
    default_settings = Settings(llm_provider="mock")
    assert default_settings.enable_pattern_analysis is False
    compat = TriggerLensOrchestrator(
        store=InMemoryCheckInStore(),
        settings=default_settings,
    ).run({"reflection": "Simple check-in.", "stress_level": 4})
    assert compat.trace == ["input_validation", "reflection_analysis", "output_validation"]
    assert compat.pattern_analysis is None


def test_pattern_analysis_result_is_valid_when_mock_mode_and_recs_disabled() -> None:
    store = InMemoryCheckInStore()
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    for i in range(3):
        store.save_record(
            _make_checkin_record(
                user_id="u-mock",
                checkin_id=f"m-{i}",
                created_at=now - timedelta(days=3 - i),
                stress_level=5 + i,
            )
        )
    settings = Settings(
        llm_provider="mock",
        enable_historical_memory=True,
        enable_pattern_analysis=True,
        enable_recommendations=False,
    )
    res = TriggerLensOrchestrator(store=store, settings=settings).run(
        {"reflection": "Busy afternoon.", "stress_level": 7},
        user_id="u-mock",
        run_id="run-mock-p34",
    )
    assert res.status == "complete"
    assert res.stored is True
    assert res.trace == [
        "input_validation",
        "historical_memory_retrieval",
        "reflection_analysis",
        "output_validation",
        "pattern_analysis",
    ]
    assert isinstance(res.pattern_analysis, PatternAnalysisResult)
    assert res.pattern_analysis.trend.direction == "increasing"
