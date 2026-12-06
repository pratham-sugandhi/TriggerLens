"""Tests for Phase 3.1 user-scoped data models, repositories, isolation, and history states."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.config.settings import Settings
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
from triggerlens.schemas.storage import (
    CheckInRecord,
    DataProvenance,
    HistoricalMemoryMetadata,
    RecommendationFeedback,
    RecommendationRecord,
    ReflectionAnalysisRecord,
    UserProfile,
    validate_identifier,
)
from triggerlens.services.gemini_client import GeminiClient
from triggerlens.services.history_classification import (
    build_historical_memory_metadata,
    classify_user_history,
)
from triggerlens.services.reflection_analysis import analyze_reflection
from triggerlens.storage import (
    CheckInRepository,
    InMemoryCheckInStore,
    InMemoryRecommendationRepository,
    InMemoryUserProfileRepository,
    RecommendationRepository,
    UserProfileRepository,
)


def _make_checkin_record(
    *,
    user_id: str = "user-1",
    checkin_id: str = "chk-1",
    run_id: str | None = None,
    created_at: datetime | None = None,
    reflection: str = "I felt overwhelmed by deadlines.",
    stress_level: int | None = 7,
    include_recommendations: bool = False,
) -> CheckInRecord:
    ts = created_at or datetime.now(UTC)
    checkin = CheckInInput.model_validate({"reflection": reflection, "stress_level": stress_level})
    analysis: ReflectionAnalysis = analyze_reflection(checkin)
    provenance = DataProvenance(
        source=analysis.source,
        is_mock=analysis.is_mock,
        run_id=run_id,
    )
    analysis_record = ReflectionAnalysisRecord(
        checkin_id=checkin_id,
        user_id=user_id,
        created_at=ts,
        analysis=analysis,
        provenance=provenance,
    )
    rec_record = None
    if include_recommendations:
        plan = RecommendationPlan(
            recommendations=[
                ActivityRecommendation(
                    recommendation_id=f"rec-{checkin_id}",
                    category="short_breaks",
                    title="5-minute break",
                    description="Step away from the screen for five minutes.",
                    reason="Brief reset grounded in check-in.",
                    supporting_evidence=["User reported feeling overwhelmed."],
                    duration_or_frequency="5 minutes",
                    expected_observation="Notice shoulder tension.",
                )
            ],
            personalization_summary="Mock plan.",
            is_mock=True,
            source="deterministic_mock",
            disclaimer=DISCLAIMER,
        )
        rec_record = RecommendationRecord(
            checkin_id=checkin_id,
            user_id=user_id,
            created_at=ts,
            plan=plan,
            provenance=provenance,
        )

    return CheckInRecord(
        checkin_id=checkin_id,
        user_id=user_id,
        run_id=run_id,
        created_at=ts,
        checkin=checkin,
        stress_level=stress_level,
        analysis_record=analysis_record,
        recommendation_record=rec_record,
        provenance=provenance,
    )


@pytest.mark.parametrize(
    "bad_id",
    ["", "   ", "../etc", "user/1", "user.name", "user$1", "user#1", "user[0]", "-bad"],
)
def test_validate_identifier_rejects_unsafe_or_blank_ids(bad_id: str) -> None:
    with pytest.raises(ValueError):
        validate_identifier(bad_id, "user_id")


def test_models_validate_timestamps_provenance_and_cross_user_consistency() -> None:
    naive = datetime(2026, 12, 6, 10, 0, 0)
    with pytest.raises(ValidationError, match="timezone-aware"):
        UserProfile(user_id="alice", created_at=naive, updated_at=naive)

    # Aware non-UTC timestamps normalize cleanly to UTC.
    ist = timezone(timedelta(hours=5, minutes=30))
    aware_ist = datetime(2026, 12, 6, 15, 30, 0, tzinfo=ist)
    profile = UserProfile(user_id="alice", created_at=aware_ist, updated_at=aware_ist)
    assert profile.created_at.tzinfo == UTC
    assert profile.created_at.hour == 10

    with pytest.raises(ValidationError):
        DataProvenance(source="gemini", is_mock=True)

    # Cross-user mismatch inside CheckInRecord is rejected.
    checkin = CheckInInput.model_validate({"reflection": "Busy day.", "stress_level": 6})
    analysis = analyze_reflection(checkin)
    prov = DataProvenance(source="deterministic_mock", is_mock=True)
    mismatched_analysis = ReflectionAnalysisRecord(
        checkin_id="chk-1",
        user_id="bob",
        analysis=analysis,
        provenance=prov,
    )
    with pytest.raises(ValidationError, match="user_id"):
        CheckInRecord(
            checkin_id="chk-1",
            user_id="alice",
            checkin=checkin,
            stress_level=6,
            analysis_record=mismatched_analysis,
            provenance=prov,
        )


def test_repositories_satisfy_protocols_and_enforce_user_isolation() -> None:
    checkin_store = InMemoryCheckInStore()
    profile_repo = InMemoryUserProfileRepository()
    rec_repo = InMemoryRecommendationRepository()

    assert isinstance(checkin_store, CheckInRepository)
    assert isinstance(profile_repo, UserProfileRepository)
    assert isinstance(rec_repo, RecommendationRepository)

    alice_rec = _make_checkin_record(
        user_id="alice",
        checkin_id="chk-a1",
        include_recommendations=True,
    )
    bob_rec = _make_checkin_record(
        user_id="bob",
        checkin_id="chk-b1",
        include_recommendations=True,
    )
    checkin_store.save_record(alice_rec)
    checkin_store.save_record(bob_rec)

    assert checkin_store.count_by_user(user_id="alice") == 1
    assert checkin_store.count_by_user(user_id="bob") == 1
    assert checkin_store.get_by_id(user_id="alice", checkin_id="chk-a1") is not None
    assert checkin_store.get_by_id(user_id="bob", checkin_id="chk-a1") is None
    assert [r.checkin_id for r in checkin_store.list_by_user(user_id="alice")] == ["chk-a1"]

    # Defensive copy: mutating returned record must not alter stored data.
    fetched = checkin_store.get_by_id(user_id="alice", checkin_id="chk-a1")
    assert fetched is not None
    fetched.feedback.append(
        RecommendationFeedback(
            recommendation_id="rec-chk-a1",
            checkin_id="chk-a1",
            user_id="alice",
            user_action_status="completed",
        )
    )
    assert checkin_store.get_by_id(user_id="alice", checkin_id="chk-a1").feedback == []  # type: ignore[union-attr]

    # Recommendation feedback rejects cross-user attempts and invalid recommendation_id.
    assert alice_rec.recommendation_record is not None
    rec_repo.save_recommendation_record(alice_rec.recommendation_record)
    with pytest.raises(ValueError, match="no matching recommendation"):
        rec_repo.record_feedback(
            RecommendationFeedback(
                recommendation_id="rec-chk-a1",
                checkin_id="chk-a1",
                user_id="bob",
                user_action_status="completed",
            )
        )
    with pytest.raises(ValueError, match="recommendation_id"):
        rec_repo.record_feedback(
            RecommendationFeedback(
                recommendation_id="unknown-rec",
                checkin_id="chk-a1",
                user_id="alice",
                user_action_status="completed",
            )
        )

    fb = rec_repo.record_feedback(
        RecommendationFeedback(
            recommendation_id="rec-chk-a1",
            checkin_id="chk-a1",
            user_id="alice",
            user_action_status="completed",
            feedback="Helped me reset.",
            observed_stress_after_activity=4,
        )
    )
    assert len(rec_repo.list_feedback_for_checkin(user_id="alice", checkin_id="chk-a1")) == 1
    assert rec_repo.list_feedback_for_checkin(user_id="bob", checkin_id="chk-a1") == []
    assert fb.observed_stress_after_activity == 4


def test_date_range_retrieval_filters_user_and_validates_bounds() -> None:
    store = InMemoryCheckInStore()
    t0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    t1 = datetime(2026, 12, 3, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 6, 9, 0, tzinfo=UTC)

    store.save_record(_make_checkin_record(user_id="alice", checkin_id="c1", created_at=t0))
    store.save_record(_make_checkin_record(user_id="alice", checkin_id="c2", created_at=t1))
    store.save_record(_make_checkin_record(user_id="alice", checkin_id="c3", created_at=t2))
    store.save_record(_make_checkin_record(user_id="bob", checkin_id="b1", created_at=t1))

    in_range = store.list_by_date_range(
        user_id="alice",
        start=datetime(2026, 12, 2, 0, 0, tzinfo=UTC),
        end=datetime(2026, 12, 6, 9, 0, tzinfo=UTC),
    )
    assert [r.checkin_id for r in in_range] == ["c2", "c3"]

    with pytest.raises(ValueError, match="end must not precede start"):
        store.list_by_date_range(user_id="alice", start=t2, end=t0)


def test_duplicate_prevention_by_run_id_and_checkin_id_is_user_scoped() -> None:
    store = InMemoryCheckInStore()
    r1 = _make_checkin_record(user_id="alice", checkin_id="c1", run_id="run-1")
    r1_dup = _make_checkin_record(user_id="alice", checkin_id="c2", run_id="run-1")
    r_bob = _make_checkin_record(user_id="bob", checkin_id="c3", run_id="run-1")

    first = store.save_record(r1)
    second = store.save_record(r1_dup)
    bob = store.save_record(r_bob)

    assert first.checkin_id == "c1"
    assert second.checkin_id == "c1"
    assert bob.checkin_id == "c3"
    assert store.count_by_user(user_id="alice") == 1
    assert store.count_by_user(user_id="bob") == 1


def test_history_classification_thresholds_and_metadata() -> None:
    assert classify_user_history(0) == "NEW_USER"
    assert classify_user_history(1) == "BUILDING_HISTORY"
    assert classify_user_history(6) == "BUILDING_HISTORY"
    assert classify_user_history(7) == "ESTABLISHED_HISTORY"

    custom = Settings(
        _env_file=None,
        history_building_min_checkins=2,
        history_established_min_checkins=4,
    )
    assert (
        build_historical_memory_metadata(user_id="alice", records=[], settings=custom).history_state
        == "NEW_USER"
    )
    two_records = [
        _make_checkin_record(user_id="alice", checkin_id=f"c{i}") for i in range(2)
    ]
    meta_building = build_historical_memory_metadata(
        user_id="alice",
        records=two_records,
        settings=custom,
    )
    assert meta_building.history_state == "BUILDING_HISTORY"
    assert meta_building.historical_analysis_implemented is False

    four_records = [
        _make_checkin_record(user_id="alice", checkin_id=f"c{i}") for i in range(4)
    ]
    meta_established = build_historical_memory_metadata(
        user_id="alice",
        records=four_records,
        settings=custom,
    )
    assert meta_established.history_state == "ESTABLISHED_HISTORY"
    assert "does not prove a pattern" in meta_established.note

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            history_building_min_checkins=5,
            history_established_min_checkins=5,
        )
    with pytest.raises(ValidationError):
        HistoricalMemoryMetadata(
            user_id="alice",
            history_state="NEW_USER",
            total_checkins=0,
            historical_analysis_implemented=True,  # type: ignore[arg-type]
            note="Invalid.",
        )


def test_orchestrator_integrates_repositories_and_history_progression() -> None:
    store = InMemoryCheckInStore()
    profile_repo = InMemoryUserProfileRepository()
    rec_repo = InMemoryRecommendationRepository()
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        enable_recommendations=True,
        gemini_api_key="unit-test-placeholder",
        gemini_model="gemini-2.5-flash",
        history_building_min_checkins=1,
        history_established_min_checkins=2,
    )
    sdk_client = MagicMock()
    reflection_out = GeminiReflectionOutput(
        emotional_indicators=["tense"],
        reported_stress_indicators=["User reported feeling tense."],
        user_reported_facts=["Slept 5 hours."],
        observed_lifestyle_indicators=["Reduced sleep."],
        possible_stress_factors=["Short sleep may relate to tension."],
        evidence=["User wrote: 'Tense after 5 hours sleep.'"],
        missing_information=[],
        insufficient_evidence=False,
        explanation="User-reported facts: 5 hours sleep and feeling tense.",
    )
    rec_out = GeminiRecommendationOutput(
        recommendations=[
            GeminiRecommendationItem(
                category="sleep_routine",
                title="Wind-down cue",
                description="Step away from bright screens before sleep.",
                reason="Supports evening rest.",
                supporting_evidence=["Reported 5 hours of sleep."],
                duration_or_frequency="20 minutes tonight",
                expected_observation="Note next-day alertness.",
            )
        ],
        personalization_summary="Tailored to sleep routine.",
    )
    sdk_client.models.generate_content.side_effect = [
        SimpleNamespace(parsed=reflection_out, text="{}"),
        SimpleNamespace(parsed=rec_out, text="{}"),
        SimpleNamespace(parsed=reflection_out, text="{}"),
        SimpleNamespace(parsed=rec_out, text="{}"),
        SimpleNamespace(parsed=reflection_out, text="{}"),
        SimpleNamespace(parsed=rec_out, text="{}"),
    ]
    client = GeminiClient(settings=settings, sdk_client=sdk_client)
    orchestrator = TriggerLensOrchestrator(
        store=store,
        settings=settings,
        gemini_client=client,
        profile_repository=profile_repo,
        recommendation_repository=rec_repo,
    )

    payload = {"reflection": "Tense after 5 hours sleep.", "lifestyle": {"sleep_hours": 5}}
    r1 = orchestrator.run(payload, user_id="alice", run_id="run-1")
    r2 = orchestrator.run(payload, user_id="alice", run_id="run-2")
    r3 = orchestrator.run(payload, user_id="alice", run_id="run-3")

    assert r1.history_metadata is not None and r1.history_metadata.history_state == "NEW_USER"
    assert (
        r2.history_metadata is not None
        and r2.history_metadata.history_state == "BUILDING_HISTORY"
    )
    assert (
        r3.history_metadata is not None
        and r3.history_metadata.history_state == "ESTABLISHED_HISTORY"
    )
    assert store.count_by_user(user_id="alice") == 3
    assert len(rec_repo.list_by_user(user_id="alice")) == 3

    alice_profile = profile_repo.get(user_id="alice")
    assert alice_profile is not None
    assert alice_profile.checkin_count == 3
    assert alice_profile.history_state == "ESTABLISHED_HISTORY"


def test_concurrent_repository_and_orchestrator_access_is_consistent() -> None:
    store = InMemoryCheckInStore()
    profile_repo = InMemoryUserProfileRepository()
    orchestrator = TriggerLensOrchestrator(
        store=store,
        settings=Settings(_env_file=None, llm_provider=None, enable_recommendations=False),
        profile_repository=profile_repo,
    )

    def _submit(index: int) -> None:
        uid = "alice" if index % 2 == 0 else "bob"
        orchestrator.run(
            {"reflection": f"Check-in {index} felt busy.", "stress_level": 5},
            user_id=uid,
            run_id=f"run-{index}",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_submit, range(20)))

    assert store.count_by_user(user_id="alice") == 10
    assert store.count_by_user(user_id="bob") == 10
    alice_profile = profile_repo.get(user_id="alice")
    bob_profile = profile_repo.get(user_id="bob")
    assert alice_profile is not None and alice_profile.checkin_count == 10
    assert bob_profile is not None and bob_profile.checkin_count == 10
