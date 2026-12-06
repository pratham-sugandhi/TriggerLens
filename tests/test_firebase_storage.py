"""Automated tests for Phase 3.2 Firebase RTDB integration (mocked + optional emulator)."""

import copy
import logging
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import firebase_admin
import pytest
from firebase_admin import db as firebase_db
from firebase_admin import exceptions as firebase_exceptions

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.config.settings import DEFAULT_FIREBASE_DATABASE_URL, Settings
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.recommendations import ActivityRecommendation, RecommendationPlan
from triggerlens.schemas.storage import (
    CheckInRecord,
    DataProvenance,
    RecommendationFeedback,
    RecommendationRecord,
    ReflectionAnalysisRecord,
    UserProfile,
)
from triggerlens.services.reflection_analysis import analyze_reflection
from triggerlens.storage import (
    CheckInRepository,
    FirebaseCheckInRepository,
    FirebaseRealtimeDatabase,
    FirebaseRecommendationRepository,
    FirebaseUserProfileRepository,
    RecommendationRepository,
    StorageAuthenticationError,
    StorageConfigurationError,
    StorageConflictError,
    StorageConnectionError,
    StorageInitializationError,
    StorageNotFoundError,
    StorageOperationError,
    StorageSerializationError,
    StorageTimeoutError,
    UserProfileRepository,
    create_storage_repositories,
    initialize_firebase_app,
)
from triggerlens.storage.errors import map_firebase_exception


class FakeFirebaseQuery:
    """In-memory query simulator supporting RTDB ordering/range/limit methods."""

    def __init__(
        self,
        snapshot: Any,
        *,
        order_child: str | None = None,
        start_val: Any = None,
        end_val: Any = None,
        limit_last: int | None = None,
    ) -> None:
        self._snapshot = snapshot
        self._order_child = order_child
        self._start_val = start_val
        self._end_val = end_val
        self._limit_last = limit_last

    def start_at(self, value: Any) -> "FakeFirebaseQuery":
        return FakeFirebaseQuery(
            self._snapshot,
            order_child=self._order_child,
            start_val=value,
            end_val=self._end_val,
            limit_last=self._limit_last,
        )

    def end_at(self, value: Any) -> "FakeFirebaseQuery":
        return FakeFirebaseQuery(
            self._snapshot,
            order_child=self._order_child,
            start_val=self._start_val,
            end_val=value,
            limit_last=self._limit_last,
        )

    def limit_to_last(self, limit: int) -> "FakeFirebaseQuery":
        return FakeFirebaseQuery(
            self._snapshot,
            order_child=self._order_child,
            start_val=self._start_val,
            end_val=self._end_val,
            limit_last=limit,
        )

    def get(self) -> Any:
        if not isinstance(self._snapshot, dict):
            return copy.deepcopy(self._snapshot)
        items = list(self._snapshot.items())
        if self._order_child:
            items.sort(key=lambda kv: (kv[1] or {}).get(self._order_child, ""))
            if self._start_val is not None:
                items = [
                    kv
                    for kv in items
                    if str((kv[1] or {}).get(self._order_child, "")) >= str(self._start_val)
                ]
            if self._end_val is not None:
                items = [
                    kv
                    for kv in items
                    if str((kv[1] or {}).get(self._order_child, "")) <= str(self._end_val)
                ]
        if self._limit_last is not None:
            items = items[-self._limit_last :]
        return {k: copy.deepcopy(v) for k, v in items}


class FakeFirebaseReference:
    """In-memory `firebase_admin.db.Reference` stand-in backed by a shared dict tree."""

    def __init__(self, tree: dict[str, Any], parts: tuple[str, ...] = ()) -> None:
        self._tree = tree
        self._parts = parts

    def child(self, path: str) -> "FakeFirebaseReference":
        extra = tuple(segment for segment in path.strip("/").split("/") if segment)
        return FakeFirebaseReference(self._tree, (*self._parts, *extra))

    def _get_raw(self) -> Any:
        node: Any = self._tree
        for part in self._parts:
            if not isinstance(node, dict) or part not in node:
                return None
            node = node[part]
        return copy.deepcopy(node)

    def _set_raw(self, value: Any) -> None:
        if not self._parts:
            self._tree.clear()
            if isinstance(value, dict):
                self._tree.update(copy.deepcopy(value))
            return
        node = self._tree
        for part in self._parts[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        if value is None:
            node.pop(self._parts[-1], None)
        else:
            node[self._parts[-1]] = copy.deepcopy(value)

    def get(self) -> Any:
        return self._get_raw()

    def set(self, value: Any) -> None:
        self._set_raw(value)

    def delete(self) -> None:
        self._set_raw(None)

    def transaction(self, transaction_update: Any) -> Any:
        current = self._get_raw()
        new_value = transaction_update(current)
        self._set_raw(new_value)
        return copy.deepcopy(new_value)

    def order_by_child(self, child_key: str) -> FakeFirebaseQuery:
        return FakeFirebaseQuery(self._get_raw(), order_child=child_key)


def _firebase_settings(
    *,
    credentials_path: str | None = None,
    database_url: str | None = DEFAULT_FIREBASE_DATABASE_URL,
) -> Settings:
    return Settings(
        _env_file=None,
        storage_backend="firebase",
        firebase_database_url=database_url,
        firebase_credentials_path=credentials_path,
        firebase_timeout_seconds=10.0,
        firebase_app_name="test-triggerlens",
        llm_provider=None,
        enable_recommendations=False,
    )


def _make_record(
    *,
    user_id: str = "alice",
    checkin_id: str = "chk-1",
    run_id: str | None = "run-1",
    created_at: datetime | None = None,
    include_recommendations: bool = False,
) -> CheckInRecord:
    ts = created_at or datetime(2026, 12, 6, 10, 0, tzinfo=UTC)
    checkin = CheckInInput.model_validate(
        {
            "reflection": "Feeling overwhelmed by work deadlines.",
            "stress_level": 7,
            "lifestyle": {"sleep_hours": 5.5, "workload": "high"},
        }
    )
    analysis = analyze_reflection(checkin)
    prov = DataProvenance(source=analysis.source, is_mock=analysis.is_mock, run_id=run_id)
    rec_record = None
    if include_recommendations:
        plan = RecommendationPlan(
            recommendations=[
                ActivityRecommendation(
                    recommendation_id=f"rec-{checkin_id}",
                    category="short_breaks",
                    title="5-minute break",
                    description="Step away from the desk.",
                    reason="Brief reset.",
                    supporting_evidence=["Reported high workload."],
                    duration_or_frequency="5 minutes",
                    expected_observation="Notice tension.",
                )
            ],
            personalization_summary="Tailored mock plan.",
            is_mock=True,
            source="deterministic_mock",
        )
        rec_record = RecommendationRecord(
            record_id=f"recrec-{checkin_id}",
            checkin_id=checkin_id,
            user_id=user_id,
            created_at=ts,
            plan=plan,
            provenance=prov,
        )
    return CheckInRecord(
        checkin_id=checkin_id,
        user_id=user_id,
        run_id=run_id,
        created_at=ts,
        checkin=checkin,
        stress_level=7,
        analysis_record=ReflectionAnalysisRecord(
            checkin_id=checkin_id,
            user_id=user_id,
            created_at=ts,
            analysis=analysis,
            provenance=prov,
        ),
        recommendation_record=rec_record,
        provenance=prov,
    )


def test_firebase_init_rejects_missing_or_invalid_credentials_and_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FIREBASE_DATABASE_EMULATOR_HOST", raising=False)

    with pytest.raises(StorageConfigurationError, match="FIREBASE_CREDENTIALS_PATH"):
        initialize_firebase_app(_firebase_settings(credentials_path=None))

    with pytest.raises(StorageConfigurationError, match="existing service-account"):
        initialize_firebase_app(
            _firebase_settings(credentials_path=str(tmp_path / "missing.json"))
        )

    bad_json = tmp_path / "invalid-service-account.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(StorageAuthenticationError, match="credentials"):
        initialize_firebase_app(_firebase_settings(credentials_path=str(bad_json)))

    with pytest.raises(StorageConfigurationError, match="FIREBASE_DATABASE_URL"):
        initialize_firebase_app(_firebase_settings(database_url="not-a-url"))


def test_firebase_init_avoids_duplicate_app_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_app = MagicMock()
    calls = {"init": 0}
    apps: dict[str, Any] = {}

    def _get_app(name: str = "[DEFAULT]") -> Any:
        if name not in apps:
            raise ValueError("not initialized")
        return apps[name]

    def _init_app(credential=None, options=None, name="[DEFAULT]") -> Any:
        calls["init"] += 1
        assert options["databaseURL"] == DEFAULT_FIREBASE_DATABASE_URL
        assert options["httpTimeout"] == 10.0
        apps[name] = fake_app
        return fake_app

    monkeypatch.setattr(firebase_admin, "get_app", _get_app)
    monkeypatch.setattr(firebase_admin, "initialize_app", _init_app)

    settings = _firebase_settings()
    first = initialize_firebase_app(settings, credential=MagicMock())
    second = initialize_firebase_app(settings, credential=MagicMock())

    assert first is fake_app
    assert second is fake_app
    assert calls["init"] == 1


def test_firebase_init_failure_propagates_without_memory_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FIREBASE_DATABASE_EMULATOR_HOST", raising=False)
    settings = _firebase_settings(credentials_path=None)

    with pytest.raises(StorageConfigurationError):
        create_storage_repositories(settings)

    with pytest.raises(StorageConfigurationError):
        TriggerLensOrchestrator(settings=settings)


def test_firebase_repositories_persist_json_structure_and_enforce_isolation() -> None:
    tree: dict[str, Any] = {}
    root = FakeFirebaseReference(tree)
    bundle = create_storage_repositories(_firebase_settings(), firebase_root_reference=root)

    assert bundle.backend == "firebase"
    assert isinstance(bundle.checkin_store, CheckInRepository)
    assert isinstance(bundle.profile_repository, UserProfileRepository)
    assert isinstance(bundle.recommendation_repository, RecommendationRepository)

    alice_rec = _make_record(
        user_id="alice",
        checkin_id="chk-a1",
        run_id="run-a1",
        include_recommendations=True,
    )
    bob_rec = _make_record(
        user_id="bob",
        checkin_id="chk-b1",
        run_id="run-a1",
        include_recommendations=True,
    )

    bundle.checkin_store.save_record(alice_rec)
    bundle.checkin_store.save_record(bob_rec)

    assert "users" in tree
    assert "chk-a1" in tree["users"]["alice"]["checkins"]
    assert "run-a1" in tree["users"]["alice"]["run_index"]
    assert "history_metadata" in tree["users"]["alice"]
    assert isinstance(tree["users"]["alice"]["checkins"]["chk-a1"]["created_at"], str)

    # User isolation: Bob cannot retrieve Alice's check-in.
    assert bundle.checkin_store.get_by_id(user_id="bob", checkin_id="chk-a1") is None
    assert bundle.checkin_store.get_by_id(user_id="alice", checkin_id="chk-a1") is not None
    assert bundle.checkin_store.get_by_run_id(user_id="alice", run_id="run-a1").checkin_id == (
        "chk-a1"
    )  # type: ignore[union-attr]
    assert bundle.checkin_store.get_by_run_id(user_id="bob", run_id="run-a1").checkin_id == (
        "chk-b1"
    )  # type: ignore[union-attr]

    # Duplicate (user_id, run_id) prevention.
    dup = _make_record(user_id="alice", checkin_id="chk-a2", run_id="run-a1")
    saved_dup = bundle.checkin_store.save_record(dup)
    assert saved_dup.checkin_id == "chk-a1"
    assert bundle.checkin_store.count_by_user(user_id="alice") == 1

    # Recommendations & feedback ownership validation.
    assert alice_rec.recommendation_record is not None
    bundle.recommendation_repository.save_recommendation_record(alice_rec.recommendation_record)
    assert (
        bundle.recommendation_repository.save_recommendation_record(
            alice_rec.recommendation_record
        ).record_id
        == alice_rec.recommendation_record.record_id
    )
    assert (
        bundle.recommendation_repository.get_for_checkin(
            user_id="bob",
            checkin_id="chk-a1",
        )
        is None
    )

    with pytest.raises(StorageNotFoundError):
        bundle.recommendation_repository.record_feedback(
            RecommendationFeedback(
                recommendation_id="rec-chk-a1",
                checkin_id="chk-a1",
                user_id="bob",
                user_action_status="completed",
            )
        )
    with pytest.raises(StorageNotFoundError):
        bundle.recommendation_repository.record_feedback(
            RecommendationFeedback(
                recommendation_id="wrong-rec-id",
                checkin_id="chk-a1",
                user_id="alice",
                user_action_status="completed",
            )
        )

    fb = bundle.recommendation_repository.record_feedback(
        RecommendationFeedback(
            recommendation_id="rec-chk-a1",
            checkin_id="chk-a1",
            user_id="alice",
            user_action_status="completed",
            feedback="Felt calmer afterwards.",
            observed_stress_after_activity=4,
        )
    )
    assert len(
        bundle.recommendation_repository.list_feedback_for_checkin(
            user_id="alice",
            checkin_id="chk-a1",
        )
    ) == 1
    assert fb.observed_stress_after_activity == 4

    # Profile operations.
    updated_profile = bundle.profile_repository.record_checkin_activity(
        user_id="alice",
        checkin_at=alice_rec.created_at,
        history_state="BUILDING_HISTORY",
        checkin_count=1,
    )
    assert isinstance(updated_profile, UserProfile)
    assert bundle.profile_repository.get(user_id="alice").checkin_count == 1  # type: ignore[union-attr]
    assert bundle.profile_repository.get(user_id="bob") is None


def test_firebase_date_range_and_limit_queries() -> None:
    tree: dict[str, Any] = {}
    root = FakeFirebaseReference(tree)
    repo = FirebaseCheckInRepository(FirebaseRealtimeDatabase(root_reference=root))

    t1 = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 3, 12, 30, 0, 500000, tzinfo=UTC)
    t3 = datetime(2026, 12, 5, 18, 0, tzinfo=UTC)

    repo.save_record(_make_record(user_id="alice", checkin_id="c1", run_id="r1", created_at=t1))
    repo.save_record(_make_record(user_id="alice", checkin_id="c2", run_id="r2", created_at=t2))
    repo.save_record(_make_record(user_id="alice", checkin_id="c3", run_id="r3", created_at=t3))

    last_two = repo.list_by_user(user_id="alice", limit=2)
    assert [r.checkin_id for r in last_two] == ["c2", "c3"]

    window = repo.list_by_date_range(
        user_id="alice",
        start=datetime(2026, 12, 2, 0, 0, tzinfo=UTC),
        end=datetime(2026, 12, 5, 18, 0, tzinfo=UTC),
    )
    assert [r.checkin_id for r in window] == ["c2", "c3"]


def test_firebase_corrupt_data_and_sdk_errors_map_cleanly() -> None:
    tree: dict[str, Any] = {"users": {"alice": {"checkins": {"bad": {"not": "valid"}}}}}
    root = FakeFirebaseReference(tree)
    repo = FirebaseCheckInRepository(FirebaseRealtimeDatabase(root_reference=root))

    with pytest.raises(StorageSerializationError):
        repo.get_by_id(user_id="alice", checkin_id="bad")

    with pytest.raises(StorageAuthenticationError):
        map_firebase_exception(
            firebase_exceptions.PermissionDeniedError("denied"),
            operation="test",
        )
    with pytest.raises(StorageTimeoutError):
        map_firebase_exception(
            firebase_exceptions.DeadlineExceededError("timeout"),
            operation="test",
        )
    with pytest.raises(StorageConnectionError):
        map_firebase_exception(
            firebase_exceptions.UnavailableError("down"),
            operation="test",
        )
    with pytest.raises(StorageConflictError):
        map_firebase_exception(
            firebase_db.TransactionAbortedError("aborted"),
            operation="test",
        )
    with pytest.raises(StorageOperationError):
        map_firebase_exception(
            firebase_exceptions.InternalError("internal"),
            operation="test",
        )


def test_orchestrator_works_with_firebase_backend_and_surfaces_storage_failures(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tree: dict[str, Any] = {}
    root = FakeFirebaseReference(tree)
    settings = Settings(
        _env_file=None,
        storage_backend="firebase",
        firebase_database_url=DEFAULT_FIREBASE_DATABASE_URL,
        llm_provider=None,
        enable_recommendations=True,
    )
    orchestrator = TriggerLensOrchestrator(settings=settings, firebase_root_reference=root)

    res = orchestrator.run(
        {
            "reflection": "Felt overwhelmed by deadlines and slept 5 hours.",
            "stress_level": 8,
            "lifestyle": {"sleep_hours": 5, "workload": "high"},
        },
        user_id="alice",
        run_id="run-fb-1",
    )

    assert res.status == "complete"
    assert res.stored is True
    assert res.storage_backend == "firebase"
    assert res.storage_error is None
    assert "alice" in tree["users"]
    assert len(tree["users"]["alice"]["checkins"]) == 1
    assert len(tree["users"]["alice"]["recommendations"]) == 1
    assert tree["users"]["alice"]["profile"]["checkin_count"] == 1

    # Storage failure mid-run must be visible and never log reflection text.
    failing_root = MagicMock()
    failing_ref = MagicMock()
    failing_ref.order_by_child.return_value.get.side_effect = (
        firebase_exceptions.UnavailableError("connection lost")
    )
    failing_root.child.return_value = failing_ref

    failing_orchestrator = TriggerLensOrchestrator(
        settings=settings,
        firebase_root_reference=failing_root,
    )
    private_text = "Sensitive personal reflection that must never be logged."
    with caplog.at_level(logging.DEBUG, logger="triggerlens"):
        failed = failing_orchestrator.run({"reflection": private_text}, user_id="alice")

    assert failed.status == "storage_failed"
    assert failed.stored is False
    assert failed.storage_error is not None
    assert failed.error_metadata is not None
    assert failed.error_metadata.failed_node == "storage"
    assert private_text not in caplog.text


def test_in_memory_and_firebase_implement_same_initialization_contract() -> None:
    memory_bundle = create_storage_repositories(Settings(_env_file=None, storage_backend="memory"))
    assert memory_bundle.backend == "memory"

    with pytest.raises(StorageInitializationError):
        FirebaseRealtimeDatabase(app=None, root_reference=None)

    with pytest.raises(ValueError, match="user_id"):
        FirebaseUserProfileRepository(
            FirebaseRealtimeDatabase(root_reference=FakeFirebaseReference({}))
        ).get(user_id="bad/id")
    # Note: validate_identifier raises ValueError for invalid IDs.
    with pytest.raises(ValueError):
        FirebaseRecommendationRepository(
            FirebaseRealtimeDatabase(root_reference=FakeFirebaseReference({}))
        ).list_by_user(user_id="bad/id")


def test_concurrent_duplicate_checkin_claim_raises_conflict_and_never_writes_second_record() -> (
    None
):
    tree: dict[str, Any] = {}
    winner_claimed = threading.Event()
    loser_checked = threading.Event()
    lock = threading.Lock()

    class CoordinatedRef(FakeFirebaseReference):
        def child(self, path: str) -> "CoordinatedRef":
            extra = tuple(segment for segment in path.strip("/").split("/") if segment)
            return CoordinatedRef(self._tree, (*self._parts, *extra))

        def transaction(self, transaction_update: Any) -> Any:
            if self._parts == ("users", "alice", "checkins", "chk-winner"):
                winner_claimed.set()
                assert loser_checked.wait(timeout=2.0)
            with lock:
                return super().transaction(transaction_update)

        def get(self) -> Any:
            with lock:
                return super().get()

    root = CoordinatedRef(tree)
    repo = FirebaseCheckInRepository(FirebaseRealtimeDatabase(root_reference=root))
    winner = _make_record(user_id="alice", checkin_id="chk-winner", run_id="run-race")
    loser = _make_record(user_id="alice", checkin_id="chk-loser", run_id="run-race")

    results: list[Any] = []
    errors: list[BaseException] = []

    def _run_winner() -> None:
        try:
            results.append(repo.save_record(winner))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    thread = threading.Thread(target=_run_winner)
    thread.start()

    assert winner_claimed.wait(timeout=2.0)
    try:
        with pytest.raises(StorageConflictError, match="Concurrent duplicate check-in"):
            repo.save_record(loser)
    finally:
        loser_checked.set()
        thread.join(timeout=2.0)

    assert not errors
    assert len(results) == 1
    assert results[0].checkin_id == "chk-winner"
    assert list(tree["users"]["alice"]["checkins"].keys()) == ["chk-winner"]
    # Subsequent duplicate retry returns the committed winning record.
    retry = repo.save_record(loser)
    assert retry.checkin_id == "chk-winner"
    assert list(tree["users"]["alice"]["checkins"].keys()) == ["chk-winner"]


def test_concurrent_duplicate_recommendation_claim_raises_conflict_and_blocks_second_write() -> (
    None
):
    tree: dict[str, Any] = {}
    winner_claimed = threading.Event()
    loser_checked = threading.Event()
    lock = threading.Lock()

    class CoordinatedRef(FakeFirebaseReference):
        def child(self, path: str) -> "CoordinatedRef":
            extra = tuple(segment for segment in path.strip("/").split("/") if segment)
            return CoordinatedRef(self._tree, (*self._parts, *extra))

        def transaction(self, transaction_update: Any) -> Any:
            if self._parts == ("users", "alice", "recommendations", "recrec-winner"):
                winner_claimed.set()
                assert loser_checked.wait(timeout=2.0)
            with lock:
                return super().transaction(transaction_update)

        def get(self) -> Any:
            with lock:
                return super().get()

    root = CoordinatedRef(tree)
    repo = FirebaseRecommendationRepository(FirebaseRealtimeDatabase(root_reference=root))
    base_winner = _make_record(
        user_id="alice",
        checkin_id="chk-1",
        run_id="r1",
        include_recommendations=True,
    )
    assert base_winner.recommendation_record is not None
    winner = base_winner.recommendation_record.model_copy(update={"record_id": "recrec-winner"})
    loser = base_winner.recommendation_record.model_copy(update={"record_id": "recrec-loser"})

    results: list[Any] = []
    errors: list[BaseException] = []

    def _run_winner() -> None:
        try:
            results.append(repo.save_recommendation_record(winner))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    thread = threading.Thread(target=_run_winner)
    thread.start()

    assert winner_claimed.wait(timeout=2.0)
    try:
        with pytest.raises(StorageConflictError, match="Concurrent duplicate recommendation"):
            repo.save_recommendation_record(loser)
    finally:
        loser_checked.set()
        thread.join(timeout=2.0)

    assert not errors
    assert len(results) == 1
    assert results[0].record_id == "recrec-winner"
    assert list(tree["users"]["alice"]["recommendations"].keys()) == ["recrec-winner"]
    # Subsequent duplicate retry returns the committed winning recommendation record.
    retry = repo.save_recommendation_record(loser)
    assert retry.record_id == "recrec-winner"
    assert list(tree["users"]["alice"]["recommendations"].keys()) == ["recrec-winner"]


def test_checkin_write_failure_rolls_back_run_index_so_retry_succeeds() -> None:
    tree: dict[str, Any] = {}
    fail_once = {"flag": True}

    class FlakyCheckinRef(FakeFirebaseReference):
        def child(self, path: str) -> "FlakyCheckinRef":
            extra = tuple(segment for segment in path.strip("/").split("/") if segment)
            return FlakyCheckinRef(self._tree, (*self._parts, *extra))

        def transaction(self, transaction_update: Any) -> Any:
            if (
                fail_once["flag"]
                and self._parts == ("users", "alice", "checkins", "chk-fail")
            ):
                fail_once["flag"] = False
                raise firebase_exceptions.UnavailableError("temporary write failure")
            return super().transaction(transaction_update)

    repo = FirebaseCheckInRepository(
        FirebaseRealtimeDatabase(root_reference=FlakyCheckinRef(tree))
    )
    first_attempt = _make_record(user_id="alice", checkin_id="chk-fail", run_id="run-retry")
    with pytest.raises(StorageConnectionError):
        repo.save_record(first_attempt)

    # run_index claim must be rolled back so the retry succeeds cleanly.
    assert "run-retry" not in tree["users"]["alice"].get("run_index", {})

    retry_attempt = _make_record(user_id="alice", checkin_id="chk-ok", run_id="run-retry")
    saved = repo.save_record(retry_attempt)
    assert saved.checkin_id == "chk-ok"
    assert list(tree["users"]["alice"]["checkins"].keys()) == ["chk-ok"]


def test_history_metadata_failure_is_best_effort_and_preserves_saved_checkin(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tree: dict[str, Any] = {}

    class FailingMetadataRef(FakeFirebaseReference):
        def child(self, path: str) -> "FailingMetadataRef":
            extra = tuple(segment for segment in path.strip("/").split("/") if segment)
            return FailingMetadataRef(self._tree, (*self._parts, *extra))

        def set(self, value: Any) -> None:
            if self._parts == ("users", "alice", "history_metadata"):
                raise firebase_exceptions.UnavailableError("metadata write timed out")
            super().set(value)

    settings = Settings(
        _env_file=None,
        storage_backend="firebase",
        firebase_database_url=DEFAULT_FIREBASE_DATABASE_URL,
        llm_provider=None,
        enable_recommendations=False,
    )
    orchestrator = TriggerLensOrchestrator(
        settings=settings,
        firebase_root_reference=FailingMetadataRef(tree),
    )

    private_text = "Private reflection text must never leak in metadata logs."
    with caplog.at_level(logging.WARNING, logger="triggerlens"):
        result = orchestrator.run(
            {"reflection": private_text, "stress_level": 6},
            user_id="alice",
            run_id="run-meta-fail",
        )

    assert result.status == "complete"
    assert result.stored is True
    assert result.storage_error is None
    assert len(tree["users"]["alice"]["checkins"]) == 1
    assert "Best-effort history_metadata update failed" in caplog.text
    assert private_text not in caplog.text


def test_primary_checkin_write_failure_still_propagates_to_orchestrator() -> None:
    tree: dict[str, Any] = {}

    class FailingCheckinWriteRef(FakeFirebaseReference):
        def child(self, path: str) -> "FailingCheckinWriteRef":
            extra = tuple(segment for segment in path.strip("/").split("/") if segment)
            return FailingCheckinWriteRef(self._tree, (*self._parts, *extra))

        def transaction(self, transaction_update: Any) -> Any:
            if len(self._parts) == 4 and self._parts[2] == "checkins":
                raise firebase_exceptions.PermissionDeniedError("write denied")
            return super().transaction(transaction_update)

    settings = Settings(
        _env_file=None,
        storage_backend="firebase",
        firebase_database_url=DEFAULT_FIREBASE_DATABASE_URL,
        llm_provider=None,
        enable_recommendations=False,
    )
    orchestrator = TriggerLensOrchestrator(
        settings=settings,
        firebase_root_reference=FailingCheckinWriteRef(tree),
    )

    result = orchestrator.run(
        {"reflection": "Felt overwhelmed today.", "stress_level": 7},
        user_id="alice",
        run_id="run-perm-fail",
    )

    assert result.status == "storage_failed"
    assert result.stored is False
    assert result.storage_error is not None
    assert result.error_metadata is not None
    assert result.error_metadata.failed_node == "storage"
    assert result.error_metadata.error_type == "StorageAuthenticationError"
    assert "run-perm-fail" not in tree.get("users", {}).get("alice", {}).get("run_index", {})


@pytest.mark.skipif(
    not os.environ.get("FIREBASE_DATABASE_EMULATOR_HOST"),
    reason="FIREBASE_DATABASE_EMULATOR_HOST is not set",
)
def test_optional_firebase_emulator_round_trip() -> None:
    app_name = f"emulator-test-{uuid4().hex[:8]}"
    settings = Settings(
        _env_file=None,
        storage_backend="firebase",
        firebase_database_url="http://127.0.0.1:9000/?ns=triggerlens-test",
        firebase_app_name=app_name,
    )
    bundle = create_storage_repositories(settings)
    uid = f"emu-user-{uuid4().hex[:8]}"
    cid = f"emu-chk-{uuid4().hex[:8]}"
    record = _make_record(user_id=uid, checkin_id=cid, run_id=f"emu-run-{uuid4().hex[:8]}")

    bundle.checkin_store.save_record(record)
    fetched = bundle.checkin_store.get_by_id(user_id=uid, checkin_id=cid)
    assert fetched is not None
    assert fetched.checkin_id == cid
