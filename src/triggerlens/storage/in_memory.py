"""Thread-safe, user-scoped in-memory repository implementations.

Data stored here is temporary and process-local: all records are discarded when
the Python process exits. These implementations serve as replaceable Phase 3.1
stand-ins before persistent Firebase Realtime Database storage is added.
"""

from datetime import UTC, datetime
from threading import RLock
from uuid import uuid4

from triggerlens.schemas.analysis import ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput, UserPreferences
from triggerlens.schemas.recommendations import RecommendationPlan
from triggerlens.schemas.storage import (
    DEFAULT_USER_ID,
    CheckInRecord,
    DataProvenance,
    HistoryState,
    RecommendationFeedback,
    RecommendationRecord,
    ReflectionAnalysisRecord,
    StoredCheckIn,
    UserProfile,
    ensure_utc_datetime,
    validate_identifier,
)


def _validate_limit(limit: int | None) -> int | None:
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    return limit


class InMemoryUserProfileRepository:
    """Process-local, thread-safe implementation of `UserProfileRepository`."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._profiles: dict[str, UserProfile] = {}

    def get(self, *, user_id: str) -> UserProfile | None:
        """Return a copy of the profile for `user_id`, or `None` if missing."""
        uid = validate_identifier(user_id, "user_id")
        with self._lock:
            profile = self._profiles.get(uid)
            return profile.model_copy(deep=True) if profile is not None else None

    def upsert(self, profile: UserProfile) -> UserProfile:
        """Store or replace a validated user profile."""
        stored = profile.model_copy(deep=True)
        with self._lock:
            self._profiles[stored.user_id] = stored
            return stored.model_copy(deep=True)

    def record_checkin_activity(
        self,
        *,
        user_id: str,
        checkin_at: datetime,
        history_state: HistoryState,
        checkin_count: int,
        preferences: UserPreferences | None = None,
    ) -> UserProfile:
        """Create or update profile metadata after a completed check-in."""
        uid = validate_identifier(user_id, "user_id")
        ts = ensure_utc_datetime(checkin_at, "checkin_at")
        with self._lock:
            existing = self._profiles.get(uid)
            now = datetime.now(UTC)
            if existing is None:
                profile = UserProfile(
                    user_id=uid,
                    created_at=ts,
                    updated_at=max(ts, now),
                    preferences=(
                        preferences.model_copy(deep=True)
                        if preferences is not None
                        else UserPreferences()
                    ),
                    history_state=history_state,
                    checkin_count=checkin_count,
                    last_checkin_at=ts,
                )
            else:
                updated_prefs = (
                    preferences.model_copy(deep=True)
                    if preferences is not None
                    else existing.preferences.model_copy(deep=True)
                )
                profile = UserProfile(
                    user_id=uid,
                    created_at=existing.created_at,
                    updated_at=max(existing.created_at, ts, now),
                    preferences=updated_prefs,
                    history_state=history_state,
                    checkin_count=checkin_count,
                    last_checkin_at=(
                        max(existing.last_checkin_at, ts)
                        if existing.last_checkin_at is not None
                        else ts
                    ),
                )
            self._profiles[uid] = profile
            return profile.model_copy(deep=True)


class InMemoryCheckInStore:
    """Process-local, thread-safe `CheckInRepository` with Phase 1–2 compatibility."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._records: list[CheckInRecord] = []

    def save_record(self, record: CheckInRecord) -> CheckInRecord:
        """Store a `CheckInRecord` idempotently by `(user_id, run_id)` and `checkin_id`."""
        candidate = record.model_copy(deep=True)
        with self._lock:
            for existing in self._records:
                if existing.user_id != candidate.user_id:
                    continue
                if candidate.run_id is not None and existing.run_id == candidate.run_id:
                    return existing.model_copy(deep=True)
                if existing.checkin_id == candidate.checkin_id:
                    return existing.model_copy(deep=True)
            self._records.append(candidate)
            return candidate.model_copy(deep=True)

    def get_by_id(self, *, user_id: str, checkin_id: str) -> CheckInRecord | None:
        """Return a copy of the check-in only if it belongs to `user_id`."""
        uid = validate_identifier(user_id, "user_id")
        cid = validate_identifier(checkin_id, "checkin_id")
        with self._lock:
            for record in self._records:
                if record.user_id == uid and record.checkin_id == cid:
                    return record.model_copy(deep=True)
        return None

    def get_by_run_id(self, *, user_id: str, run_id: str) -> CheckInRecord | None:
        """Return a copy of the check-in matching `(user_id, run_id)`."""
        uid = validate_identifier(user_id, "user_id")
        rid = validate_identifier(run_id, "run_id")
        with self._lock:
            for record in self._records:
                if record.user_id == uid and record.run_id == rid:
                    return record.model_copy(deep=True)
        return None

    def list_by_user(
        self,
        *,
        user_id: str,
        limit: int | None = None,
    ) -> list[CheckInRecord]:
        """List check-ins for `user_id` sorted chronologically; `limit` takes most recent."""
        uid = validate_identifier(user_id, "user_id")
        validated_limit = _validate_limit(limit)
        with self._lock:
            scoped = [
                record.model_copy(deep=True)
                for record in self._records
                if record.user_id == uid
            ]
        scoped.sort(key=lambda item: item.created_at)
        if validated_limit is not None:
            return scoped[-validated_limit:]
        return scoped

    def list_by_date_range(
        self,
        *,
        user_id: str,
        start: datetime,
        end: datetime,
    ) -> list[CheckInRecord]:
        """List check-ins for `user_id` within inclusive UTC bounds `[start, end]`."""
        uid = validate_identifier(user_id, "user_id")
        start_utc = ensure_utc_datetime(start, "start")
        end_utc = ensure_utc_datetime(end, "end")
        if end_utc < start_utc:
            raise ValueError("end must not precede start")
        with self._lock:
            scoped = [
                record.model_copy(deep=True)
                for record in self._records
                if record.user_id == uid and start_utc <= record.created_at <= end_utc
            ]
        scoped.sort(key=lambda item: item.created_at)
        return scoped

    def count_by_user(self, *, user_id: str) -> int:
        """Count stored check-ins for `user_id`."""
        uid = validate_identifier(user_id, "user_id")
        with self._lock:
            return sum(1 for record in self._records if record.user_id == uid)

    def save(
        self,
        checkin: CheckInInput,
        analysis: ReflectionAnalysis,
        recommendation_plan: RecommendationPlan | None = None,
        *,
        run_id: str | None = None,
        user_id: str = DEFAULT_USER_ID,
        checkin_id: str | None = None,
        created_at: datetime | None = None,
        provenance: DataProvenance | None = None,
    ) -> StoredCheckIn:
        """Backward-compatible save returning `StoredCheckIn`."""
        uid = validate_identifier(user_id, "user_id")
        cid = (
            validate_identifier(checkin_id, "checkin_id")
            if checkin_id is not None
            else str(uuid4())
        )
        ts = ensure_utc_datetime(created_at, "created_at")
        resolved_provenance = (
            provenance
            if provenance is not None
            else DataProvenance(
                source=analysis.source,
                is_mock=analysis.is_mock,
                run_id=run_id,
            )
        )
        analysis_record = ReflectionAnalysisRecord(
            checkin_id=cid,
            user_id=uid,
            created_at=ts,
            analysis=analysis,
            provenance=resolved_provenance,
        )
        recommendation_record = (
            RecommendationRecord(
                checkin_id=cid,
                user_id=uid,
                created_at=ts,
                plan=recommendation_plan,
                provenance=DataProvenance(
                    source=recommendation_plan.source,
                    is_mock=recommendation_plan.is_mock,
                    run_id=run_id,
                ),
            )
            if recommendation_plan is not None
            else None
        )
        record = CheckInRecord(
            checkin_id=cid,
            user_id=uid,
            run_id=run_id,
            created_at=ts,
            checkin=checkin,
            stress_level=checkin.stress_level,
            analysis_record=analysis_record,
            recommendation_record=recommendation_record,
            provenance=resolved_provenance,
        )
        saved = self.save_record(record)
        return _to_stored_checkin(saved)

    def list_all(self) -> list[StoredCheckIn]:
        """Backward-compatible insertion-order view of all stored check-ins."""
        with self._lock:
            return [_to_stored_checkin(record) for record in self._records]


def _to_stored_checkin(record: CheckInRecord) -> StoredCheckIn:
    return StoredCheckIn(
        checkin_id=record.checkin_id,
        user_id=record.user_id,
        run_id=record.run_id,
        created_at=record.created_at,
        checkin=record.checkin.model_copy(deep=True),
        analysis=record.analysis.model_copy(deep=True),
        recommendation_plan=(
            record.recommendation_plan.model_copy(deep=True)
            if record.recommendation_plan is not None
            else None
        ),
        provenance=record.provenance.model_copy(deep=True),
    )


class InMemoryRecommendationRepository:
    """Process-local, thread-safe implementation of `RecommendationRepository`."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._records: list[RecommendationRecord] = []
        self._feedback: list[RecommendationFeedback] = []

    def save_recommendation_record(
        self,
        record: RecommendationRecord,
    ) -> RecommendationRecord:
        """Save one recommendation record idempotently by `(user_id, checkin_id)`."""
        candidate = record.model_copy(deep=True)
        with self._lock:
            for existing in self._records:
                if (
                    existing.user_id == candidate.user_id
                    and existing.checkin_id == candidate.checkin_id
                ):
                    return existing.model_copy(deep=True)
            self._records.append(candidate)
            return candidate.model_copy(deep=True)

    def get_for_checkin(
        self,
        *,
        user_id: str,
        checkin_id: str,
    ) -> RecommendationRecord | None:
        """Return recommendations belonging to `(user_id, checkin_id)`."""
        uid = validate_identifier(user_id, "user_id")
        cid = validate_identifier(checkin_id, "checkin_id")
        with self._lock:
            for record in self._records:
                if record.user_id == uid and record.checkin_id == cid:
                    return record.model_copy(deep=True)
        return None

    def list_by_user(
        self,
        *,
        user_id: str,
        limit: int | None = None,
    ) -> list[RecommendationRecord]:
        """List recommendation records for `user_id` sorted chronologically."""
        uid = validate_identifier(user_id, "user_id")
        validated_limit = _validate_limit(limit)
        with self._lock:
            scoped = [
                record.model_copy(deep=True)
                for record in self._records
                if record.user_id == uid
            ]
        scoped.sort(key=lambda item: item.created_at)
        if validated_limit is not None:
            return scoped[-validated_limit:]
        return scoped

    def record_feedback(
        self,
        feedback: RecommendationFeedback,
    ) -> RecommendationFeedback:
        """Store feedback for an existing recommendation owned by the same user."""
        candidate = feedback.model_copy(deep=True)
        with self._lock:
            matching_record = next(
                (
                    rec
                    for rec in self._records
                    if rec.user_id == candidate.user_id and rec.checkin_id == candidate.checkin_id
                ),
                None,
            )
            if matching_record is None:
                raise ValueError(
                    "Cannot record feedback: no matching recommendation record found for "
                    "this user and check-in"
                )
            known_rec_ids = {
                item.recommendation_id for item in matching_record.plan.recommendations
            }
            if candidate.recommendation_id not in known_rec_ids:
                raise ValueError(
                    "Cannot record feedback: recommendation_id does not belong to this check-in"
                )
            for existing in self._feedback:
                if (
                    existing.user_id == candidate.user_id
                    and existing.feedback_id == candidate.feedback_id
                ):
                    return existing.model_copy(deep=True)
            self._feedback.append(candidate)
            return candidate.model_copy(deep=True)

    def list_feedback_for_checkin(
        self,
        *,
        user_id: str,
        checkin_id: str,
    ) -> list[RecommendationFeedback]:
        """List feedback entries scoped strictly to `(user_id, checkin_id)`."""
        uid = validate_identifier(user_id, "user_id")
        cid = validate_identifier(checkin_id, "checkin_id")
        with self._lock:
            return [
                item.model_copy(deep=True)
                for item in self._feedback
                if item.user_id == uid and item.checkin_id == cid
            ]
