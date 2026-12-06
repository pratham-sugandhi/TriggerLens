"""Firebase Realtime Database repository implementations for Phase 3.2.

Enforces backend user-scoping, JSON-safe Pydantic serialization, atomic
transactions for idempotency and concurrent writes, and normalized errors.
"""

import logging
from datetime import UTC, datetime
from typing import Any

from triggerlens.config.settings import Settings, get_settings
from triggerlens.schemas.checkin import UserPreferences
from triggerlens.schemas.storage import (
    CheckInRecord,
    HistoricalMemoryMetadata,
    HistoryState,
    RecommendationFeedback,
    RecommendationRecord,
    UserProfile,
    ensure_utc_datetime,
    validate_identifier,
)
from triggerlens.services.history_classification import build_historical_memory_metadata
from triggerlens.storage.errors import (
    StorageConflictError,
    StorageNotFoundError,
    StorageSerializationError,
    map_firebase_exception,
)
from triggerlens.storage.firebase_client import FirebaseRealtimeDatabase

logger = logging.getLogger(__name__)


def _validate_limit(limit: int | None) -> int | None:
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    return limit


def _normalize_snapshot_values(snapshot: Any) -> list[Any]:
    if snapshot is None:
        return []
    if isinstance(snapshot, dict):
        return list(snapshot.values())
    if isinstance(snapshot, list):
        return [item for item in snapshot if item is not None]
    raise StorageSerializationError("Unexpected Firebase snapshot container type.")


class FirebaseUserProfileRepository:
    """Firebase Realtime Database implementation of `UserProfileRepository`."""

    def __init__(self, database: FirebaseRealtimeDatabase) -> None:
        self._db = database

    def _profile_ref(self, user_id: str) -> Any:
        uid = validate_identifier(user_id, "user_id")
        return self._db.reference(f"users/{uid}/profile")

    def _history_metadata_ref(self, user_id: str) -> Any:
        uid = validate_identifier(user_id, "user_id")
        return self._db.reference(f"users/{uid}/history_metadata")

    def get(self, *, user_id: str) -> UserProfile | None:
        """Return the profile for `user_id`, or `None` if absent."""
        uid = validate_identifier(user_id, "user_id")
        try:
            raw = self._profile_ref(uid).get()
            if raw is None:
                return None
            profile = UserProfile.model_validate(raw)
        except Exception as exc:
            map_firebase_exception(exc, operation="get_user_profile")

        if profile.user_id != uid:
            raise StorageSerializationError("Stored profile user_id mismatch.")
        return profile

    def upsert(self, profile: UserProfile) -> UserProfile:
        """Create or update one user's profile."""
        candidate = profile.model_copy(deep=True)
        payload = candidate.model_dump(mode="json")
        try:
            self._profile_ref(candidate.user_id).set(payload)
        except Exception as exc:
            map_firebase_exception(exc, operation="upsert_user_profile")
        return candidate

    def record_checkin_activity(
        self,
        *,
        user_id: str,
        checkin_at: datetime,
        history_state: HistoryState,
        checkin_count: int,
        preferences: UserPreferences | None = None,
    ) -> UserProfile:
        """Atomically update profile activity metadata via a Firebase transaction."""
        uid = validate_identifier(user_id, "user_id")
        ts = ensure_utc_datetime(checkin_at, "checkin_at")
        now = datetime.now(UTC)

        def _update_profile(current: Any) -> dict[str, Any]:
            if current is None:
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
                existing = UserProfile.model_validate(current)
                if existing.user_id != uid:
                    raise StorageSerializationError("Stored profile user_id mismatch.")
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
                    checkin_count=max(existing.checkin_count, checkin_count),
                    last_checkin_at=(
                        max(existing.last_checkin_at, ts)
                        if existing.last_checkin_at is not None
                        else ts
                    ),
                )
            return profile.model_dump(mode="json")

        try:
            updated_raw = self._profile_ref(uid).transaction(_update_profile)
            return UserProfile.model_validate(updated_raw)
        except Exception as exc:
            map_firebase_exception(exc, operation="record_checkin_activity")

    def save_history_metadata(self, metadata: HistoricalMemoryMetadata) -> HistoricalMemoryMetadata:
        """Persist `users/{user_id}/history_metadata` for inspection."""
        candidate = metadata.model_copy(deep=True)
        try:
            self._history_metadata_ref(candidate.user_id).set(candidate.model_dump(mode="json"))
        except Exception as exc:
            map_firebase_exception(exc, operation="save_history_metadata")
        return candidate


class FirebaseCheckInRepository:
    """Firebase Realtime Database implementation of `CheckInRepository`."""

    def __init__(
        self,
        database: FirebaseRealtimeDatabase,
        *,
        settings: Settings | None = None,
    ) -> None:
        self._db = database
        self._settings = settings if settings is not None else get_settings()

    def _checkins_ref(self, user_id: str) -> Any:
        uid = validate_identifier(user_id, "user_id")
        return self._db.reference(f"users/{uid}/checkins")

    def _checkin_ref(self, user_id: str, checkin_id: str) -> Any:
        uid = validate_identifier(user_id, "user_id")
        cid = validate_identifier(checkin_id, "checkin_id")
        return self._db.reference(f"users/{uid}/checkins/{cid}")

    def _run_index_ref(self, user_id: str, run_id: str) -> Any:
        uid = validate_identifier(user_id, "user_id")
        rid = validate_identifier(run_id, "run_id")
        return self._db.reference(f"users/{uid}/run_index/{rid}")

    def _history_metadata_ref(self, user_id: str) -> Any:
        uid = validate_identifier(user_id, "user_id")
        return self._db.reference(f"users/{uid}/history_metadata")

    def save_record(self, record: CheckInRecord) -> CheckInRecord:
        """Save `CheckInRecord` idempotently by `(user_id, run_id)` and `checkin_id`."""
        candidate = record.model_copy(deep=True)
        uid = candidate.user_id
        claimed_run_index = False

        if candidate.run_id is not None:
            run_ref = self._run_index_ref(uid, candidate.run_id)
            holder: dict[str, Any] = {"claimed": False, "existing_checkin_id": None}

            def _claim_run_id(current: Any) -> dict[str, Any]:
                if current is not None:
                    holder["claimed"] = False
                    if isinstance(current, dict):
                        holder["existing_checkin_id"] = current.get("checkin_id")
                    return current
                holder["claimed"] = True
                holder["existing_checkin_id"] = candidate.checkin_id
                return {
                    "checkin_id": candidate.checkin_id,
                    "created_at": candidate.created_at.isoformat(),
                }

            try:
                index_val = run_ref.transaction(_claim_run_id)
            except Exception as exc:
                map_firebase_exception(exc, operation="claim_run_id")

            claimed_run_index = bool(holder["claimed"])
            existing_id = holder["existing_checkin_id"]
            if not claimed_run_index and isinstance(index_val, dict):
                existing_id = index_val.get("checkin_id", existing_id)

            if not claimed_run_index:
                if existing_id:
                    existing = self.get_by_id(user_id=uid, checkin_id=str(existing_id))
                    if existing is not None:
                        return existing
                raise StorageConflictError(
                    "Concurrent duplicate check-in write in progress; "
                    "winning record is not yet readable."
                )

        payload = candidate.model_dump(mode="json")
        checkin_ref = self._checkin_ref(uid, candidate.checkin_id)
        write_state = {"already_existed": False}

        def _write_checkin_once(current: Any) -> dict[str, Any]:
            if current is not None:
                write_state["already_existed"] = True
                return current
            write_state["already_existed"] = False
            return payload

        try:
            stored_raw = checkin_ref.transaction(_write_checkin_once)
            stored_record = CheckInRecord.model_validate(stored_raw)
        except Exception as exc:
            if claimed_run_index and candidate.run_id is not None:
                try:
                    self._run_index_ref(uid, candidate.run_id).delete()
                except Exception:
                    pass
            map_firebase_exception(exc, operation="save_checkin")

        if stored_record.user_id != uid:
            raise StorageSerializationError("Stored check-in user_id mismatch.")

        self._update_history_metadata_best_effort(uid)
        return stored_record

    def _update_history_metadata_best_effort(self, user_id: str) -> None:
        try:
            records = self.list_by_user(user_id=user_id)
            metadata = build_historical_memory_metadata(
                user_id=user_id,
                records=records,
                settings=self._settings,
            )
            self._history_metadata_ref(user_id).set(metadata.model_dump(mode="json"))
        except Exception as exc:
            logger.warning(
                "Best-effort history_metadata update failed (%s)",
                type(exc).__name__,
            )

    def get_by_id(self, *, user_id: str, checkin_id: str) -> CheckInRecord | None:
        """Return a check-in only if it belongs to `user_id`."""
        uid = validate_identifier(user_id, "user_id")
        cid = validate_identifier(checkin_id, "checkin_id")
        try:
            raw = self._checkin_ref(uid, cid).get()
            if raw is None:
                return None
            record = CheckInRecord.model_validate(raw)
        except Exception as exc:
            map_firebase_exception(exc, operation="get_checkin_by_id")

        if record.user_id != uid:
            raise StorageSerializationError("Stored check-in user_id mismatch.")
        return record

    def get_by_run_id(self, *, user_id: str, run_id: str) -> CheckInRecord | None:
        """Return a check-in matching `(user_id, run_id)`, if present."""
        uid = validate_identifier(user_id, "user_id")
        rid = validate_identifier(run_id, "run_id")
        try:
            index_raw = self._run_index_ref(uid, rid).get()
        except Exception as exc:
            map_firebase_exception(exc, operation="get_checkin_by_run_id")

        if not isinstance(index_raw, dict):
            return None
        checkin_id = index_raw.get("checkin_id")
        if not isinstance(checkin_id, str) or not checkin_id.strip():
            return None
        return self.get_by_id(user_id=uid, checkin_id=checkin_id)

    def list_by_user(
        self,
        *,
        user_id: str,
        limit: int | None = None,
    ) -> list[CheckInRecord]:
        """List check-ins for `user_id` sorted chronologically."""
        uid = validate_identifier(user_id, "user_id")
        validated_limit = _validate_limit(limit)
        try:
            query = self._checkins_ref(uid).order_by_child("created_at")
            if validated_limit is not None:
                query = query.limit_to_last(validated_limit)
            snapshot = query.get()
            items = _normalize_snapshot_values(snapshot)
            records = [CheckInRecord.model_validate(item) for item in items]
        except Exception as exc:
            map_firebase_exception(exc, operation="list_checkins_by_user")

        scoped = [record for record in records if record.user_id == uid]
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
        """List check-ins for `user_id` with `start <= created_at <= end`."""
        uid = validate_identifier(user_id, "user_id")
        start_utc = ensure_utc_datetime(start, "start")
        end_utc = ensure_utc_datetime(end, "end")
        if end_utc < start_utc:
            raise ValueError("end must not precede start")

        start_key = start_utc.strftime("%Y-%m-%dT%H:%M:%S")
        end_key = end_utc.strftime("%Y-%m-%dT%H:%M:%S") + "\uf8ff"
        try:
            snapshot = (
                self._checkins_ref(uid)
                .order_by_child("created_at")
                .start_at(start_key)
                .end_at(end_key)
                .get()
            )
            items = _normalize_snapshot_values(snapshot)
            records = [CheckInRecord.model_validate(item) for item in items]
        except Exception as exc:
            map_firebase_exception(exc, operation="list_checkins_by_date_range")

        scoped = [
            record
            for record in records
            if record.user_id == uid and start_utc <= record.created_at <= end_utc
        ]
        scoped.sort(key=lambda item: item.created_at)
        return scoped

    def count_by_user(self, *, user_id: str) -> int:
        """Count stored check-ins for `user_id`."""
        return len(self.list_by_user(user_id=user_id))


class FirebaseRecommendationRepository:
    """Firebase Realtime Database implementation of `RecommendationRepository`."""

    def __init__(self, database: FirebaseRealtimeDatabase) -> None:
        self._db = database

    def _recommendations_ref(self, user_id: str) -> Any:
        uid = validate_identifier(user_id, "user_id")
        return self._db.reference(f"users/{uid}/recommendations")

    def _recommendation_ref(self, user_id: str, record_id: str) -> Any:
        uid = validate_identifier(user_id, "user_id")
        rid = validate_identifier(record_id, "record_id")
        return self._db.reference(f"users/{uid}/recommendations/{rid}")

    def _checkin_index_ref(self, user_id: str, checkin_id: str) -> Any:
        uid = validate_identifier(user_id, "user_id")
        cid = validate_identifier(checkin_id, "checkin_id")
        return self._db.reference(f"users/{uid}/checkin_recommendations/{cid}")

    def _feedback_checkin_ref(self, user_id: str, checkin_id: str) -> Any:
        uid = validate_identifier(user_id, "user_id")
        cid = validate_identifier(checkin_id, "checkin_id")
        return self._db.reference(f"users/{uid}/recommendation_feedback/{cid}")

    def _feedback_ref(self, user_id: str, checkin_id: str, feedback_id: str) -> Any:
        uid = validate_identifier(user_id, "user_id")
        cid = validate_identifier(checkin_id, "checkin_id")
        fid = validate_identifier(feedback_id, "feedback_id")
        return self._db.reference(f"users/{uid}/recommendation_feedback/{cid}/{fid}")

    def save_recommendation_record(
        self,
        record: RecommendationRecord,
    ) -> RecommendationRecord:
        """Save `RecommendationRecord` idempotently by `(user_id, checkin_id)`."""
        candidate = record.model_copy(deep=True)
        uid = candidate.user_id
        index_ref = self._checkin_index_ref(uid, candidate.checkin_id)
        holder: dict[str, Any] = {"claimed": False, "record_id": None}

        def _claim_checkin_rec(current: Any) -> dict[str, Any]:
            if current is not None:
                holder["claimed"] = False
                if isinstance(current, dict):
                    holder["record_id"] = current.get("record_id")
                return current
            holder["claimed"] = True
            holder["record_id"] = candidate.record_id
            return {"record_id": candidate.record_id}

        try:
            index_val = index_ref.transaction(_claim_checkin_rec)
        except Exception as exc:
            map_firebase_exception(exc, operation="claim_recommendation_index")

        claimed = bool(holder["claimed"])
        existing_record_id = holder["record_id"]
        if not claimed and isinstance(index_val, dict):
            existing_record_id = index_val.get("record_id", existing_record_id)

        if not claimed:
            if existing_record_id:
                existing = self.get_for_checkin(user_id=uid, checkin_id=candidate.checkin_id)
                if existing is not None:
                    return existing
            raise StorageConflictError(
                "Concurrent duplicate recommendation write in progress; "
                "winning record is not yet readable."
            )

        rec_ref = self._recommendation_ref(uid, candidate.record_id)
        payload = candidate.model_dump(mode="json")

        def _write_once(current: Any) -> dict[str, Any]:
            if current is not None:
                return current
            return payload

        try:
            stored_raw = rec_ref.transaction(_write_once)
            stored_record = RecommendationRecord.model_validate(stored_raw)
        except Exception as exc:
            if claimed:
                try:
                    index_ref.delete()
                except Exception:
                    pass
            map_firebase_exception(exc, operation="save_recommendation_record")

        if stored_record.user_id != uid:
            raise StorageSerializationError("Stored recommendation user_id mismatch.")
        return stored_record

    def get_for_checkin(
        self,
        *,
        user_id: str,
        checkin_id: str,
    ) -> RecommendationRecord | None:
        """Return recommendations belonging to `(user_id, checkin_id)`."""
        uid = validate_identifier(user_id, "user_id")
        cid = validate_identifier(checkin_id, "checkin_id")
        try:
            index_raw = self._checkin_index_ref(uid, cid).get()
            if not isinstance(index_raw, dict):
                return None
            record_id = index_raw.get("record_id")
            if not isinstance(record_id, str) or not record_id.strip():
                return None
            raw = self._recommendation_ref(uid, record_id).get()
            if raw is None:
                return None
            record = RecommendationRecord.model_validate(raw)
        except Exception as exc:
            map_firebase_exception(exc, operation="get_recommendation_for_checkin")

        if record.user_id != uid or record.checkin_id != cid:
            raise StorageSerializationError("Stored recommendation ownership mismatch.")
        return record

    def list_by_user(
        self,
        *,
        user_id: str,
        limit: int | None = None,
    ) -> list[RecommendationRecord]:
        """List recommendation records for `user_id` sorted chronologically."""
        uid = validate_identifier(user_id, "user_id")
        validated_limit = _validate_limit(limit)
        try:
            query = self._recommendations_ref(uid).order_by_child("created_at")
            if validated_limit is not None:
                query = query.limit_to_last(validated_limit)
            snapshot = query.get()
            items = _normalize_snapshot_values(snapshot)
            records = [RecommendationRecord.model_validate(item) for item in items]
        except Exception as exc:
            map_firebase_exception(exc, operation="list_recommendations_by_user")

        scoped = [record for record in records if record.user_id == uid]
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
        matching_record = self.get_for_checkin(
            user_id=candidate.user_id,
            checkin_id=candidate.checkin_id,
        )
        if matching_record is None:
            raise StorageNotFoundError(
                "Cannot record feedback: no matching recommendation record found for "
                "this user and check-in."
            )

        known_rec_ids = {
            item.recommendation_id for item in matching_record.plan.recommendations
        }
        if candidate.recommendation_id not in known_rec_ids:
            raise StorageNotFoundError(
                "Cannot record feedback: recommendation_id does not belong to this check-in."
            )

        fb_ref = self._feedback_ref(
            candidate.user_id,
            candidate.checkin_id,
            candidate.feedback_id,
        )
        payload = candidate.model_dump(mode="json")

        def _write_feedback_once(current: Any) -> dict[str, Any]:
            if current is not None:
                return current
            return payload

        try:
            stored_raw = fb_ref.transaction(_write_feedback_once)
            stored_feedback = RecommendationFeedback.model_validate(stored_raw)
        except Exception as exc:
            map_firebase_exception(exc, operation="record_feedback")

        if stored_feedback.user_id != candidate.user_id:
            raise StorageSerializationError("Stored feedback user_id mismatch.")
        return stored_feedback

    def list_feedback_for_checkin(
        self,
        *,
        user_id: str,
        checkin_id: str,
    ) -> list[RecommendationFeedback]:
        """List feedback entries scoped strictly to `(user_id, checkin_id)`."""
        uid = validate_identifier(user_id, "user_id")
        cid = validate_identifier(checkin_id, "checkin_id")
        try:
            snapshot = self._feedback_checkin_ref(uid, cid).get()
            items = _normalize_snapshot_values(snapshot)
            entries = [RecommendationFeedback.model_validate(item) for item in items]
        except Exception as exc:
            map_firebase_exception(exc, operation="list_feedback_for_checkin")

        scoped = [
            item for item in entries if item.user_id == uid and item.checkin_id == cid
        ]
        scoped.sort(key=lambda item: item.recorded_at)
        return scoped
