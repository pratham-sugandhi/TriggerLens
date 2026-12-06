"""Repository protocol abstractions for Phase 3.1 storage."""

from datetime import datetime
from typing import Protocol, runtime_checkable

from triggerlens.schemas.checkin import UserPreferences
from triggerlens.schemas.storage import (
    CheckInRecord,
    HistoryState,
    RecommendationFeedback,
    RecommendationRecord,
    UserProfile,
)


@runtime_checkable
class UserProfileRepository(Protocol):
    """Persistence boundary for user profiles and preferences."""

    def get(self, *, user_id: str) -> UserProfile | None:
        """Return the profile for `user_id`, or `None` if absent."""

    def upsert(self, profile: UserProfile) -> UserProfile:
        """Create or update one user's profile."""

    def record_checkin_activity(
        self,
        *,
        user_id: str,
        checkin_at: datetime,
        history_state: HistoryState,
        checkin_count: int,
        preferences: UserPreferences | None = None,
    ) -> UserProfile:
        """Update profile activity metadata after a completed check-in."""


@runtime_checkable
class CheckInRepository(Protocol):
    """User-scoped persistence boundary for check-in records."""

    def save_record(self, record: CheckInRecord) -> CheckInRecord:
        """Save one `CheckInRecord` idempotently by `(user_id, run_id)` and `checkin_id`."""

    def get_by_id(self, *, user_id: str, checkin_id: str) -> CheckInRecord | None:
        """Return a check-in only if it belongs to `user_id`."""

    def get_by_run_id(self, *, user_id: str, run_id: str) -> CheckInRecord | None:
        """Return a check-in matching `(user_id, run_id)`, if present."""

    def list_by_user(
        self,
        *,
        user_id: str,
        limit: int | None = None,
    ) -> list[CheckInRecord]:
        """List check-ins belonging to `user_id` in chronological order."""

    def list_by_date_range(
        self,
        *,
        user_id: str,
        start: datetime,
        end: datetime,
    ) -> list[CheckInRecord]:
        """List check-ins for `user_id` with `start <= created_at <= end`."""

    def count_by_user(self, *, user_id: str) -> int:
        """Return total stored check-ins for `user_id`."""


@runtime_checkable
class RecommendationRepository(Protocol):
    """User-scoped persistence boundary for recommendations and feedback."""

    def save_recommendation_record(
        self,
        record: RecommendationRecord,
    ) -> RecommendationRecord:
        """Save one `RecommendationRecord` idempotently by `(user_id, checkin_id)`."""

    def get_for_checkin(
        self,
        *,
        user_id: str,
        checkin_id: str,
    ) -> RecommendationRecord | None:
        """Return recommendations for `(user_id, checkin_id)`, if present."""

    def list_by_user(
        self,
        *,
        user_id: str,
        limit: int | None = None,
    ) -> list[RecommendationRecord]:
        """List recommendation records belonging to `user_id`."""

    def record_feedback(
        self,
        feedback: RecommendationFeedback,
    ) -> RecommendationFeedback:
        """Persist feedback for an existing recommendation belonging to the same user."""

    def list_feedback_for_checkin(
        self,
        *,
        user_id: str,
        checkin_id: str,
    ) -> list[RecommendationFeedback]:
        """List feedback entries for `(user_id, checkin_id)`."""
