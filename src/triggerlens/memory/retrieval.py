"""User-scoped historical memory retrieval for Phase 3.3."""

from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field

from triggerlens.config.settings import Settings, get_settings
from triggerlens.schemas.memory import (
    SUPPORTED_HISTORY_WINDOWS,
    HistoricalCheckInSummary,
    HistoricalContext,
    HistoricalContextAvailability,
    HistoricalDateRange,
    HistoricalLifestyleObservation,
    HistoricalRecommendationSummary,
    HistoricalStressObservation,
    HistoryWindowDays,
)
from triggerlens.schemas.storage import (
    CheckInRecord,
    RecommendationFeedback,
    RecommendationRecord,
    ensure_utc_datetime,
    validate_identifier,
)
from triggerlens.services.history_classification import classify_user_history
from triggerlens.storage.protocols import CheckInRepository, RecommendationRepository

_MAX_RETRIEVAL_LIMIT = 90


class MemoryRetrievalResult(BaseModel):
    """Summary response returned by `HistoricalMemoryRetriever.retrieve`."""

    model_config = ConfigDict(extra="forbid")

    implemented: bool = False
    records: list[dict[str, str]] = Field(default_factory=list)
    note: str


class HistoricalMemoryRetriever:
    """Repository-backed reader for user-scoped prior check-ins and recommendations."""

    def __init__(
        self,
        checkin_repository: CheckInRepository | None = None,
        recommendation_repository: RecommendationRepository | None = None,
        *,
        settings: Settings | None = None,
        backend_name: str | None = None,
    ) -> None:
        self._checkin_repository = checkin_repository
        self._recommendation_repository = recommendation_repository
        self._settings = settings if settings is not None else get_settings()
        self._backend_name = backend_name or self._settings.storage_backend

    def retrieve(
        self,
        *,
        user_id: str,
        limit: int = 14,
        window_days: HistoryWindowDays | None = None,
    ) -> MemoryRetrievalResult:
        """Retrieve compact record metadata, or return an explicit stub if disconnected."""
        if self._checkin_repository is None:
            del user_id, limit, window_days
            return MemoryRetrievalResult(
                implemented=False,
                records=[],
                note=(
                    "Historical retrieval is not connected to a repository. "
                    "Configure CheckInRepository to enable Phase 3.3 retrieval."
                ),
            )

        context = self.retrieve_context(
            user_id=user_id,
            window_days=window_days,
            limit=limit,
        )
        return MemoryRetrievalResult(
            implemented=True,
            records=[
                {
                    "checkin_id": item.checkin_id,
                    "created_at": item.created_at.isoformat(),
                    "history_status": context.history_status,
                }
                for item in context.previous_checkins
            ],
            note=context.availability.note,
        )

    def retrieve_context(
        self,
        *,
        user_id: str,
        window_days: HistoryWindowDays | None = None,
        limit: int | None = None,
        include_recommendations: bool = True,
        include_feedback: bool = True,
        now: datetime | None = None,
    ) -> HistoricalContext:
        """Retrieve a validated, bounded, user-scoped `HistoricalContext`."""
        uid = validate_identifier(user_id, "user_id")
        resolved_window = (
            window_days if window_days is not None else self._settings.history_window_days
        )
        if resolved_window not in SUPPORTED_HISTORY_WINDOWS:
            raise ValueError(
                f"window_days must be one of {SUPPORTED_HISTORY_WINDOWS}, got {resolved_window}"
            )

        resolved_limit = (
            limit if limit is not None else self._settings.history_retrieval_limit
        )
        if resolved_limit < 1 or resolved_limit > _MAX_RETRIEVAL_LIMIT:
            raise ValueError(
                f"limit must be between 1 and {_MAX_RETRIEVAL_LIMIT}, got {resolved_limit}"
            )

        end_utc = ensure_utc_datetime(now, "now")
        start_utc = end_utc - timedelta(days=resolved_window)
        date_range = HistoricalDateRange(
            window_days=resolved_window,
            start=start_utc,
            end=end_utc,
        )

        if self._checkin_repository is None:
            return HistoricalContext(
                user_id=uid,
                history_status="NEW_USER",
                total_checkins=0,
                date_range=date_range,
                availability=HistoricalContextAvailability(
                    implemented=False,
                    context_available=False,
                    retrieval_backend=None,
                    retrieval_limit=resolved_limit,
                    truncated=False,
                    note="Historical retrieval is not connected to a repository.",
                ),
            )

        raw_records = self._checkin_repository.list_by_date_range(
            user_id=uid,
            start=start_utc,
            end=end_utc,
        )
        scoped_records = [record for record in raw_records if record.user_id == uid]
        scoped_records.sort(key=lambda item: item.created_at)

        total_in_window = len(scoped_records)
        history_status = classify_user_history(
            total_in_window,
            building_threshold=self._settings.history_building_min_checkins,
            established_threshold=self._settings.history_established_min_checkins,
        )
        truncated = total_in_window > resolved_limit
        bounded_records = scoped_records[-resolved_limit:]

        previous_checkins: list[HistoricalCheckInSummary] = []
        previous_stress_levels: list[HistoricalStressObservation] = []
        lifestyle_observations: list[HistoricalLifestyleObservation] = []
        previous_recommendations: list[HistoricalRecommendationSummary] = []
        feedback_by_id: dict[str, RecommendationFeedback] = {}

        for record in bounded_records:
            previous_checkins.append(_summarize_checkin(record))
            if record.stress_level is not None:
                previous_stress_levels.append(
                    HistoricalStressObservation(
                        checkin_id=record.checkin_id,
                        created_at=record.created_at,
                        stress_level=record.stress_level,
                    )
                )
            lifestyle_observations.append(_summarize_lifestyle(record))

            if include_recommendations:
                rec_record = self._load_recommendation_record(uid, record)
                if rec_record is not None and rec_record.user_id == uid:
                    previous_recommendations.append(_summarize_recommendation(rec_record))

            if include_feedback:
                for fb in self._load_feedback(uid, record):
                    if fb.user_id == uid:
                        feedback_by_id.setdefault(fb.feedback_id, fb)

        feedback_list = sorted(
            feedback_by_id.values(),
            key=lambda item: item.recorded_at,
        )

        availability_note = _availability_note(
            history_status=history_status,
            total_in_window=total_in_window,
            window_days=resolved_window,
            truncated=truncated,
            limit=resolved_limit,
        )

        return HistoricalContext(
            user_id=uid,
            history_status=history_status,
            total_checkins=total_in_window,
            date_range=date_range,
            previous_checkins=previous_checkins,
            previous_stress_levels=previous_stress_levels,
            lifestyle_observations=lifestyle_observations,
            previous_recommendations=previous_recommendations,
            recommendation_feedback=feedback_list,
            availability=HistoricalContextAvailability(
                implemented=True,
                context_available=total_in_window > 0,
                retrieval_backend=self._backend_name,
                retrieval_limit=resolved_limit,
                truncated=truncated,
                note=availability_note,
            ),
        )

    def _load_recommendation_record(
        self,
        user_id: str,
        record: CheckInRecord,
    ) -> RecommendationRecord | None:
        if self._recommendation_repository is not None:
            fetched = self._recommendation_repository.get_for_checkin(
                user_id=user_id,
                checkin_id=record.checkin_id,
            )
            if fetched is not None:
                return fetched
        return record.recommendation_record

    def _load_feedback(
        self,
        user_id: str,
        record: CheckInRecord,
    ) -> list[RecommendationFeedback]:
        items: list[RecommendationFeedback] = list(record.feedback)
        if self._recommendation_repository is not None:
            repo_items = self._recommendation_repository.list_feedback_for_checkin(
                user_id=user_id,
                checkin_id=record.checkin_id,
            )
            items.extend(repo_items)
        return items


def _summarize_checkin(record: CheckInRecord) -> HistoricalCheckInSummary:
    lifestyle = record.checkin.lifestyle
    return HistoricalCheckInSummary(
        checkin_id=record.checkin_id,
        created_at=record.created_at,
        stress_level=record.stress_level,
        sleep_hours=lifestyle.sleep_hours,
        screen_time_hours=lifestyle.screen_time_hours,
        screen_usage_timing=lifestyle.screen_usage_timing,
        workload=lifestyle.workload,
        reported_stress_indicators=list(record.analysis.stress_signals),
        possible_stress_factors=list(record.analysis.possible_stress_factors),
        confidence=record.analysis.confidence,
        provenance=record.provenance,
    )


def _summarize_lifestyle(record: CheckInRecord) -> HistoricalLifestyleObservation:
    lifestyle = record.checkin.lifestyle
    return HistoricalLifestyleObservation(
        checkin_id=record.checkin_id,
        created_at=record.created_at,
        sleep_hours=lifestyle.sleep_hours,
        screen_time_hours=lifestyle.screen_time_hours,
        screen_usage_timing=lifestyle.screen_usage_timing,
        workload=lifestyle.workload,
        indicators=list(record.analysis.observed_lifestyle_indicators),
    )


def _summarize_recommendation(record: RecommendationRecord) -> HistoricalRecommendationSummary:
    return HistoricalRecommendationSummary(
        record_id=record.record_id,
        checkin_id=record.checkin_id,
        created_at=record.created_at,
        categories=[item.category for item in record.plan.recommendations],
        titles=[item.title for item in record.plan.recommendations],
        recommendation_ids=[item.recommendation_id for item in record.plan.recommendations],
        provenance=record.provenance,
    )


def _availability_note(
    *,
    history_status: str,
    total_in_window: int,
    window_days: int,
    truncated: bool,
    limit: int,
) -> str:
    if total_in_window == 0:
        return (
            f"No historical check-ins found in the last {window_days} days (NEW_USER). "
            "Pattern analysis is not implemented."
        )
    truncation_note = (
        f" Showing the most recent {limit} of {total_in_window} records."
        if truncated
        else ""
    )
    return (
        f"Retrieved {total_in_window} check-in(s) in the last {window_days} days "
        f"({history_status}).{truncation_note} Record volume does not prove a pattern; "
        "cross-check-in pattern analysis is not yet implemented."
    )
