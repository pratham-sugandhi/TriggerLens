"""Deterministic history-state classification for Phase 3.1."""

from triggerlens.config.settings import (
    DEFAULT_HISTORY_BUILDING_MIN_CHECKINS,
    DEFAULT_HISTORY_ESTABLISHED_MIN_CHECKINS,
    Settings,
    get_settings,
)
from triggerlens.schemas.storage import (
    CheckInRecord,
    HistoricalMemoryMetadata,
    HistoryState,
    validate_identifier,
)


def classify_user_history(
    checkin_count: int,
    *,
    building_threshold: int = DEFAULT_HISTORY_BUILDING_MIN_CHECKINS,
    established_threshold: int = DEFAULT_HISTORY_ESTABLISHED_MIN_CHECKINS,
) -> HistoryState:
    """Classify a user's history volume deterministically without pattern claims."""
    if checkin_count < 0:
        raise ValueError("checkin_count must be non-negative")
    if building_threshold < 1:
        raise ValueError("building_threshold must be at least 1")
    if established_threshold <= building_threshold:
        raise ValueError("established_threshold must exceed building_threshold")

    if checkin_count < building_threshold:
        return "NEW_USER"
    if checkin_count < established_threshold:
        return "BUILDING_HISTORY"
    return "ESTABLISHED_HISTORY"


def build_historical_memory_metadata(
    *,
    user_id: str,
    records: list[CheckInRecord],
    settings: Settings | None = None,
) -> HistoricalMemoryMetadata:
    """Build deterministic `HistoricalMemoryMetadata` from a user's stored check-ins."""
    validated_user_id = validate_identifier(user_id, "user_id")
    resolved_settings = settings if settings is not None else get_settings()
    building_threshold = resolved_settings.history_building_min_checkins
    established_threshold = resolved_settings.history_established_min_checkins

    scoped_records = [record for record in records if record.user_id == validated_user_id]
    total_checkins = len(scoped_records)
    history_state = classify_user_history(
        total_checkins,
        building_threshold=building_threshold,
        established_threshold=established_threshold,
    )

    timestamps = [record.created_at for record in scoped_records]
    earliest = min(timestamps) if timestamps else None
    latest = max(timestamps) if timestamps else None

    if history_state == "NEW_USER":
        note = (
            "No previous check-ins recorded for this user. Historical pattern analysis is "
            "not implemented in Phase 3.1."
        )
    elif history_state == "BUILDING_HISTORY":
        note = (
            f"{total_checkins} previous check-in(s) recorded (below the configurable "
            f"{established_threshold}-record threshold). Record volume is insufficient for "
            "reliable recurring patterns, and historical pattern analysis is not yet implemented."
        )
    else:
        note = (
            f"{total_checkins} previous check-ins recorded (meeting the configurable "
            f"{established_threshold}-record volume threshold). This threshold reflects record "
            "count only and does not prove a pattern; historical pattern analysis is not yet "
            "implemented."
        )

    return HistoricalMemoryMetadata(
        user_id=validated_user_id,
        history_state=history_state,
        total_checkins=total_checkins,
        building_threshold=building_threshold,
        established_threshold=established_threshold,
        earliest_checkin_at=earliest,
        latest_checkin_at=latest,
        historical_analysis_implemented=False,
        note=note,
    )
