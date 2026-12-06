"""Deterministic, evidence-based cross-check-in pattern & trend engine (Phase 3.4)."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from triggerlens.schemas.analysis import ConfidenceLevel
from triggerlens.schemas.memory import (
    SUPPORTED_HISTORY_WINDOWS,
    HistoricalContext,
    HistoricalDateRange,
    HistoryWindowDays,
)
from triggerlens.schemas.patterns import (
    DataQualityLevel,
    DetectedPattern,
    PatternAnalysisResult,
    PatternConfidence,
    PatternEvidence,
    PatternFactor,
    TrendSummary,
)
from triggerlens.schemas.storage import (
    CheckInRecord,
    HistoryState,
    RecommendationFeedback,
    StoredCheckIn,
    ensure_utc_datetime,
    validate_identifier,
)
from triggerlens.services.history_classification import classify_user_history

_ELEVATED_STRESS_THRESHOLD = 7
_LOW_STRESS_THRESHOLD = 4
_LOW_SLEEP_HOURS = 6.0
_ADEQUATE_SLEEP_HOURS = 7.5
_HIGH_SCREEN_HOURS = 6.0
_MIN_RELATIVE_SCREEN_HOURS = 3.0
_MIN_TREND_OBSERVATIONS = 3
_TREND_CHANGE_THRESHOLD = 1.0
_LATE_NIGHT_TOKENS = (
    "late",
    "night",
    "bed",
    "midnight",
    "before sleep",
    "after 10",
    "after 11",
    "12am",
    "1am",
    "2am",
)
_GENERIC_FACTOR_PREFIXES = (
    "reported stress level",
    "reported sleep is",
    "reported screen time is",
    "reported workload is",
    "insufficient evidence",
    "no clear stress",
    "no strong stress",
    "no specific",
    "general reflection",
)


@dataclass(frozen=True)
class _ObservationRow:
    checkin_id: str
    user_id: str
    created_at: datetime
    stress_level: int | None
    sleep_hours: float | None
    screen_time_hours: float | None
    screen_usage_timing: str | None
    workload: str | None
    reported_factors: tuple[str, ...]


class PatternAnalysisTool:
    """Analyze retrieved user check-ins deterministically without AI inference."""

    def analyze(
        self,
        history: HistoricalContext | Sequence[CheckInRecord] | Sequence[StoredCheckIn],
        *,
        user_id: str | None = None,
    ) -> PatternAnalysisResult:
        """Run deterministic pattern & trend analysis on one user's history."""
        if isinstance(history, HistoricalContext):
            return self.analyze_context(history, user_id=user_id)
        return self._analyze_records(history, user_id=user_id)

    def analyze_context(
        self,
        context: HistoricalContext,
        *,
        user_id: str | None = None,
    ) -> PatternAnalysisResult:
        """Analyze a validated `HistoricalContext` strictly within one user's scope."""
        resolved_uid = validate_identifier(user_id, "user_id") if user_id is not None else None
        if resolved_uid is not None and context.user_id != resolved_uid:
            raise ValueError(
                "Cross-user historical context is forbidden in PatternAnalysisTool."
            )

        rows: list[_ObservationRow] = []
        for item in context.previous_checkins:
            ts = ensure_utc_datetime(item.created_at, "created_at")
            factors = _extract_normalized_factors(
                item.possible_stress_factors,
                item.reported_stress_indicators,
            )
            rows.append(
                _ObservationRow(
                    checkin_id=validate_identifier(item.checkin_id, "checkin_id"),
                    user_id=context.user_id,
                    created_at=ts,
                    stress_level=item.stress_level,
                    sleep_hours=item.sleep_hours,
                    screen_time_hours=item.screen_time_hours,
                    screen_usage_timing=item.screen_usage_timing,
                    workload=item.workload,
                    reported_factors=factors,
                )
            )

        scoped_feedback = [
            fb for fb in context.recommendation_feedback if fb.user_id == context.user_id
        ]
        return self._evaluate_rows(
            rows=rows,
            feedback=scoped_feedback,
            user_id=context.user_id,
            history_status=context.history_status,
            observation_period=context.date_range,
        )

    def _analyze_records(
        self,
        records: Sequence[Any],
        *,
        user_id: str | None = None,
    ) -> PatternAnalysisResult:
        resolved_uid = validate_identifier(user_id, "user_id") if user_id is not None else None
        if not records:
            empty_trend = _empty_trend_summary(0, None)
            return PatternAnalysisResult(
                implemented=True,
                user_id=resolved_uid,
                history_status="NEW_USER",
                observation_period=None,
                total_checkins_analyzed=0,
                insufficient_evidence=True,
                trend=empty_trend,
                patterns=[],
                contradictory_observations=[],
                missing_data_summary={},
                confidence=PatternConfidence(
                    level="insufficient",
                    observation_count=0,
                    supporting_count=0,
                    contradictory_count=0,
                    consistency_ratio=None,
                    data_quality="insufficient",
                    rationale="No historical check-ins are available for pattern analysis.",
                ),
                limitations=[
                    "At least 2-3 timestamped historical check-ins are required before "
                    "identifying recurring associations or trends.",
                ],
                note="Insufficient historical data: 0 check-ins available.",
            )

        rows: list[_ObservationRow] = []
        feedback_items: list[RecommendationFeedback] = []
        seen_users: set[str] = set()

        for record in records:
            rec_uid = getattr(record, "user_id", None)
            if rec_uid is None:
                raise ValueError("Every record in PatternAnalysisTool must include user_id.")
            validated_rec_uid = validate_identifier(rec_uid, "user_id")
            seen_users.add(validated_rec_uid)
            if resolved_uid is not None and validated_rec_uid != resolved_uid:
                raise ValueError(
                    "Cross-user check-in records are forbidden in PatternAnalysisTool."
                )

            ts = ensure_utc_datetime(getattr(record, "created_at", None), "created_at")
            checkin = record.checkin
            lifestyle = checkin.lifestyle
            analysis = getattr(record, "analysis", None)
            if analysis is None and getattr(record, "analysis_record", None) is not None:
                analysis = record.analysis_record.analysis

            factors = (
                _extract_normalized_factors(
                    analysis.possible_stress_factors,
                    analysis.stress_signals,
                )
                if analysis is not None
                else ()
            )
            stress = getattr(record, "stress_level", checkin.stress_level)
            rows.append(
                _ObservationRow(
                    checkin_id=validate_identifier(record.checkin_id, "checkin_id"),
                    user_id=validated_rec_uid,
                    created_at=ts,
                    stress_level=stress,
                    sleep_hours=lifestyle.sleep_hours,
                    screen_time_hours=lifestyle.screen_time_hours,
                    screen_usage_timing=lifestyle.screen_usage_timing,
                    workload=lifestyle.workload,
                    reported_factors=factors,
                )
            )
            for fb in getattr(record, "feedback", []) or []:
                if fb.user_id == validated_rec_uid:
                    feedback_items.append(fb)

        if len(seen_users) > 1:
            raise ValueError(
                "PatternAnalysisTool cannot mix records from multiple users."
            )

        owner_uid = resolved_uid or next(iter(seen_users))
        rows.sort(key=lambda item: item.created_at)
        period = _derive_observation_period(rows[0].created_at, rows[-1].created_at)
        history_status = classify_user_history(len(rows))
        return self._evaluate_rows(
            rows=rows,
            feedback=feedback_items,
            user_id=owner_uid,
            history_status=history_status,
            observation_period=period,
        )

    def _evaluate_rows(
        self,
        *,
        rows: list[_ObservationRow],
        feedback: list[RecommendationFeedback],
        user_id: str | None,
        history_status: HistoryState,
        observation_period: HistoricalDateRange | None,
    ) -> PatternAnalysisResult:
        ordered = sorted(rows, key=lambda item: item.created_at)
        total = len(ordered)
        missing_summary = _count_missing_fields(ordered, feedback)
        trend = _compute_trend_summary(ordered, observation_period)

        if total < 2:
            rationale = (
                "No historical check-ins available."
                if total == 0
                else "A single historical observation cannot establish a recurring pattern "
                "or stress trend."
            )
            limitations = [
                rationale,
                "Statistical significance is not tested; observations reflect self-reported "
                "context only.",
            ]
            if ordered and missing_summary.get("sleep_hours", 0) < total:
                limitations.append(
                    "Sleep quality is not collected in the current schema; only sleep duration "
                    "(sleep_hours) is recorded."
                )
            return PatternAnalysisResult(
                implemented=True,
                user_id=user_id,
                history_status=history_status,
                observation_period=observation_period,
                total_checkins_analyzed=total,
                insufficient_evidence=True,
                trend=trend,
                patterns=[],
                contradictory_observations=[],
                missing_data_summary=missing_summary,
                confidence=PatternConfidence(
                    level="insufficient",
                    observation_count=total,
                    supporting_count=0,
                    contradictory_count=0,
                    consistency_ratio=None,
                    data_quality="insufficient",
                    rationale=rationale,
                ),
                limitations=limitations,
                note=rationale,
            )

        patterns: list[DetectedPattern] = []
        all_contradictions: list[PatternEvidence] = []
        extra_limitations: list[str] = []

        evaluators = [
            _analyze_screen_duration(ordered, total, observation_period),
            _analyze_screen_timing(ordered, total, observation_period),
            _analyze_sleep_duration(ordered, total, observation_period),
            _analyze_workload(ordered, total, observation_period),
            *_analyze_reported_factors(ordered, total, observation_period),
            _analyze_recommendation_outcomes(ordered, feedback, total, observation_period),
        ]

        for pattern, contradictions, notes in evaluators:
            all_contradictions.extend(contradictions)
            extra_limitations.extend(notes)
            if pattern is not None:
                patterns.append(pattern)

        deduped_contradictions = _dedupe_evidence(all_contradictions)
        overall_confidence, insufficient_overall = _compute_overall_confidence(
            total_checkins=total,
            trend=trend,
            patterns=patterns,
            contradictions=deduped_contradictions,
            missing_summary=missing_summary,
        )

        limitations = _unique_preserve_order(
            [
                "Observed associations reflect temporal co-occurrence only and do not prove "
                "causation or statistical significance.",
                "Self-reported ratings and lifestyle estimates may omit unmeasured context "
                "or intermediate days.",
                *trend.limitations,
                *extra_limitations,
            ]
        )

        if insufficient_overall:
            note = (
                f"Analyzed {total} historical check-in(s), but evidence remains insufficient "
                "to identify recurring patterns or a reliable trend."
            )
        else:
            note = (
                f"Analyzed {total} historical check-in(s): stress trend is '{trend.direction}', "
                f"{len(patterns)} recurring association(s) identified with "
                f"'{overall_confidence.level}' confidence."
            )

        return PatternAnalysisResult(
            implemented=True,
            user_id=user_id,
            history_status=history_status,
            observation_period=observation_period,
            total_checkins_analyzed=total,
            insufficient_evidence=insufficient_overall,
            trend=trend,
            patterns=patterns,
            contradictory_observations=deduped_contradictions,
            missing_data_summary=missing_summary,
            confidence=overall_confidence,
            limitations=limitations,
            note=note,
        )


def _derive_observation_period(start: datetime, end: datetime) -> HistoricalDateRange:
    span_days = (end - start).total_seconds() / 86400.0
    chosen: HistoryWindowDays = SUPPORTED_HISTORY_WINDOWS[-1]
    for window in SUPPORTED_HISTORY_WINDOWS:
        if span_days <= window:
            chosen = window
            break
    return HistoricalDateRange(window_days=chosen, start=start, end=end)


def _extract_normalized_factors(
    possible_factors: Sequence[str],
    stress_indicators: Sequence[str],
) -> tuple[str, ...]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in [*possible_factors, *stress_indicators]:
        text = " ".join(raw.strip().rstrip(".").split())
        lowered = text.lower()
        if not lowered or any(lowered.startswith(prefix) for prefix in _GENERIC_FACTOR_PREFIXES):
            continue
        if lowered not in seen:
            seen.add(lowered)
            cleaned.append(text)
    return tuple(cleaned)


def _count_missing_fields(
    rows: Sequence[_ObservationRow],
    feedback: Sequence[RecommendationFeedback],
) -> dict[str, int]:
    return {
        "stress_level": sum(1 for r in rows if r.stress_level is None),
        "sleep_hours": sum(1 for r in rows if r.sleep_hours is None),
        "screen_time_hours": sum(1 for r in rows if r.screen_time_hours is None),
        "screen_usage_timing": sum(1 for r in rows if not r.screen_usage_timing),
        "workload": sum(1 for r in rows if r.workload is None),
        "recommendation_outcome": sum(
            1
            for fb in feedback
            if fb.user_action_status in {"completed", "tried"}
            and fb.observed_stress_after_activity is None
        ),
    }


def _empty_trend_summary(
    total_checkins: int,
    period: HistoricalDateRange | None,
) -> TrendSummary:
    return TrendSummary(
        direction="insufficient_data",
        observation_count=0,
        total_checkins_in_period=total_checkins,
        observation_period=period,
        missing_stress_count=total_checkins,
        calculation_method=(
            "OLS linear slope over elapsed UTC days combined with early-half vs recent-half "
            "mean delta (requires >= 3 timestamped numeric stress_level observations)."
        ),
        explanation="Not enough timestamped stress ratings to evaluate a stress trend.",
        limitations=[
            "At least 3 timestamped check-ins with stress_level are required for trend direction."
        ],
    )


def _compute_trend_summary(
    rows: Sequence[_ObservationRow],
    period: HistoricalDateRange | None,
) -> TrendSummary:
    points = [(r.created_at, r.stress_level) for r in rows if r.stress_level is not None]
    missing_stress = len(rows) - len(points)
    method = (
        "OLS linear slope over elapsed UTC days combined with early-half vs recent-half "
        "mean delta (requires >= 3 timestamped numeric stress_level observations and "
        ">= 1.0 point net change for increasing or decreasing classification)."
    )

    if len(points) < _MIN_TREND_OBSERVATIONS:
        limitations = [
            f"Only {len(points)} check-in(s) include numeric stress_level; at least "
            f"{_MIN_TREND_OBSERVATIONS} are required for trend detection."
        ]
        if missing_stress:
            limitations.append(
                f"{missing_stress} check-in(s) omitted stress_level and were excluded "
                "rather than treated as zero."
            )
        return TrendSummary(
            direction="insufficient_data",
            observation_count=len(points),
            total_checkins_in_period=len(rows),
            observation_period=period,
            first_timestamp=points[0][0] if points else None,
            last_timestamp=points[-1][0] if points else None,
            earliest_stress_level=points[0][1] if points else None,
            latest_stress_level=points[-1][1] if points else None,
            mean_stress_level=round(statistics.fmean(v for _, v in points), 2)
            if points
            else None,
            missing_stress_count=missing_stress,
            calculation_method=method,
            explanation=(
                f"Insufficient stress observations ({len(points)}/{_MIN_TREND_OBSERVATIONS} "
                "minimum required) to determine an increasing, decreasing, or stable trend."
            ),
            limitations=limitations,
        )

    t0 = points[0][0]
    span_days = (points[-1][0] - t0).total_seconds() / 86400.0
    if span_days <= 0:
        return TrendSummary(
            direction="insufficient_data",
            observation_count=len(points),
            total_checkins_in_period=len(rows),
            observation_period=period,
            first_timestamp=points[0][0],
            last_timestamp=points[-1][0],
            earliest_stress_level=points[0][1],
            latest_stress_level=points[-1][1],
            mean_stress_level=round(statistics.fmean(v for _, v in points), 2),
            missing_stress_count=missing_stress,
            calculation_method=method,
            explanation=(
                "All recorded check-ins share the same timestamp; temporal trend cannot be "
                "computed without elapsed time."
            ),
            limitations=["Check-ins must span multiple timestamps to estimate a temporal trend."],
        )

    xs = [(ts - t0).total_seconds() / 86400.0 for ts, _ in points]
    ys = [float(val) for _, val in points]
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    denom = sum((x - mean_x) ** 2 for x in xs)
    slope_per_day = (
        sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / denom
        if denom > 0
        else 0.0
    )
    projected_change = slope_per_day * span_days

    half = len(ys) // 2
    early_mean = statistics.fmean(ys[:half])
    recent_mean = statistics.fmean(ys[-half:])
    delta = recent_mean - early_mean

    gaps = [
        (points[idx + 1][0] - points[idx][0]).total_seconds() / 86400.0
        for idx in range(len(points) - 1)
    ]
    positive_gaps = [g for g in gaps if g > 0]
    irregular_spacing = bool(
        (positive_gaps and max(gaps) > 2.0 * min(positive_gaps)) or (gaps and max(gaps) > 3.0)
    )

    if delta >= _TREND_CHANGE_THRESHOLD and projected_change >= _TREND_CHANGE_THRESHOLD:
        direction = "increasing"
    elif delta <= -_TREND_CHANGE_THRESHOLD and projected_change <= -_TREND_CHANGE_THRESHOLD:
        direction = "decreasing"
    else:
        direction = "stable"

    limitations: list[str] = []
    if irregular_spacing:
        limitations.append(
            "Check-ins occurred at irregular intervals or with missing intermediate days; "
            "the trend summarizes recorded timestamps only."
        )
    if missing_stress:
        limitations.append(
            f"{missing_stress} check-in(s) omitted stress_level and were excluded "
            "(never treated as zero)."
        )
    spread = max(ys) - min(ys)
    if direction == "stable" and spread >= 4.0:
        limitations.append(
            f"Reported stress fluctuated widely ({int(min(ys))}-{int(max(ys))}/10) despite a "
            f"small net change ({delta:+.2f}); check-to-check swings may matter more than average."
        )

    explanation = (
        f"Across {len(points)} timestamped ratings over {span_days:.1f} day(s), stress moved "
        f"from {points[0][1]}/10 to {points[-1][1]}/10 (early-half mean {early_mean:.2f}, "
        f"recent-half mean {recent_mean:.2f}, net delta {delta:+.2f}); classified as '{direction}'."
    )

    return TrendSummary(
        direction=direction,
        observation_count=len(points),
        total_checkins_in_period=len(rows),
        observation_period=period,
        first_timestamp=points[0][0],
        last_timestamp=points[-1][0],
        earliest_stress_level=points[0][1],
        latest_stress_level=points[-1][1],
        mean_stress_level=round(mean_y, 2),
        early_half_mean=round(early_mean, 2),
        recent_half_mean=round(recent_mean, 2),
        delta=round(delta, 3),
        slope_per_day=round(slope_per_day, 4),
        irregular_spacing_detected=irregular_spacing,
        missing_stress_count=missing_stress,
        calculation_method=method,
        explanation=explanation,
        limitations=limitations,
    )


def _score_confidence(
    *,
    supporting_count: int,
    contradictory_count: int,
    total_checkins: int,
    missing_count: int,
    factor_name: str,
) -> PatternConfidence:
    total = supporting_count + contradictory_count
    consistency = round(supporting_count / total, 3) if total > 0 else None

    if total < 2 or total_checkins < 3:
        quality: DataQualityLevel = "insufficient"
    elif supporting_count == 2 or missing_count > supporting_count:
        quality = "sparse"
    elif contradictory_count > 0 or supporting_count < 4:
        quality = "fair"
    else:
        quality = "good"

    if (
        supporting_count < 2
        or total_checkins < 3
        or (consistency is not None and consistency < 0.5)
    ):
        level: ConfidenceLevel = "insufficient"
        rationale = (
            f"Confidence for {factor_name} is insufficient ({supporting_count} supporting, "
            f"{contradictory_count} contradictory across {total_checkins} check-ins)."
        )
    elif (
        supporting_count >= 4
        and total_checkins >= 5
        and contradictory_count == 0
        and missing_count <= supporting_count
        and consistency is not None
        and consistency >= 0.75
    ):
        level = "moderate"
        rationale = (
            f"Moderate confidence for {factor_name}: {supporting_count} consistent co-occurring "
            f"observations with 0 direct contradictions across {total_checkins} check-ins."
        )
    else:
        level = "limited"
        conflict_note = (
            f" Confidence downgraded by {contradictory_count} contradictory observation(s)."
            if contradictory_count > 0
            else ""
        )
        rationale = (
            f"Limited confidence for {factor_name} ({supporting_count} supporting, "
            f"{contradictory_count} contradictory, {missing_count} missing)."
            + conflict_note
        )

    return PatternConfidence(
        level=level,
        observation_count=total,
        supporting_count=supporting_count,
        contradictory_count=contradictory_count,
        consistency_ratio=consistency,
        data_quality=quality,
        rationale=rationale,
    )


def _assemble_factor_result(
    *,
    pattern_id: str,
    factor: PatternFactor,
    factor_label: str,
    period: HistoricalDateRange | None,
    supporting: list[PatternEvidence],
    contradictory: list[PatternEvidence],
    missing_count: int,
    total_checkins: int,
    explanation: str,
    limitations: list[str],
) -> tuple[DetectedPattern | None, list[PatternEvidence], list[str]]:
    if len(supporting) < 2:
        notes = list(limitations)
        if supporting and contradictory:
            notes.append(
                f"{factor_label}: {len(supporting)} supporting vs {len(contradictory)} "
                "contradictory observation(s); too sparse and conflicted to classify as a pattern."
            )
        return None, contradictory, notes

    conf = _score_confidence(
        supporting_count=len(supporting),
        contradictory_count=len(contradictory),
        total_checkins=total_checkins,
        missing_count=missing_count,
        factor_name=factor_label,
    )
    conflict_notes: list[str] = []
    if contradictory:
        conflict_notes.append(
            f"{len(contradictory)} contradictory observation(s) did not match the "
            f"{factor_label} co-occurrence."
        )
    if missing_count:
        conflict_notes.append(
            f"{missing_count} check-in(s) lacked data for {factor_label} and were excluded."
        )

    pattern = DetectedPattern(
        pattern_id=validate_identifier(pattern_id, "pattern_id"),
        factor=factor,
        factor_label=factor_label,
        observation_period=period,
        supporting_observation_count=len(supporting),
        total_evaluated_observations=len(supporting) + len(contradictory),
        supporting_evidence=supporting,
        contradictory_evidence=contradictory,
        missing_data_count=missing_count,
        missing_or_contradictory_notes=conflict_notes,
        confidence=conf.level,
        confidence_details=conf,
        explanation=explanation,
        limitations=limitations,
    )
    return pattern, contradictory, []


def _analyze_screen_duration(
    rows: Sequence[_ObservationRow],
    total: int,
    period: HistoricalDateRange | None,
) -> tuple[DetectedPattern | None, list[PatternEvidence], list[str]]:
    valid = [r for r in rows if r.screen_time_hours is not None and r.stress_level is not None]
    missing = total - len(valid)
    if len(valid) < 2:
        return None, [], []

    hours = [r.screen_time_hours for r in valid if r.screen_time_hours is not None]
    max_hours = max(hours)
    min_hours = min(hours)
    if max_hours >= _HIGH_SCREEN_HOURS:
        threshold = _HIGH_SCREEN_HOURS
    elif max_hours >= _MIN_RELATIVE_SCREEN_HOURS and max_hours > min_hours:
        threshold = float(statistics.median(hours))
    else:
        return None, [], []

    supporting: list[PatternEvidence] = []
    contradictory: list[PatternEvidence] = []
    for r in valid:
        assert r.screen_time_hours is not None and r.stress_level is not None
        if r.screen_time_hours >= threshold and r.stress_level >= _ELEVATED_STRESS_THRESHOLD:
            supporting.append(
                PatternEvidence(
                    checkin_id=r.checkin_id,
                    observed_at=r.created_at,
                    factor="screen_usage_duration",
                    observation=(
                        f"Reported {r.screen_time_hours:.1f}h screen time alongside "
                        f"stress {r.stress_level}/10."
                    ),
                    stress_level=r.stress_level,
                    polarity="supporting",
                )
            )
        elif r.screen_time_hours >= threshold and r.stress_level <= _LOW_STRESS_THRESHOLD:
            contradictory.append(
                PatternEvidence(
                    checkin_id=r.checkin_id,
                    observed_at=r.created_at,
                    factor="screen_usage_duration",
                    observation=(
                        f"Reported {r.screen_time_hours:.1f}h screen time with low stress "
                        f"({r.stress_level}/10), contrasting with higher-stress days."
                    ),
                    stress_level=r.stress_level,
                    polarity="contradictory",
                )
            )
        elif r.screen_time_hours < threshold and r.stress_level >= _ELEVATED_STRESS_THRESHOLD:
            contradictory.append(
                PatternEvidence(
                    checkin_id=r.checkin_id,
                    observed_at=r.created_at,
                    factor="screen_usage_duration",
                    observation=(
                        f"Reported elevated stress ({r.stress_level}/10) despite lower "
                        f"screen time ({r.screen_time_hours:.1f}h)."
                    ),
                    stress_level=r.stress_level,
                    polarity="contradictory",
                )
            )

    explanation = (
        f"In {len(supporting)} check-in(s), screen duration >= {threshold:.1f}h co-occurred "
        f"with stress >= {_ELEVATED_STRESS_THRESHOLD}/10"
        + (
            f", alongside {len(contradictory)} contradictory observation(s)."
            if contradictory
            else "."
        )
        + " This reflects co-occurrence only, not causation."
    )
    return _assemble_factor_result(
        pattern_id="pattern-screen-duration",
        factor="screen_usage_duration",
        factor_label=f"Higher screen duration (>= {threshold:.1f}h)",
        period=period,
        supporting=supporting,
        contradictory=contradictory,
        missing_count=missing,
        total_checkins=total,
        explanation=explanation,
        limitations=[
            "Screen duration totals do not distinguish work tasks from leisure or passive viewing.",
        ],
    )


def _analyze_screen_timing(
    rows: Sequence[_ObservationRow],
    total: int,
    period: HistoricalDateRange | None,
) -> tuple[DetectedPattern | None, list[PatternEvidence], list[str]]:
    valid = [r for r in rows if r.screen_usage_timing and r.stress_level is not None]
    missing = total - len(valid)
    if len(valid) < 2:
        return None, [], []

    supporting: list[PatternEvidence] = []
    contradictory: list[PatternEvidence] = []
    for r in valid:
        assert r.screen_usage_timing is not None and r.stress_level is not None
        lowered = r.screen_usage_timing.lower()
        is_late = any(tok in lowered for tok in _LATE_NIGHT_TOKENS)
        if is_late and r.stress_level >= _ELEVATED_STRESS_THRESHOLD:
            supporting.append(
                PatternEvidence(
                    checkin_id=r.checkin_id,
                    observed_at=r.created_at,
                    factor="screen_usage_timing",
                    observation=(
                        f"Screen timing '{r.screen_usage_timing}' co-occurred with "
                        f"stress {r.stress_level}/10."
                    ),
                    stress_level=r.stress_level,
                    polarity="supporting",
                )
            )
        elif is_late and r.stress_level <= _LOW_STRESS_THRESHOLD:
            contradictory.append(
                PatternEvidence(
                    checkin_id=r.checkin_id,
                    observed_at=r.created_at,
                    factor="screen_usage_timing",
                    observation=(
                        f"Late/pre-sleep screen timing '{r.screen_usage_timing}' occurred "
                        f"with low stress ({r.stress_level}/10)."
                    ),
                    stress_level=r.stress_level,
                    polarity="contradictory",
                )
            )
        elif not is_late and r.stress_level >= _ELEVATED_STRESS_THRESHOLD:
            contradictory.append(
                PatternEvidence(
                    checkin_id=r.checkin_id,
                    observed_at=r.created_at,
                    factor="screen_usage_timing",
                    observation=(
                        f"Elevated stress ({r.stress_level}/10) occurred with non-late screen "
                        f"timing '{r.screen_usage_timing}'."
                    ),
                    stress_level=r.stress_level,
                    polarity="contradictory",
                )
            )

    explanation = (
        f"Late-night or pre-sleep screen timing co-occurred with elevated stress in "
        f"{len(supporting)} check-in(s). This indicates temporal association only, not causation."
    )
    return _assemble_factor_result(
        pattern_id="pattern-screen-timing",
        factor="screen_usage_timing",
        factor_label="Late-night or pre-sleep screen timing",
        period=period,
        supporting=supporting,
        contradictory=contradictory,
        missing_count=missing,
        total_checkins=total,
        explanation=explanation,
        limitations=[
            "Free-text screen_usage_timing values vary in phrasing and do not capture exact "
            "bedtime intervals.",
        ],
    )


def _analyze_sleep_duration(
    rows: Sequence[_ObservationRow],
    total: int,
    period: HistoricalDateRange | None,
) -> tuple[DetectedPattern | None, list[PatternEvidence], list[str]]:
    valid = [r for r in rows if r.sleep_hours is not None and r.stress_level is not None]
    missing = total - len(valid)
    sleep_note = (
        "Only self-reported sleep duration (sleep_hours) is collected in the current schema; "
        "sleep quality is not recorded."
    )
    if len(valid) < 2:
        return None, [], ([sleep_note] if any(r.sleep_hours is not None for r in rows) else [])

    supporting: list[PatternEvidence] = []
    contradictory: list[PatternEvidence] = []
    for r in valid:
        assert r.sleep_hours is not None and r.stress_level is not None
        if r.sleep_hours <= _LOW_SLEEP_HOURS and r.stress_level >= _ELEVATED_STRESS_THRESHOLD:
            supporting.append(
                PatternEvidence(
                    checkin_id=r.checkin_id,
                    observed_at=r.created_at,
                    factor="sleep_duration",
                    observation=(
                        f"Short sleep ({r.sleep_hours:.1f}h) co-occurred with "
                        f"stress {r.stress_level}/10."
                    ),
                    stress_level=r.stress_level,
                    polarity="supporting",
                )
            )
        elif r.sleep_hours <= _LOW_SLEEP_HOURS and r.stress_level <= _LOW_STRESS_THRESHOLD:
            contradictory.append(
                PatternEvidence(
                    checkin_id=r.checkin_id,
                    observed_at=r.created_at,
                    factor="sleep_duration",
                    observation=(
                        f"Short sleep ({r.sleep_hours:.1f}h) occurred with low stress "
                        f"({r.stress_level}/10)."
                    ),
                    stress_level=r.stress_level,
                    polarity="contradictory",
                )
            )
        elif (
            r.sleep_hours >= _ADEQUATE_SLEEP_HOURS
            and r.stress_level >= _ELEVATED_STRESS_THRESHOLD
        ):
            contradictory.append(
                PatternEvidence(
                    checkin_id=r.checkin_id,
                    observed_at=r.created_at,
                    factor="sleep_duration",
                    observation=(
                        f"Elevated stress ({r.stress_level}/10) occurred despite "
                        f"{r.sleep_hours:.1f}h of sleep."
                    ),
                    stress_level=r.stress_level,
                    polarity="contradictory",
                )
            )

    explanation = (
        f"Shorter sleep duration (<= {_LOW_SLEEP_HOURS:.1f}h) co-occurred with elevated stress "
        f"in {len(supporting)} check-in(s). Co-occurrence does not establish whether sleep "
        "affected stress or stress disrupted sleep."
    )
    return _assemble_factor_result(
        pattern_id="pattern-sleep-duration",
        factor="sleep_duration",
        factor_label=f"Reduced sleep duration (<= {_LOW_SLEEP_HOURS:.1f}h)",
        period=period,
        supporting=supporting,
        contradictory=contradictory,
        missing_count=missing,
        total_checkins=total,
        explanation=explanation,
        limitations=[sleep_note],
    )


def _analyze_workload(
    rows: Sequence[_ObservationRow],
    total: int,
    period: HistoricalDateRange | None,
) -> tuple[DetectedPattern | None, list[PatternEvidence], list[str]]:
    valid = [r for r in rows if r.workload is not None and r.stress_level is not None]
    missing = total - len(valid)
    if len(valid) < 2:
        return None, [], []

    supporting: list[PatternEvidence] = []
    contradictory: list[PatternEvidence] = []
    for r in valid:
        assert r.workload is not None and r.stress_level is not None
        if r.workload == "high" and r.stress_level >= _ELEVATED_STRESS_THRESHOLD:
            supporting.append(
                PatternEvidence(
                    checkin_id=r.checkin_id,
                    observed_at=r.created_at,
                    factor="workload",
                    observation=(
                        f"High workload co-occurred with stress {r.stress_level}/10."
                    ),
                    stress_level=r.stress_level,
                    polarity="supporting",
                )
            )
        elif r.workload == "high" and r.stress_level <= _LOW_STRESS_THRESHOLD:
            contradictory.append(
                PatternEvidence(
                    checkin_id=r.checkin_id,
                    observed_at=r.created_at,
                    factor="workload",
                    observation=(
                        f"High workload occurred with low stress ({r.stress_level}/10)."
                    ),
                    stress_level=r.stress_level,
                    polarity="contradictory",
                )
            )
        elif r.workload == "low" and r.stress_level >= _ELEVATED_STRESS_THRESHOLD:
            contradictory.append(
                PatternEvidence(
                    checkin_id=r.checkin_id,
                    observed_at=r.created_at,
                    factor="workload",
                    observation=(
                        f"Elevated stress ({r.stress_level}/10) occurred despite low workload."
                    ),
                    stress_level=r.stress_level,
                    polarity="contradictory",
                )
            )

    explanation = (
        f"High self-reported workload co-occurred with elevated stress in {len(supporting)} "
        "check-in(s). This describes overlap across records without implying single-factor cause."
    )
    return _assemble_factor_result(
        pattern_id="pattern-workload",
        factor="workload",
        factor_label="High self-reported workload",
        period=period,
        supporting=supporting,
        contradictory=contradictory,
        missing_count=missing,
        total_checkins=total,
        explanation=explanation,
        limitations=[
            "Workload ratings are categorical (low/moderate/high) without task-type breakdown.",
        ],
    )


def _analyze_reported_factors(
    rows: Sequence[_ObservationRow],
    total: int,
    period: HistoricalDateRange | None,
) -> list[tuple[DetectedPattern | None, list[PatternEvidence], list[str]]]:
    by_key: dict[str, tuple[str, list[_ObservationRow]]] = {}
    for r in rows:
        seen_in_row: set[str] = set()
        for factor_text in r.reported_factors:
            key = factor_text.lower()
            if key in seen_in_row:
                continue
            seen_in_row.add(key)
            if key not in by_key:
                by_key[key] = (factor_text, [])
            by_key[key][1].append(r)

    results: list[tuple[DetectedPattern | None, list[PatternEvidence], list[str]]] = []
    ordered_keys = sorted(by_key.keys(), key=lambda k: (-len(by_key[k][1]), k))
    for idx, key in enumerate(ordered_keys[:3], start=1):
        label, matched_rows = by_key[key]
        if len(matched_rows) < 2:
            continue
        supporting: list[PatternEvidence] = []
        contradictory: list[PatternEvidence] = []
        for r in matched_rows:
            if r.stress_level is not None and r.stress_level <= _LOW_STRESS_THRESHOLD:
                contradictory.append(
                    PatternEvidence(
                        checkin_id=r.checkin_id,
                        observed_at=r.created_at,
                        factor="reported_stress_factor",
                        observation=(
                            f"Mentioned '{label}' while reporting low stress "
                            f"({r.stress_level}/10)."
                        ),
                        stress_level=r.stress_level,
                        polarity="contradictory",
                    )
                )
            else:
                supporting.append(
                    PatternEvidence(
                        checkin_id=r.checkin_id,
                        observed_at=r.created_at,
                        factor="reported_stress_factor",
                        observation=f"Repeatedly reported stress factor/indicator: '{label}'.",
                        stress_level=r.stress_level,
                        polarity="supporting",
                    )
                )
        results.append(
            _assemble_factor_result(
                pattern_id=f"pattern-reported-factor-{idx}",
                factor="reported_stress_factor",
                factor_label=f"Repeated factor: {label}",
                period=period,
                supporting=supporting,
                contradictory=contradictory,
                missing_count=0,
                total_checkins=total,
                explanation=(
                    f"'{label}' appeared in {len(supporting)} prior check-in(s) as a "
                    "self-reported stress indicator or tentative factor."
                ),
                limitations=[
                    "Textual factor recurrence reflects recurring wording across summaries and "
                    "is not a clinical or causal metric.",
                ],
            )
        )
    return results


def _analyze_recommendation_outcomes(
    rows: Sequence[_ObservationRow],
    feedback: Sequence[RecommendationFeedback],
    total: int,
    period: HistoricalDateRange | None,
) -> tuple[DetectedPattern | None, list[PatternEvidence], list[str]]:
    if not feedback:
        return None, [], []

    by_checkin = {r.checkin_id: r for r in rows}
    supporting: list[PatternEvidence] = []
    contradictory: list[PatternEvidence] = []
    missing_outcomes = 0
    skipped_count = 0

    for fb in sorted(feedback, key=lambda item: item.recorded_at):
        if fb.user_action_status == "skipped":
            skipped_count += 1
            continue
        if fb.user_action_status not in {"completed", "tried"}:
            continue

        row = by_checkin.get(fb.checkin_id)
        baseline_stress = row.stress_level if row is not None else None
        after_stress = fb.observed_stress_after_activity
        if baseline_stress is None or after_stress is None:
            missing_outcomes += 1
            continue

        if after_stress < baseline_stress:
            supporting.append(
                PatternEvidence(
                    checkin_id=fb.checkin_id,
                    observed_at=fb.recorded_at,
                    factor="recommendation_follow_through",
                    observation=(
                        f"Status '{fb.user_action_status}' on '{fb.recommendation_id}': "
                        f"post-activity stress {after_stress}/10 vs check-in {baseline_stress}/10 "
                        "(temporal sequence only; does not prove activity caused change)."
                    ),
                    stress_level=after_stress,
                    polarity="supporting",
                )
            )
        else:
            contradictory.append(
                PatternEvidence(
                    checkin_id=fb.checkin_id,
                    observed_at=fb.recorded_at,
                    factor="recommendation_follow_through",
                    observation=(
                        f"Status '{fb.user_action_status}' on '{fb.recommendation_id}': "
                        f"post-activity stress {after_stress}/10 was not lower than check-in "
                        f"{baseline_stress}/10."
                    ),
                    stress_level=after_stress,
                    polarity="contradictory",
                )
            )

    notes: list[str] = []
    if skipped_count:
        notes.append(
            f"{skipped_count} recommendation(s) were marked 'skipped'; follow-through outcomes "
            "cannot be assessed for skipped activities."
        )

    explanation = (
        f"Across {len(supporting)} completed/tried recommendation(s), reported stress after the "
        "activity was lower than check-in stress. Temporal order alone does NOT prove the "
        "recommendation caused the stress reduction."
    )
    limitations = [
        "Lower stress recorded after an activity is observational only and must never be "
        "interpreted as proof that the recommendation worked or caused improvement.",
        *notes,
    ]
    return _assemble_factor_result(
        pattern_id="pattern-recommendation-follow-through",
        factor="recommendation_follow_through",
        factor_label="Post-recommendation stress observations (non-causal)",
        period=period,
        supporting=supporting,
        contradictory=contradictory,
        missing_count=missing_outcomes,
        total_checkins=total,
        explanation=explanation,
        limitations=limitations,
    )


def _compute_overall_confidence(
    *,
    total_checkins: int,
    trend: TrendSummary,
    patterns: Sequence[DetectedPattern],
    contradictions: Sequence[PatternEvidence],
    missing_summary: dict[str, int],
) -> tuple[PatternConfidence, bool]:
    has_trend = trend.direction != "insufficient_data"
    supporting_total = sum(p.supporting_observation_count for p in patterns)
    contradictory_total = len(contradictions)
    denom = supporting_total + contradictory_total
    consistency = round(supporting_total / denom, 3) if denom > 0 else None

    if total_checkins < 3 or (not patterns and not has_trend):
        return (
            PatternConfidence(
                level="insufficient",
                observation_count=total_checkins,
                supporting_count=supporting_total,
                contradictory_count=contradictory_total,
                consistency_ratio=consistency,
                data_quality="insufficient",
                rationale=(
                    f"Evidence across {total_checkins} check-in(s) is insufficient to establish "
                    "recurring patterns or a stress trend."
                ),
            ),
            True,
        )

    if any(p.confidence == "moderate" for p in patterns) and not contradictions:
        return (
            PatternConfidence(
                level="moderate",
                observation_count=total_checkins,
                supporting_count=supporting_total,
                contradictory_count=0,
                consistency_ratio=consistency,
                data_quality="good",
                rationale=(
                    f"Analyzed {total_checkins} check-ins with consistent supporting observations "
                    f"and trend '{trend.direction}'."
                ),
            ),
            False,
        )

    if (
        has_trend
        and trend.observation_count >= 5
        and contradictory_total == 0
        and missing_summary.get("stress_level", 0) == 0
        and not patterns
    ):
        # Clear multi-day stress trend without conflicts, though lifestyle associations are absent.
        return (
            PatternConfidence(
                level="limited",
                observation_count=total_checkins,
                supporting_count=0,
                contradictory_count=0,
                consistency_ratio=None,
                data_quality="fair",
                rationale=(
                    f"Stress trend '{trend.direction}' is supported across "
                    f"{trend.observation_count} check-ins, while lifestyle factor associations "
                    "lack enough evidence."
                ),
            ),
            False,
        )

    if not patterns and contradictory_total > supporting_total:
        return (
            PatternConfidence(
                level="insufficient",
                observation_count=total_checkins,
                supporting_count=supporting_total,
                contradictory_count=contradictory_total,
                consistency_ratio=consistency,
                data_quality="sparse",
                rationale=(
                    f"Observations across {total_checkins} check-ins conflict "
                    f"({contradictory_total} contradictory) without a consistent pattern."
                ),
            ),
            True,
        )

    conflict_suffix = (
        f" Conflicting evidence ({contradictory_total} contradictory observation(s)) limits "
        "confidence."
        if contradictory_total
        else ""
    )
    return (
        PatternConfidence(
            level="limited",
            observation_count=total_checkins,
            supporting_count=supporting_total,
            contradictory_count=contradictory_total,
            consistency_ratio=consistency,
            data_quality="sparse" if total_checkins < 4 else "fair",
            rationale=(
                f"Evidence across {total_checkins} check-ins supports only limited conclusions."
                + conflict_suffix
            ),
        ),
        False,
    )


def _dedupe_evidence(items: Sequence[PatternEvidence]) -> list[PatternEvidence]:
    seen: set[tuple[str, str, str]] = set()
    deduped: list[PatternEvidence] = []
    for item in items:
        key = (item.checkin_id, item.factor, item.observation)
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def _unique_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out
