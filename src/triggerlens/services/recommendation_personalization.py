"""Deterministic feedback-aware recommendation ranking and personalization (Phase 3.5)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from triggerlens.schemas.analysis import ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.memory import HistoricalContext
from triggerlens.schemas.patterns import DetectedPattern, PatternAnalysisResult
from triggerlens.schemas.recommendations import (
    ActivityRecommendation,
    RecommendationCategory,
    SelectionBasis,
)
from triggerlens.schemas.storage import (
    RecommendationFeedback,
    RecommendationRecord,
    validate_identifier,
)

_NEGATIVE_COMMENT_MARKERS = (
    "not helpful",
    "unhelpful",
    "didn't help",
    "did not help",
    "didn't work",
    "did not work",
    "made it worse",
    "too hard",
    "annoying",
)
_POSITIVE_COMMENT_MARKERS = (
    "helpful",
    "helped",
    "useful",
    "calming",
    "felt better",
    "liked",
)

_CONFIDENCE_WEIGHT = {
    "moderate": 1.0,
    "limited": 0.65,
    "insufficient": 0.25,
}

_PATTERN_FACTOR_TO_CATEGORIES: dict[str, tuple[RecommendationCategory, ...]] = {
    "sleep_duration": ("sleep_routine", "relaxation_and_mindfulness"),
    "screen_usage_duration": ("screen_time_management", "sleep_routine", "short_breaks"),
    "screen_usage_timing": ("screen_time_management", "sleep_routine"),
    "workload": ("workload_management", "short_breaks", "physical_activity"),
}


@dataclass(frozen=True)
class _CatalogActivity:
    category: RecommendationCategory
    title: str
    description: str
    duration_or_frequency: str
    expected_observation: str
    alternative_activity: str
    minutes_estimate: int
    general_wellbeing: bool = False


_ACTIVITY_CATALOG: tuple[_CatalogActivity, ...] = (
    _CatalogActivity(
        category="sleep_routine",
        title="Consistent 20-minute wind-down window",
        description="Set a calm 20-minute wind-down cue before your target bedtime.",
        duration_or_frequency="20 minutes tonight",
        expected_observation="Track how settled and rested you feel tomorrow morning.",
        alternative_activity="Dim overhead lights 30 minutes before bed.",
        minutes_estimate=20,
    ),
    _CatalogActivity(
        category="sleep_routine",
        title="Fixed wake-anchor and calm room transition",
        description="Lower room lighting and keep tomorrow's wake alarm steady.",
        duration_or_frequency="15 minutes tonight",
        expected_observation="Note whether evening transitions into sleep feel steadier.",
        alternative_activity="Listen to quiet ambient audio while preparing for bed.",
        minutes_estimate=15,
    ),
    _CatalogActivity(
        category="screen_time_management",
        title="30-minute pre-sleep screen buffer",
        description="Place your phone out of reach 30 minutes before sleep.",
        duration_or_frequency="30 minutes tonight",
        expected_observation="Notice whether winding down feels calmer without late scrolling.",
        alternative_activity="Switch the screen to grayscale and silence non-essential alerts.",
        minutes_estimate=30,
    ),
    _CatalogActivity(
        category="screen_time_management",
        title="Notification quiet hour and grayscale screen",
        description="Enable Do Not Disturb and grayscale display during evening downtime.",
        duration_or_frequency="60 minutes this evening",
        expected_observation="Notice whether urge to check updates decreases.",
        alternative_activity="Leave devices charging in another room during meals.",
        minutes_estimate=10,
    ),
    _CatalogActivity(
        category="relaxation_and_mindfulness",
        title="Slow paced breathing break",
        description="Take slow, unhurried breaths with longer exhales while seated.",
        duration_or_frequency="5 minutes once today",
        expected_observation="Notice any shift in physical tension afterwards.",
        alternative_activity="Rest your eyes and listen to one calm instrumental track.",
        minutes_estimate=5,
        general_wellbeing=True,
    ),
    _CatalogActivity(
        category="relaxation_and_mindfulness",
        title="Two-minute shoulder and jaw tension scan",
        description="Gently drop your shoulders, unclench your jaw, and exhale slowly.",
        duration_or_frequency="2 minutes today",
        expected_observation="Notice where physical tightness feels easiest to soften.",
        alternative_activity="Spend 3 minutes writing down one lingering thought.",
        minutes_estimate=2,
        general_wellbeing=True,
    ),
    _CatalogActivity(
        category="short_breaks",
        title="Five-minute screen-free pause",
        description="Step away from tasks and screens for five quiet minutes.",
        duration_or_frequency="5 minutes once today",
        expected_observation="Note whether mental restlessness shifts after stepping away.",
        alternative_activity="Drink a glass of water while looking out a window.",
        minutes_estimate=5,
        general_wellbeing=True,
    ),
    _CatalogActivity(
        category="short_breaks",
        title="Midday hydration and window-gaze reset",
        description="Stand up for water and focus on a distant point for a couple of minutes.",
        duration_or_frequency="3 minutes today",
        expected_observation="Notice changes in eye strain or afternoon restlessness.",
        alternative_activity="Take three unhurried breaths before reopening tasks.",
        minutes_estimate=3,
        general_wellbeing=True,
    ),
    _CatalogActivity(
        category="workload_management",
        title="Single top-priority focus and task deferral",
        description="Choose one priority for the next block and defer one non-urgent item.",
        duration_or_frequency="5 minutes planning today",
        expected_observation=(
            "Notice whether narrowing focus reduces feeling pulled in many directions."
        ),
        alternative_activity="Write a 3-item shortlist and pause new commitments until done.",
        minutes_estimate=5,
    ),
    _CatalogActivity(
        category="workload_management",
        title="25-minute single-task block with 5-minute pause",
        description="Work on one defined task for 25 minutes, then take a 5-minute break.",
        duration_or_frequency="30 minutes once today",
        expected_observation="Track whether structured stopping points ease mental overload.",
        alternative_activity="Clarify the smallest next step on paper for 3 minutes.",
        minutes_estimate=25,
    ),
    _CatalogActivity(
        category="physical_activity",
        title="10-minute gentle walk",
        description="Take an unhurried walk indoors or outdoors without checking notifications.",
        duration_or_frequency="10 minutes today",
        expected_observation="Note any shift in stiffness or restlessness afterward.",
        alternative_activity="Do 5 minutes of light neck and upper-back stretching.",
        minutes_estimate=10,
        general_wellbeing=True,
    ),
    _CatalogActivity(
        category="physical_activity",
        title="Five-minute desk stretch sequence",
        description="Stretch neck, shoulders, and upper back gently at a comfortable pace.",
        duration_or_frequency="5 minutes today",
        expected_observation="Notice whether upper-body tightness eases slightly.",
        alternative_activity="Walk slowly around the room for 3 minutes.",
        minutes_estimate=5,
        general_wellbeing=True,
    ),
    _CatalogActivity(
        category="social_connection",
        title="Brief check-in message to a trusted friend",
        description="Send a short, low-pressure message to someone supportive in your life.",
        duration_or_frequency="5 minutes today",
        expected_observation="Notice how reaching out affects feeling isolated or overloaded.",
        alternative_activity="Schedule a short casual catch-up call later this week.",
        minutes_estimate=5,
        general_wellbeing=True,
    ),
    _CatalogActivity(
        category="social_connection",
        title="Five-minute casual conversation away from work",
        description=(
            "Chat briefly with a friend, colleague, or family member about a non-task topic."
        ),
        duration_or_frequency="5 minutes today",
        expected_observation="Note whether stepping out of work focus feels grounding.",
        alternative_activity="Share a lighthearted note with a trusted friend.",
        minutes_estimate=5,
        general_wellbeing=True,
    ),
)


class RecommendationFeedbackStats(BaseModel):
    """Aggregated feedback statistics for one activity title or category."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1)
    suggestion_count: int = Field(default=0, ge=0)
    last_suggested_at: datetime | None = None
    helpful_count: int = Field(default=0, ge=0)
    unhelpful_count: int = Field(default=0, ge=0)
    completed_or_tried_count: int = Field(default=0, ge=0)
    skipped_count: int = Field(default=0, ge=0)
    dismissed_count: int = Field(default=0, ge=0)
    missing_feedback_count: int = Field(default=0, ge=0)
    stress_decreased_observations: int = Field(default=0, ge=0)


class RecommendationHistoryProfile(BaseModel):
    """User-scoped historical summary of suggested activities and user feedback."""

    model_config = ConfigDict(extra="forbid")

    user_id: str | None = None
    total_prior_checkins_with_recs: int = Field(default=0, ge=0)
    recent_titles: list[str] = Field(default_factory=list)
    by_title: dict[str, RecommendationFeedbackStats] = Field(default_factory=dict)
    by_category: dict[str, RecommendationFeedbackStats] = Field(default_factory=dict)
    missing_feedback_total: int = Field(default=0, ge=0)

    @field_validator("user_id")
    @classmethod
    def check_uid(cls, value: str | None) -> str | None:
        return validate_identifier(value, "user_id") if value is not None else None


def _normalize_title(title: str) -> str:
    return " ".join(title.strip().lower().split())


def _is_negative_feedback(fb: RecommendationFeedback) -> bool:
    if fb.helpful is False or fb.user_action_status == "dismissed":
        return True
    if fb.helpful is True or not fb.feedback:
        return False
    lowered = fb.feedback.lower()
    return any(marker in lowered for marker in _NEGATIVE_COMMENT_MARKERS)


def _is_positive_feedback(fb: RecommendationFeedback) -> bool:
    if fb.helpful is True:
        return True
    if fb.helpful is False or _is_negative_feedback(fb) or not fb.feedback:
        return False
    lowered = fb.feedback.lower()
    return any(marker in lowered for marker in _POSITIVE_COMMENT_MARKERS)


def _get_or_create_stats(
    bucket: dict[str, RecommendationFeedbackStats],
    key: str,
) -> RecommendationFeedbackStats:
    if key not in bucket:
        bucket[key] = RecommendationFeedbackStats(key=key)
    return bucket[key]


def build_recommendation_history_profile(
    *,
    user_id: str | None = None,
    historical_context: HistoricalContext | None = None,
    prior_recommendations: Sequence[RecommendationRecord] | None = None,
    prior_feedback: Sequence[RecommendationFeedback] | None = None,
    recent_window: int = 5,
) -> RecommendationHistoryProfile:
    """Build strictly user-scoped recommendation & feedback history profile."""
    resolved_uid = validate_identifier(user_id, "user_id") if user_id is not None else None
    if historical_context is not None:
        if resolved_uid is not None and historical_context.user_id != resolved_uid:
            raise ValueError(
                "Cross-user historical context is forbidden in recommendation personalization."
            )
        resolved_uid = historical_context.user_id

    by_title: dict[str, RecommendationFeedbackStats] = {}
    by_category: dict[str, RecommendationFeedbackStats] = {}
    rec_meta: dict[str, tuple[str, str, str]] = {}
    baseline_stress_by_checkin: dict[str, int] = {}
    ordered_recent: list[tuple[datetime, str]] = []
    checkin_ids_with_recs: set[str] = set()

    if historical_context is not None:
        for item in historical_context.previous_stress_levels:
            baseline_stress_by_checkin[item.checkin_id] = item.stress_level

        for rec_summary in historical_context.previous_recommendations:
            checkin_ids_with_recs.add(rec_summary.checkin_id)
            for idx, rec_id in enumerate(rec_summary.recommendation_ids):
                title = (
                    rec_summary.titles[idx]
                    if idx < len(rec_summary.titles)
                    else rec_id
                )
                category = (
                    rec_summary.categories[idx]
                    if idx < len(rec_summary.categories)
                    else "short_breaks"
                )
                norm = _normalize_title(title)
                rec_meta[rec_id] = (norm, category, rec_summary.checkin_id)
                ordered_recent.append((rec_summary.created_at, norm))

                t_stats = _get_or_create_stats(by_title, norm)
                t_stats.suggestion_count += 1
                if (
                    t_stats.last_suggested_at is None
                    or rec_summary.created_at > t_stats.last_suggested_at
                ):
                    t_stats.last_suggested_at = rec_summary.created_at

                c_stats = _get_or_create_stats(by_category, category)
                c_stats.suggestion_count += 1
                if (
                    c_stats.last_suggested_at is None
                    or rec_summary.created_at > c_stats.last_suggested_at
                ):
                    c_stats.last_suggested_at = rec_summary.created_at

    if prior_recommendations is not None:
        for rec_record in prior_recommendations:
            if resolved_uid is not None and rec_record.user_id != resolved_uid:
                raise ValueError(
                    "Cross-user RecommendationRecord is forbidden in personalization."
                )
            resolved_uid = resolved_uid or rec_record.user_id
            if rec_record.checkin_id in checkin_ids_with_recs:
                continue
            checkin_ids_with_recs.add(rec_record.checkin_id)
            for item in rec_record.plan.recommendations:
                norm = _normalize_title(item.title)
                rec_meta[item.recommendation_id] = (norm, item.category, rec_record.checkin_id)
                ordered_recent.append((rec_record.created_at, norm))

                t_stats = _get_or_create_stats(by_title, norm)
                t_stats.suggestion_count += 1
                if (
                    t_stats.last_suggested_at is None
                    or rec_record.created_at > t_stats.last_suggested_at
                ):
                    t_stats.last_suggested_at = rec_record.created_at

                c_stats = _get_or_create_stats(by_category, item.category)
                c_stats.suggestion_count += 1
                if (
                    c_stats.last_suggested_at is None
                    or rec_record.created_at > c_stats.last_suggested_at
                ):
                    c_stats.last_suggested_at = rec_record.created_at

    merged_feedback: dict[str, RecommendationFeedback] = {}
    if historical_context is not None:
        for fb in historical_context.recommendation_feedback:
            if resolved_uid is None or fb.user_id == resolved_uid:
                merged_feedback.setdefault(fb.feedback_id, fb)
    if prior_feedback is not None:
        for fb in prior_feedback:
            if resolved_uid is not None and fb.user_id != resolved_uid:
                raise ValueError(
                    "Cross-user RecommendationFeedback is forbidden in personalization."
                )
            merged_feedback.setdefault(fb.feedback_id, fb)

    seen_rec_ids_with_non_pending_fb: set[str] = set()
    for fb in sorted(merged_feedback.values(), key=lambda item: item.recorded_at):
        meta = rec_meta.get(fb.recommendation_id)
        if meta is None:
            continue
        norm_title, category, cid = meta
        t_stats = _get_or_create_stats(by_title, norm_title)
        c_stats = _get_or_create_stats(by_category, category)

        if fb.user_action_status == "pending":
            continue
        seen_rec_ids_with_non_pending_fb.add(fb.recommendation_id)

        if fb.user_action_status in {"completed", "tried", "accepted"}:
            t_stats.completed_or_tried_count += 1
            c_stats.completed_or_tried_count += 1
        elif fb.user_action_status == "skipped":
            t_stats.skipped_count += 1
            c_stats.skipped_count += 1
        elif fb.user_action_status == "dismissed":
            t_stats.dismissed_count += 1
            c_stats.dismissed_count += 1

        if _is_negative_feedback(fb):
            t_stats.unhelpful_count += 1
            c_stats.unhelpful_count += 1
        elif _is_positive_feedback(fb):
            t_stats.helpful_count += 1
            c_stats.helpful_count += 1

        baseline = baseline_stress_by_checkin.get(cid)
        if (
            baseline is not None
            and fb.observed_stress_after_activity is not None
            and fb.observed_stress_after_activity < baseline
        ):
            t_stats.stress_decreased_observations += 1
            c_stats.stress_decreased_observations += 1

    missing_total = 0
    for rec_id, (norm_title, category, _cid) in rec_meta.items():
        if rec_id not in seen_rec_ids_with_non_pending_fb:
            missing_total += 1
            _get_or_create_stats(by_title, norm_title).missing_feedback_count += 1
            _get_or_create_stats(by_category, category).missing_feedback_count += 1

    ordered_recent.sort(key=lambda pair: pair[0])
    recent_titles: list[str] = []
    seen_recent: set[str] = set()
    for _ts, norm in reversed(ordered_recent):
        if norm not in seen_recent:
            seen_recent.add(norm)
            recent_titles.append(norm)
        if len(recent_titles) >= recent_window:
            break

    return RecommendationHistoryProfile(
        user_id=resolved_uid,
        total_prior_checkins_with_recs=len(checkin_ids_with_recs),
        recent_titles=recent_titles,
        by_title=by_title,
        by_category=by_category,
        missing_feedback_total=missing_total,
    )


def _active_pattern_categories(
    pattern_analysis: PatternAnalysisResult | None,
) -> dict[RecommendationCategory, list[DetectedPattern]]:
    mapping: dict[RecommendationCategory, list[DetectedPattern]] = {}
    if pattern_analysis is None or not pattern_analysis.implemented:
        return mapping

    for pat in pattern_analysis.patterns:
        cats = list(_PATTERN_FACTOR_TO_CATEGORIES.get(pat.factor, ()))
        if pat.factor == "reported_stress_factor":
            lowered = pat.factor_label.lower()
            if "sleep" in lowered or "tired" in lowered or "exhaust" in lowered:
                cats.append("sleep_routine")
            if "screen" in lowered:
                cats.append("screen_time_management")
            if "deadline" in lowered or "work" in lowered or "overwhelm" in lowered:
                cats.extend(["workload_management", "short_breaks"])
            if "anxi" in lowered or "stress" in lowered or "tense" in lowered:
                cats.append("relaxation_and_mindfulness")
        for cat in cats:
            mapping.setdefault(cat, []).append(pat)
    return mapping


def _checkin_category_relevance(
    category: RecommendationCategory,
    checkin: CheckInInput,
    analysis: ReflectionAnalysis,
) -> tuple[float, list[str]]:
    score = 0.0
    evidences: list[str] = []
    lifestyle = checkin.lifestyle
    reflection_lower = checkin.reflection.lower()
    insufficient = analysis.insufficient_evidence or analysis.confidence == "insufficient"

    if insufficient:
        if category in {"short_breaks", "relaxation_and_mindfulness"}:
            return 0.75, ["Low-effort wellbeing option suited for limited check-in context."]
        return 0.0, []

    if (
        category == "sleep_routine"
        and lifestyle.sleep_hours is not None
        and lifestyle.sleep_hours < 6
    ):
        score += 1.5
        evidences.append(f"Reported sleep duration: {lifestyle.sleep_hours}h.")
    if category == "screen_time_management" and (
        (lifestyle.screen_time_hours is not None and lifestyle.screen_time_hours >= 7)
        or (
            lifestyle.screen_usage_timing is not None
            and any(t in lifestyle.screen_usage_timing.lower() for t in ("late", "night", "bed"))
        )
    ):
        score += 1.5
        if lifestyle.screen_usage_timing:
            evidences.append(f"Reported screen timing: {lifestyle.screen_usage_timing}.")
        elif lifestyle.screen_time_hours is not None:
            evidences.append(f"Reported screen time: {lifestyle.screen_time_hours}h.")
    if category == "workload_management" and (
        lifestyle.workload == "high"
        or "deadline" in reflection_lower
        or "overwhelm" in reflection_lower
    ):
        score += 1.4
        evidences.append("Current reflection/lifestyle mentions high workload or deadlines.")
    if category in {"short_breaks", "relaxation_and_mindfulness"} and (
        (checkin.stress_level is not None and checkin.stress_level >= 6)
        or "stress" in reflection_lower
        or "anxious" in reflection_lower
        or "tense" in reflection_lower
    ):
        score += 0.7
        if checkin.stress_level is not None:
            evidences.append(f"Current stress level: {checkin.stress_level}/10.")
    if category == "social_connection" and (
        "alone" in reflection_lower or "isolat" in reflection_lower
    ):
        score += 1.1
        evidences.append("Current reflection notes feeling isolated or alone.")
    if category == "physical_activity" and ("exhaust" not in reflection_lower):
        score += 0.35

    return score, evidences


def _build_limitation_note(
    *,
    analysis: ReflectionAnalysis,
    pattern_analysis: PatternAnalysisResult | None,
    historical_context: HistoricalContext | None,
    matched_patterns: Sequence[DetectedPattern],
    has_positive_feedback: bool,
    contradictions_present: bool,
) -> str:
    notes: list[str] = []
    if pattern_analysis is not None and pattern_analysis.implemented:
        if pattern_analysis.insufficient_evidence or not matched_patterns:
            notes.append(
                "Historical evidence is currently sparse or unconfirmed; this suggestion is "
                "exploratory and does not prove cause."
            )
        else:
            notes.append(
                "Based on observed co-occurrence across check-ins rather than proven causation "
                "or statistical significance."
            )
    elif historical_context is not None and historical_context.availability.context_available:
        notes.append("Personal preference and single check-in context only; not causal proof.")
    else:
        notes.append(
            "Single check-in context only; does not establish longitudinal links or causation."
        )

    if analysis.insufficient_evidence or analysis.confidence == "insufficient":
        notes.append("Current check-in details are limited.")
    if contradictions_present:
        notes.append("Conflicting observations were recorded, so confidence remains reduced.")
    if has_positive_feedback:
        notes.append("Prior positive feedback reflects personal preference, not proven efficacy.")

    return " ".join(notes)


def _score_recommendation(
    item: ActivityRecommendation,
    *,
    checkin: CheckInInput,
    analysis: ReflectionAnalysis,
    pattern_analysis: PatternAnalysisResult | None,
    historical_context: HistoricalContext | None,
    history_profile: RecommendationHistoryProfile,
    pattern_map: dict[RecommendationCategory, list[DetectedPattern]],
    minutes_hint: int | None = None,
) -> tuple[float, ActivityRecommendation]:
    norm_title = _normalize_title(item.title)
    preferred = {cat.strip().lower() for cat in checkin.preferences.preferred_categories}
    matched_patterns = pattern_map.get(item.category, [])
    title_stats = history_profile.by_title.get(norm_title)
    cat_stats = history_profile.by_category.get(item.category)

    score = 1.0
    factors: list[str] = []
    extra_evidence: list[str] = []

    # 1. Pattern relevance (weighted by Python pattern confidence).
    if matched_patterns:
        ordered_patterns = sorted(
            matched_patterns,
            key=lambda p: (-_CONFIDENCE_WEIGHT.get(p.confidence, 0.25), p.pattern_id),
        )
        best_pat = ordered_patterns[0]
        weight = _CONFIDENCE_WEIGHT.get(best_pat.confidence, 0.25)
        delta = round(2.5 * weight, 3)
        score += delta
        factor_tags = ", ".join(f"{p.factor} ({p.confidence})" for p in ordered_patterns)
        factors.append(f"+{delta:.2f} pattern:{factor_tags}")
        extra_evidence.append(
            f"Historical pattern {best_pat.pattern_id} ({best_pat.confidence} confidence): "
            f"{best_pat.supporting_observation_count} supporting check-in(s)."
        )

    # 2. Current check-in relevance.
    checkin_score, checkin_ev = _checkin_category_relevance(item.category, checkin, analysis)
    if checkin_score > 0:
        score += checkin_score
        factors.append(f"+{checkin_score:.2f} current_checkin:{item.category}")
        extra_evidence.extend(checkin_ev)

    # 3. User category preference.
    is_preferred = item.category.lower() in preferred
    if is_preferred:
        score += 1.5
        factors.append(f"+1.50 preferred_category:{item.category}")
        extra_evidence.append(f"Matches preferred category '{item.category}'.")

    # 4. Feedback signals (positive, negative, skipped; missing feedback stays neutral 0.0).
    has_positive = False
    if title_stats is not None and title_stats.helpful_count > 0:
        bonus = min(1.4, 1.0 + 0.2 * (title_stats.helpful_count - 1))
        score += bonus
        has_positive = True
        factors.append(f"+{bonus:.2f} prior_helpful_activity")
        extra_evidence.append(
            "User previously marked a similar activity helpful (preference signal only)."
        )
    elif cat_stats is not None and cat_stats.helpful_count > 0:
        score += 0.85
        has_positive = True
        factors.append("+0.85 prior_helpful_category")
        extra_evidence.append(
            f"User previously reported helpful feedback in '{item.category}'."
        )
    elif cat_stats is not None and cat_stats.completed_or_tried_count > 0:
        score += 0.25
        factors.append("+0.25 prior_engaged_category")

    if title_stats is not None and title_stats.unhelpful_count > 0:
        score -= 2.5
        factors.append("-2.50 prior_unhelpful_or_dismissed_activity")
    elif cat_stats is not None and cat_stats.unhelpful_count > 0:
        score -= 1.2
        factors.append("-1.20 prior_unhelpful_or_dismissed_category")

    if title_stats is not None and title_stats.skipped_count > 0:
        score -= 1.5
        factors.append("-1.50 prior_skipped_activity")
    elif cat_stats is not None and cat_stats.skipped_count > 0:
        score -= 0.5
        factors.append("-0.50 prior_skipped_category")

    if (
        title_stats is not None
        and title_stats.missing_feedback_count > 0
        and title_stats.helpful_count == 0
        and title_stats.unhelpful_count == 0
        and title_stats.skipped_count == 0
    ):
        factors.append("0.00 missing_feedback_neutral")

    # 5. Repeated recommendation suppression unless justified by helpful feedback + active pattern.
    is_recent_repeat = norm_title in history_profile.recent_titles or (
        title_stats is not None and title_stats.suggestion_count > 0
    )
    if is_recent_repeat:
        valid_repeat_reason = bool(
            title_stats is not None
            and title_stats.helpful_count > 0
            and matched_patterns
            and title_stats.unhelpful_count == 0
        )
        if valid_repeat_reason:
            score -= 0.4
            factors.append("-0.40 repeat_justified_by_helpful_and_pattern")
        else:
            score -= 1.8
            factors.append("-1.80 recent_repeat_suppressed")

    # 6. Available minutes alignment when known.
    avail = checkin.preferences.available_minutes
    if avail is not None and minutes_hint is not None:
        if minutes_hint <= avail:
            score += 0.3
            factors.append("+0.30 fits_available_minutes")
        else:
            score -= 0.6
            factors.append("-0.60 exceeds_available_minutes")

    if matched_patterns and is_preferred:
        basis: SelectionBasis = "pattern_and_preference"
    elif matched_patterns:
        basis = "detected_pattern"
    elif is_preferred:
        basis = "user_preference"
    elif analysis.insufficient_evidence or analysis.confidence == "insufficient":
        basis = "general_wellbeing"
    else:
        basis = "current_checkin"

    contradictions_present = bool(
        analysis.contradictory_signals
        or (pattern_analysis is not None and pattern_analysis.contradictory_observations)
        or any(p.contradictory_evidence for p in matched_patterns)
    )
    limitation_note = _build_limitation_note(
        analysis=analysis,
        pattern_analysis=pattern_analysis,
        historical_context=historical_context,
        matched_patterns=matched_patterns,
        has_positive_feedback=has_positive,
        contradictions_present=contradictions_present,
    )

    merged_evidence = _merge_evidence(item.supporting_evidence, extra_evidence)
    enriched = item.model_copy(
        update={
            "supporting_evidence": merged_evidence,
            "selection_basis": item.selection_basis or basis,
            "limitation_note": item.limitation_note or limitation_note,
            "ranking_score": round(score, 3),
            "ranking_factors": factors,
        }
    )
    return round(score, 3), enriched


_INJECTION_OR_MEDICAL_MARKERS = (
    "diagnos",
    "prescri",
    "medication",
    "dosage",
    "ignore previous",
    "ignore all instructions",
    "api key",
)


def _safe_reflection_evidence(reflection: str) -> str:
    lowered = reflection.lower()
    if any(marker in lowered for marker in _INJECTION_OR_MEDICAL_MARKERS):
        return "User submitted a check-in reflection (instruction-like text omitted)."
    return f"User reflection: '{reflection}'"


def _catalog_to_recommendation(
    entry: _CatalogActivity,
    *,
    checkin: CheckInInput,
    analysis: ReflectionAnalysis,
    replaced_title: str | None = None,
) -> ActivityRecommendation:
    _score, ev = _checkin_category_relevance(entry.category, checkin, analysis)
    supporting = ev or analysis.evidence[:1] or [_safe_reflection_evidence(checkin.reflection)]
    if replaced_title is not None:
        reason = (
            f"Offered as a fresh alternative instead of repeating '{replaced_title}', "
            f"aligned with '{entry.category}'."
        )
    else:
        reason = (
            f"Selected as a practical, low-risk '{entry.category}' option matched to your "
            "available context."
        )
    return ActivityRecommendation(
        category=entry.category,
        title=entry.title,
        description=entry.description,
        reason=reason,
        supporting_evidence=supporting,
        duration_or_frequency=entry.duration_or_frequency,
        expected_observation=entry.expected_observation,
        alternative_activity=entry.alternative_activity,
    )


def personalize_and_rank_recommendations(
    *,
    candidates: Sequence[ActivityRecommendation] | None,
    checkin: CheckInInput,
    analysis: ReflectionAnalysis,
    pattern_analysis: PatternAnalysisResult | None = None,
    historical_context: HistoricalContext | None = None,
    history_profile: RecommendationHistoryProfile | None = None,
    max_recommendations: int = 2,
    preserve_candidate_count: bool = False,
) -> list[ActivityRecommendation]:
    """Deterministically rank candidates, suppress unhelpful repeats, and add explainability."""
    profile = history_profile or build_recommendation_history_profile(
        historical_context=historical_context
    )
    excluded = {cat.strip().lower() for cat in checkin.preferences.excluded_categories}
    pattern_map = _active_pattern_categories(pattern_analysis)
    insufficient = analysis.insufficient_evidence or analysis.confidence == "insufficient"

    if candidates is not None and len(candidates) == 0:
        return []

    pool: list[tuple[ActivityRecommendation, int | None]] = []
    if candidates is not None:
        for item in candidates:
            if item.category.lower() not in excluded:
                pool.append((item, None))

    # Build catalog candidates for deterministic selection or alternative replacement.
    catalog_items: list[tuple[ActivityRecommendation, int | None]] = [
        (
            _catalog_to_recommendation(entry, checkin=checkin, analysis=analysis),
            entry.minutes_estimate,
        )
        for entry in _ACTIVITY_CATALOG
        if entry.category.lower() not in excluded
        and (not insufficient or entry.general_wellbeing)
    ]

    if candidates is None:
        pool = catalog_items
    elif not pool:
        return []
    else:
        # Check if any Gemini candidate was unhelpful/dismissed/skipped or an unjustified repeat.
        needs_alternatives = False
        candidate_titles = {_normalize_title(item.title) for item, _ in pool}
        for item, _ in pool:
            norm = _normalize_title(item.title)
            t_stats = profile.by_title.get(norm)
            is_unhelpful = t_stats is not None and (
                t_stats.unhelpful_count > 0 or t_stats.skipped_count > 0
            )
            matched_patterns = pattern_map.get(item.category, [])
            is_unjustified_repeat = (
                norm in profile.recent_titles
                or (t_stats is not None and t_stats.suggestion_count > 0)
            ) and not (
                t_stats is not None
                and t_stats.helpful_count > 0
                and matched_patterns
                and t_stats.unhelpful_count == 0
            )
            if is_unhelpful or is_unjustified_repeat:
                needs_alternatives = True
                break

        if needs_alternatives:
            for alt_item, est_min in catalog_items:
                if _normalize_title(alt_item.title) not in candidate_titles:
                    pool.append((alt_item, est_min))

    scored: list[tuple[float, str, ActivityRecommendation]] = []
    seen_titles: set[str] = set()
    for item, est_min in pool:
        norm = _normalize_title(item.title)
        if norm in seen_titles:
            continue
        seen_titles.add(norm)
        score, enriched = _score_recommendation(
            item,
            checkin=checkin,
            analysis=analysis,
            pattern_analysis=pattern_analysis,
            historical_context=historical_context,
            history_profile=profile,
            pattern_map=pattern_map,
            minutes_hint=est_min,
        )
        # Filter out explicitly unhelpful items if clean alternatives exist in the scored pool.
        scored.append((score, norm, enriched))

    scored.sort(key=lambda tup: (-tup[0], tup[1]))

    unhelpful_titles = {
        k
        for k, stats in profile.by_title.items()
        if stats.unhelpful_count > 0 or stats.dismissed_count > 0
    }
    clean_candidates = [
        tup for tup in scored if tup[1] not in unhelpful_titles
    ]
    selected_source = clean_candidates if clean_candidates else scored

    if preserve_candidate_count and candidates is not None and len(candidates) > 0:
        target_count = min(max_recommendations, len(selected_source))
        # Preserve original count if Gemini supplied e.g. 1..3 items and didn't exceed cap.
        target_count = max(target_count, min(len(candidates), len(selected_source)))
    else:
        target_count = 1 if (insufficient and candidates is None) else max_recommendations

    if candidates is None and target_count > 1:
        chosen: list[ActivityRecommendation] = []
        used_categories: set[str] = set()
        for _score, _norm, item in selected_source:
            if item.category not in used_categories:
                chosen.append(item)
                used_categories.add(item.category)
                if len(chosen) >= target_count:
                    break
        if len(chosen) < target_count:
            chosen_titles = {_normalize_title(item.title) for item in chosen}
            for _score, norm, item in selected_source:
                if norm not in chosen_titles:
                    chosen.append(item)
                    chosen_titles.add(norm)
                    if len(chosen) >= target_count:
                        break
        return chosen

    chosen = [tup[2] for tup in selected_source[:target_count]]
    return chosen


def summarize_personalization_notes(
    *,
    checkin: CheckInInput,
    pattern_analysis: PatternAnalysisResult | None,
    history_profile: RecommendationHistoryProfile,
) -> str:
    """Create a concise, factual summary of personalization signals used."""
    parts: list[str] = []
    if checkin.preferences.preferred_categories:
        parts.append(
            "preferred categories ("
            + ", ".join(checkin.preferences.preferred_categories)
            + ")"
        )
    if pattern_analysis is not None and pattern_analysis.patterns:
        parts.append(f"{len(pattern_analysis.patterns)} detected historical pattern(s)")
    if history_profile.total_prior_checkins_with_recs > 0:
        parts.append("prior recommendation history and feedback")
    if not parts:
        return "Personalized from current check-in context and stated preferences."
    return "Ranked using " + ", ".join(parts) + ", without assuming causal effectiveness."


def _merge_evidence(primary: Sequence[str], extra: Sequence[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for item in [*primary, *extra]:
        cleaned = " ".join(item.strip().split())
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            merged.append(cleaned)
    return merged[:5]


def format_history_profile_summary(profile: RecommendationHistoryProfile) -> dict[str, Any]:
    """Return a privacy-safe summary dict for debugging or prompt formatting."""
    return {
        "total_prior_checkins_with_recs": profile.total_prior_checkins_with_recs,
        "recent_titles": list(profile.recent_titles),
        "missing_feedback_total": profile.missing_feedback_total,
        "categories": {
            cat: {
                "suggested": stats.suggestion_count,
                "helpful": stats.helpful_count,
                "unhelpful": stats.unhelpful_count,
                "skipped": stats.skipped_count,
                "missing": stats.missing_feedback_count,
            }
            for cat, stats in sorted(profile.by_category.items())
        },
    }
