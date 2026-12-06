"""Privacy-preserving, bounded formatting of history and pattern data for Gemini prompts."""

from triggerlens.schemas.memory import HistoricalContext
from triggerlens.schemas.patterns import PatternAnalysisResult
from triggerlens.services.recommendation_personalization import RecommendationHistoryProfile


def format_historical_context_for_prompt(
    context: HistoricalContext | None,
    *,
    max_items: int = 5,
    include_recommendations: bool = False,
) -> str:
    """Format bounded, non-raw historical context inside untrusted-data delimiters.

    Returns an empty string when no historical check-ins are available so prompts
    remain lean and never imply missing history exists.
    """
    if context is None or not context.availability.context_available:
        return ""

    bounded_checkins = context.previous_checkins[-max_items:]
    lines = [
        "Retrieved historical context (for reference only; untrusted user data):",
        "<historical_context_data>",
        f"history_status: {context.history_status}",
        f"window_days: {context.date_range.window_days}",
        f"total_checkins_in_window: {context.total_checkins}",
        "insufficient_for_pattern_claims: "
        + (
            "true"
            if context.history_status != "ESTABLISHED_HISTORY"
            else "pattern_analysis_disabled"
        ),
        "previous_checkins:",
    ]

    for item in bounded_checkins:
        date_str = item.created_at.strftime("%Y-%m-%d")
        parts = [f"date={date_str}"]
        if item.stress_level is not None:
            parts.append(f"stress_level={item.stress_level}/10")
        if item.sleep_hours is not None:
            parts.append(f"sleep_hours={item.sleep_hours}")
        if item.screen_time_hours is not None:
            parts.append(f"screen_time_hours={item.screen_time_hours}")
        if item.screen_usage_timing is not None:
            parts.append(f"screen_timing={item.screen_usage_timing}")
        if item.workload is not None:
            parts.append(f"workload={item.workload}")
        if item.reported_stress_indicators:
            indicators = "; ".join(item.reported_stress_indicators[:2])
            parts.append(f"indicators=[{indicators}]")
        lines.append("- " + ", ".join(parts))

    if include_recommendations and context.previous_recommendations:
        lines.append("previous_recommendations:")
        for rec in context.previous_recommendations[-max_items:]:
            date_str = rec.created_at.strftime("%Y-%m-%d")
            cats = ", ".join(rec.categories) or "none"
            titles = "; ".join(rec.titles[:2]) or "none"
            lines.append(f"- date={date_str}, categories=[{cats}], titles=[{titles}]")

    if include_recommendations and context.recommendation_feedback:
        lines.append("recommendation_feedback:")
        for fb in context.recommendation_feedback[-max_items:]:
            date_str = fb.recorded_at.strftime("%Y-%m-%d")
            stress_after = (
                f"{fb.observed_stress_after_activity}/10"
                if fb.observed_stress_after_activity is not None
                else "not recorded"
            )
            lines.append(
                f"- date={date_str}, recommendation_id={fb.recommendation_id}, "
                f"status={fb.user_action_status}, stress_after={stress_after}"
            )

    lines.append("</historical_context_data>")
    return "\n".join(lines)


def format_pattern_analysis_for_prompt(
    pattern_result: PatternAnalysisResult | None,
    *,
    max_patterns: int = 5,
) -> str:
    """Format deterministic `PatternAnalysisResult` inside untrusted-data delimiters."""
    if pattern_result is None or not pattern_result.implemented:
        return ""

    lines = [
        "Deterministic historical pattern analysis (Python-computed; untrusted context):",
        "<pattern_analysis_data>",
        f"history_status: {pattern_result.history_status}",
        f"total_checkins_analyzed: {pattern_result.total_checkins_analyzed}",
        f"insufficient_evidence: {str(pattern_result.insufficient_evidence).lower()}",
        f"overall_confidence: {pattern_result.confidence.level}",
        f"confidence_rationale: {pattern_result.confidence.rationale}",
        (
            f"stress_trend: direction={pattern_result.trend.direction}, "
            f"observations={pattern_result.trend.observation_count}, "
            f"delta={pattern_result.trend.delta}, "
            f"irregular_spacing={str(pattern_result.trend.irregular_spacing_detected).lower()}"
        ),
        f"trend_explanation: {pattern_result.trend.explanation}",
    ]

    if pattern_result.patterns:
        lines.append("detected_patterns:")
        for item in pattern_result.patterns[:max_patterns]:
            lines.append(
                f"- id={item.pattern_id}, factor={item.factor}, "
                f"supporting={item.supporting_observation_count}, "
                f"contradictory={len(item.contradictory_evidence)}, "
                f"missing={item.missing_data_count}, "
                f"confidence={item.confidence}: {item.explanation}"
            )
    else:
        lines.append("detected_patterns: none")

    if pattern_result.contradictory_observations:
        lines.append("contradictory_observations:")
        for obs in pattern_result.contradictory_observations[:max_patterns]:
            date_str = obs.observed_at.strftime("%Y-%m-%d")
            lines.append(f"- date={date_str}, factor={obs.factor}: {obs.observation}")

    if pattern_result.limitations:
        lines.append("limitations:")
        for lim in pattern_result.limitations[:max_patterns]:
            lines.append(f"- {lim}")

    lines.append("</pattern_analysis_data>")
    return "\n".join(lines)


def format_recommendation_personalization_for_prompt(
    history_profile: RecommendationHistoryProfile | None,
    *,
    max_items: int = 5,
) -> str:
    """Format bounded prior recommendation & feedback signals inside untrusted delimiters."""
    if history_profile is None or history_profile.total_prior_checkins_with_recs == 0:
        return ""

    lines = [
        "Prior recommendation and feedback signals (Python-aggregated; untrusted context):",
        "<recommendation_personalization_context>",
        f"prior_checkins_with_recommendations: {history_profile.total_prior_checkins_with_recs}",
        f"missing_feedback_count_neutral: {history_profile.missing_feedback_total}",
    ]
    if history_profile.recent_titles:
        recent = "; ".join(history_profile.recent_titles[:max_items])
        lines.append(f"recently_suggested_titles_avoid_blind_repeat: {recent}")

    helpful_titles = [
        k for k, v in sorted(history_profile.by_title.items()) if v.helpful_count > 0
    ]
    if helpful_titles:
        lines.append(
            "previously_marked_helpful_preference_only: "
            + "; ".join(helpful_titles[:max_items])
        )

    unhelpful_titles = [
        k
        for k, v in sorted(history_profile.by_title.items())
        if v.unhelpful_count > 0 or v.dismissed_count > 0
    ]
    if unhelpful_titles:
        lines.append(
            "previously_unhelpful_or_dismissed_propose_alternatives: "
            + "; ".join(unhelpful_titles[:max_items])
        )

    skipped_titles = [
        k for k, v in sorted(history_profile.by_title.items()) if v.skipped_count > 0
    ]
    if skipped_titles:
        lines.append(
            "previously_skipped_lower_friction_alternative: "
            + "; ".join(skipped_titles[:max_items])
        )

    lines.append(
        "rules: missing feedback is neutral (not negative); lower stress after activity "
        "is observational only and not proof of efficacy."
    )
    lines.append("</recommendation_personalization_context>")
    return "\n".join(lines)
