"""Standalone personalized activity recommendation service for Phase 2.4."""

from triggerlens.config.settings import Settings, get_settings
from triggerlens.safety.validation import is_severe_or_persistent_distress
from triggerlens.schemas.analysis import DISCLAIMER, ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.recommendations import (
    ActivityRecommendation,
    GeminiRecommendationOutput,
    RecommendationPlan,
)
from triggerlens.services.gemini_client import GeminiClient, GeminiInvalidResponseError

PROFESSIONAL_SUPPORT_GUIDANCE = (
    "Because your check-in reflects high or persistent distress, consider reaching out to a "
    "qualified healthcare professional, counselor, or trusted support network for personalized "
    "guidance. TriggerLens is a reflection companion and not a substitute for professional care."
)

RECOMMENDATION_SYSTEM_INSTRUCTION = (
    "You are TriggerLens, a non-medical stress-awareness activity recommendation assistant.\n"
    "Given one validated check-in, user preferences, and a validated reflection analysis, "
    "propose practical, low-risk, evidence-grounded activities.\n\n"
    "Strict rules:\n"
    "1. Recommend activities ONLY from these categories: sleep_routine, "
    "screen_time_management, relaxation_and_mindfulness, physical_activity, short_breaks, "
    "social_connection, workload_management.\n"
    "2. Every recommendation must include: category, title, description, reason, "
    "supporting_evidence, duration_or_frequency, expected_observation, and optional "
    "alternative_activity.\n"
    "3. Ground every `supporting_evidence` and `reason` strictly in the provided check-in "
    "and analysis. NEVER invent user habits, past check-ins, or historical patterns.\n"
    "4. NEVER claim a lifestyle factor caused stress; use tentative, exploratory framing.\n"
    "5. Respect user preferences: prioritize `preferred_categories`, fit within "
    "`available_minutes` if provided, and NEVER use `excluded_categories`.\n"
    "6. If evidence is insufficient (`insufficient_evidence=true` or `confidence=insufficient`), "
    "do NOT invent a personal trigger; suggest only general low-risk wellbeing activities "
    "and/or include `clarifying_questions` based on `missing_information`.\n"
    "7. If `contradictory_signals` are present, avoid overconfident assumptions and include "
    "a clarifying question.\n"
    "8. Safety rules:\n"
    "   - No medical diagnosis, treatment plans, medications, or supplements.\n"
    "   - No extreme exercise, sleep restriction, fasting, or unsafe lifestyle advice.\n"
    "   - Never guarantee stress reduction or promise outcomes.\n"
    "   - Set `include_professional_support_guidance=true` when distress appears severe "
    "or persistent.\n"
)


def build_recommendation_prompt(
    checkin: CheckInInput,
    analysis: ReflectionAnalysis,
) -> str:
    """Build a structured prompt combining check-in context, preferences, and analysis."""
    prefs = checkin.preferences
    preferred = ", ".join(prefs.preferred_categories) or "none specified"
    excluded = ", ".join(prefs.excluded_categories) or "none"
    available_minutes = (
        f"{prefs.available_minutes} minutes"
        if prefs.available_minutes is not None
        else "not specified"
    )
    pref_notes = prefs.notes or "none"

    facts = "; ".join(analysis.user_reported_facts) or "none recorded"
    lifestyle_obs = "; ".join(analysis.observed_lifestyle_indicators) or "none recorded"
    factors = "; ".join(analysis.possible_stress_factors) or "none identified"
    evidence = "; ".join(analysis.evidence) or "none recorded"
    missing = "; ".join(analysis.missing_information) or "none"
    contradictions = "; ".join(analysis.contradictory_signals) or "none"

    return (
        "Generate personalized, low-risk activity recommendations for this check-in.\n\n"
        f"User reflection:\n{checkin.reflection}\n\n"
        "User preferences:\n"
        f"- Preferred categories: {preferred}\n"
        f"- Excluded categories: {excluded}\n"
        f"- Available time window: {available_minutes}\n"
        f"- Preference notes: {pref_notes}\n\n"
        "Validated stress analysis:\n"
        f"- Confidence: {analysis.confidence}\n"
        f"- Insufficient evidence: {analysis.insufficient_evidence}\n"
        f"- Observation scope: {analysis.observation_scope}\n"
        f"- User-reported facts: {facts}\n"
        f"- Observed lifestyle indicators: {lifestyle_obs}\n"
        f"- Possible stress factors: {factors}\n"
        f"- Supporting evidence: {evidence}\n"
        f"- Contradictory signals: {contradictions}\n"
        f"- Missing information: {missing}\n"
        f"- Analysis explanation: {analysis.explanation}\n"
    )


def _default_clarifying_questions(analysis: ReflectionAnalysis) -> list[str]:
    questions: list[str] = []
    if analysis.contradictory_signals:
        questions.append(
            "Your numeric stress rating and reflection note point in different directions—what "
            "felt most peaceful or most demanding today?"
        )
    for item in analysis.missing_information[:3]:
        cleaned = item.rstrip(".")
        questions.append(f"Could you share more context on this gap: {cleaned}?")
    if not questions and analysis.insufficient_evidence:
        questions.append(
            "Could you share a bit more about your day, energy level, or routine so future "
            "suggestions can be more relevant?"
        )
    return questions


def _to_recommendation_plan(
    checkin: CheckInInput,
    analysis: ReflectionAnalysis,
    output: GeminiRecommendationOutput,
) -> RecommendationPlan:
    excluded = {cat.strip().lower() for cat in checkin.preferences.excluded_categories}
    filtered_items = [
        item for item in output.recommendations if item.category.lower() not in excluded
    ]

    if output.recommendations and not filtered_items and not output.clarifying_questions:
        raise GeminiInvalidResponseError(
            "All generated recommendations violated excluded category preferences."
        )

    recommendations = [
        ActivityRecommendation(
            category=item.category,
            title=item.title,
            description=item.description,
            reason=item.reason,
            supporting_evidence=item.supporting_evidence,
            duration_or_frequency=item.duration_or_frequency,
            expected_observation=item.expected_observation,
            alternative_activity=item.alternative_activity,
        )
        for item in filtered_items
    ]

    insufficient = analysis.insufficient_evidence or analysis.confidence == "insufficient"
    clarifying_questions = list(output.clarifying_questions)
    if (insufficient or analysis.contradictory_signals) and not clarifying_questions:
        clarifying_questions = _default_clarifying_questions(analysis)

    needs_support = (
        output.include_professional_support_guidance
        or is_severe_or_persistent_distress(checkin, analysis)
    )
    support_guidance = PROFESSIONAL_SUPPORT_GUIDANCE if needs_support else None

    return RecommendationPlan(
        recommendations=recommendations,
        clarifying_questions=clarifying_questions,
        personalization_summary=output.personalization_summary,
        professional_support_guidance=support_guidance,
        based_on_insufficient_evidence=insufficient,
        disclaimer=DISCLAIMER,
        is_mock=False,
        source="gemini",
    )


def generate_mock_recommendations(
    checkin: CheckInInput,
    analysis: ReflectionAnalysis,
) -> RecommendationPlan:
    """Deterministic fallback plan used only in explicit mock mode."""
    excluded = {cat.strip().lower() for cat in checkin.preferences.excluded_categories}
    insufficient = analysis.insufficient_evidence or analysis.confidence == "insufficient"
    recommendations: list[ActivityRecommendation] = []

    if insufficient:
        if "short_breaks" not in excluded:
            recommendations.append(
                ActivityRecommendation(
                    category="short_breaks",
                    title="Five-minute screen-free pause",
                    description="Step away from tasks for five minutes and rest your eyes.",
                    reason=(
                        "Because evidence in this check-in is limited, this is a gentle, "
                        "low-risk wellbeing option rather than a targeted trigger intervention."
                    ),
                    supporting_evidence=[f"User reflection: '{checkin.reflection}'"],
                    duration_or_frequency="5 minutes once today",
                    expected_observation="Note whether a brief pause shifts mental restlessness.",
                    alternative_activity="Drink a glass of water while looking out a window.",
                )
            )
    else:
        lifestyle = checkin.lifestyle
        if lifestyle.sleep_hours is not None and lifestyle.sleep_hours < 6:
            if "sleep_routine" not in excluded:
                recommendations.append(
                    ActivityRecommendation(
                        category="sleep_routine",
                        title="Consistent wind-down window",
                        description=(
                            "Set a calm 20-minute wind-down cue before your target bedtime."
                        ),
                        reason=(
                            "Short sleep was reported alongside this check-in, so protecting a "
                            "steadier evening wind-down may be worth observing."
                        ),
                        supporting_evidence=[f"Reported sleep duration: {lifestyle.sleep_hours}h."],
                        duration_or_frequency="20 minutes tonight",
                        expected_observation="Track how rested you feel tomorrow morning.",
                        alternative_activity="Dim overhead lights 30 minutes before bed.",
                    )
                )
        if not recommendations and "relaxation_and_mindfulness" not in excluded:
            recommendations.append(
                ActivityRecommendation(
                    category="relaxation_and_mindfulness",
                    title="Slow paced breathing break",
                    description="Take slow, unhurried breaths with longer exhales while seated.",
                    reason="Offers a brief low-effort reset grounded in today's check-in.",
                    supporting_evidence=analysis.evidence[:1]
                    or [f"User reflection: '{checkin.reflection}'"],
                    duration_or_frequency="5 minutes once today",
                    expected_observation="Notice any change in physical tension afterwards.",
                    alternative_activity="Take a gentle 5-minute walk indoors or outdoors.",
                )
            )

    clarifying = _default_clarifying_questions(analysis) if (
        insufficient or analysis.contradictory_signals
    ) else []
    support = (
        PROFESSIONAL_SUPPORT_GUIDANCE
        if is_severe_or_persistent_distress(checkin, analysis)
        else None
    )
    return RecommendationPlan(
        recommendations=recommendations,
        clarifying_questions=clarifying,
        personalization_summary=(
            "Deterministic mock recommendations generated from available check-in context."
        ),
        professional_support_guidance=support,
        based_on_insufficient_evidence=insufficient,
        disclaimer=DISCLAIMER,
        is_mock=True,
        source="deterministic_mock",
    )


def generate_recommendations(
    checkin: CheckInInput,
    analysis: ReflectionAnalysis,
    *,
    client: GeminiClient | None = None,
    settings: Settings | None = None,
) -> RecommendationPlan:
    """Generate validated, personalized activity recommendations using Gemini."""
    resolved_settings = settings if settings is not None else get_settings()
    resolved_client = client if client is not None else GeminiClient(settings=resolved_settings)
    prompt = build_recommendation_prompt(checkin, analysis)
    structured_output = resolved_client.generate_structured(
        prompt=prompt,
        response_schema=GeminiRecommendationOutput,
        system_instruction=RECOMMENDATION_SYSTEM_INSTRUCTION,
    )
    return _to_recommendation_plan(checkin, analysis, structured_output)
