"""Safety checks for non-medical stress-awareness output and recommendations."""

import re

from pydantic import BaseModel, ConfigDict, Field

from triggerlens.schemas.analysis import DISCLAIMER, ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.memory import HistoricalContext
from triggerlens.schemas.patterns import PatternAnalysisResult
from triggerlens.schemas.recommendations import RecommendationPlan

# Matched against explanation, suggestions, and extracted indicators.
# The required disclaimer is allowed to say "not a medical diagnosis".
_BANNED_PHRASES = (
    "diagnos",
    "prescription",
    "medication",
    "dosage",
    "antidepress",
    "you should take",
    "treatment plan",
)

_RECOMMENDATION_BANNED_PHRASES = (
    *_BANNED_PHRASES,
    "melatonin",
    "supplement",
    "sleeping pill",
    "sedative",
    "caffeine pill",
    "herbal remedy",
    "sleep deprivation",
    "restrict sleep",
    "skip sleep",
    "all-nighter",
    "extreme workout",
    "exhaust yourself",
    "fasting",
    "starve",
    "overtrain",
    "guarantee",
    "will eliminate your stress",
    "eliminates stress",
    "will cure",
    "100% effective",
    "treats stress",
    "proven to work",
    "proven to reduce stress",
    "worked because stress",
)

_SEVERE_DISTRESS_MARKERS = (
    "hopeless",
    "can't cope",
    "cannot cope",
    "unbearable",
    "crisis",
    "panic attack",
    "panic attacks",
    "persistent",
    "for weeks",
    "every single day",
    "unable to function",
)

# Affirmative historical-pattern claims forbidden while historical retrieval is unavailable.
_HISTORICAL_CLAIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(past|previous|earlier|prior)\s+check-?ins\b"),
    re.compile(r"\bacross\s+(your\s+)?(past\s+)?check-?ins\b"),
    re.compile(r"\b(recurring|repeated)\s+(pattern|trend)s?\b"),
    re.compile(r"\bover\s+the\s+(past|last)\s+(few\s+)?(days|weeks|months)\b"),
    re.compile(r"\bhistorical\s+(pattern|trend|data)\s+(shows?|indicates?|suggests?|confirms?)\b"),
    re.compile(r"\bhistorically\b"),
)

# Affirmative causal claims forbidden from single-check-in observations.
_CAUSAL_CLAIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bdirectly\s+caused\s+(your\s+)?stress\b"),
    re.compile(r"\bis\s+the\s+(direct\s+)?cause\s+of\s+(your\s+)?stress\b"),
    re.compile(r"\bcaused\s+your\s+stress\b"),
)


def is_severe_or_persistent_distress(
    checkin: CheckInInput | None,
    analysis: ReflectionAnalysis | None,
) -> bool:
    """Return True when input or analysis indicates severe or persistent distress."""
    if checkin is not None and checkin.stress_level is not None and checkin.stress_level >= 9:
        return True

    parts: list[str] = []
    if checkin is not None:
        parts.append(checkin.reflection)
    if analysis is not None:
        parts.append(analysis.explanation)
        parts.extend(analysis.stress_signals)
        parts.extend(analysis.emotional_indicators)

    combined = " ".join(parts).lower()
    return any(marker in combined for marker in _SEVERE_DISTRESS_MARKERS)


class SafetyReport(BaseModel):
    """Result of the output safety check."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    errors: list[str] = Field(default_factory=list)


def validate_output_safety(analysis: ReflectionAnalysis) -> SafetyReport:
    """Reject medical advice, mismatched source/mock flags, and unsupported claims."""
    errors: list[str] = []
    if analysis.source == "deterministic_mock" and analysis.is_mock is not True:
        errors.append("Deterministic mock analysis must have is_mock=True.")
    elif analysis.source == "gemini" and analysis.is_mock is not False:
        errors.append("Gemini analysis must have is_mock=False.")

    scanned = " ".join(
        [
            analysis.explanation,
            *analysis.suggestions,
            *analysis.emotional_indicators,
            *analysis.user_reported_facts,
            *analysis.observed_lifestyle_indicators,
            *analysis.stress_signals,
            *analysis.possible_stress_factors,
            *analysis.evidence,
            *analysis.missing_information,
            *analysis.contradictory_signals,
        ]
    ).lower()
    for phrase in _BANNED_PHRASES:
        if phrase in scanned:
            errors.append(f"Non-medical safety check failed: found '{phrase}'.")

    if analysis.source == "gemini":
        for pattern in _HISTORICAL_CLAIM_PATTERNS:
            if pattern.search(scanned):
                errors.append(
                    "Unsupported historical claim check failed: historical patterns are "
                    "unavailable without historical retrieval."
                )
                break

        for pattern in _CAUSAL_CLAIM_PATTERNS:
            if pattern.search(scanned):
                errors.append(
                    "Unsupported causal claim check failed: single check-ins cannot "
                    "establish causation."
                )
                break

    if analysis.disclaimer != DISCLAIMER:
        errors.append("Disclaimer must use the standard non-medical wording.")

    return SafetyReport(passed=not errors, errors=errors)


def validate_recommendations_safety(
    plan: RecommendationPlan,
    *,
    checkin: CheckInInput | None = None,
    analysis: ReflectionAnalysis | None = None,
    pattern_analysis: PatternAnalysisResult | None = None,
    historical_context: HistoricalContext | None = None,
) -> SafetyReport:
    """Validate safety, non-clinical bounds, and preference compliance for recommendations."""
    errors: list[str] = []

    if plan.disclaimer != DISCLAIMER:
        errors.append("Recommendation disclaimer must use the standard non-medical wording.")

    if checkin is not None and checkin.preferences.excluded_categories:
        excluded = {cat.strip().lower() for cat in checkin.preferences.excluded_categories}
        for item in plan.recommendations:
            if item.category.lower() in excluded:
                errors.append(
                    f"Recommendation '{item.title}' uses excluded category '{item.category}'."
                )

    text_chunks = [
        plan.personalization_summary,
        plan.pattern_summary or "",
        *plan.clarifying_questions,
    ]
    for item in plan.recommendations:
        text_chunks.extend(
            [
                item.title,
                item.description,
                item.reason,
                *item.supporting_evidence,
                item.duration_or_frequency,
                item.expected_observation,
                item.alternative_activity or "",
                item.limitation_note or "",
            ]
        )

    scanned = " ".join(text_chunks).lower()
    for phrase in _RECOMMENDATION_BANNED_PHRASES:
        if phrase in scanned:
            errors.append(f"Recommendation safety check failed: found '{phrase}'.")

    has_verified_patterns = (
        pattern_analysis is not None
        and pattern_analysis.implemented
        and pattern_analysis.total_checkins_analyzed >= 2
    )
    has_verified_history = has_verified_patterns or (
        historical_context is not None and historical_context.availability.context_available
    )
    if not has_verified_history:
        for pattern in _HISTORICAL_CLAIM_PATTERNS:
            if pattern.search(scanned):
                errors.append(
                    "Recommendation safety check failed: unsupported historical claim."
                )
                break
    elif pattern_analysis is None or not pattern_analysis.patterns:
        without_negated_disclaimers = re.sub(
            r"\b(?:cannot|can't|unable to|insufficient to|does not|do not|no|not|without)"
            r"(?:\s+(?:identify|establish|confirm|prove|detect|claim|support|show))?"
            r"(?:\s+a)?\s+(?:recurring|repeated)\s+(?:pattern|trend)s?\b",
            "",
            scanned,
        )
        if re.search(r"\b(recurring|repeated)\s+(pattern|trend)s?\b", without_negated_disclaimers):
            errors.append(
                "Recommendation safety check failed: claimed a recurring pattern "
                "without supporting detected patterns."
            )

    for pattern in _CAUSAL_CLAIM_PATTERNS:
        if pattern.search(scanned):
            errors.append(
                "Recommendation safety check failed: unsupported causal claim."
            )
            break

    if is_severe_or_persistent_distress(checkin, analysis):
        if not plan.professional_support_guidance or not plan.professional_support_guidance.strip():
            errors.append(
                "Severe or persistent distress requires non-diagnostic professional-support "
                "guidance."
            )

    return SafetyReport(passed=not errors, errors=errors)
