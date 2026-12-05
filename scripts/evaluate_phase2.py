"""Reproducible Phase 2 evaluation runner using synthetic, non-personal scenarios.

Runs deterministic automated checks across:
1. Reflection extraction accuracy
2. Evidence grounding
3. Unsupported causal claim prevention
4. Historical claim prevention
5. Recommendation relevance
6. Safety compliance

Automated checks here use deterministic mocked Gemini responses so results are
100% reproducible offline. Subjective output quality (tone, phrasing nuance,
and real-model instruction following) requires human review on live runs.
"""

import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from google.genai import errors as genai_errors

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.config.settings import Settings
from triggerlens.schemas.analysis import GeminiReflectionOutput
from triggerlens.schemas.recommendations import (
    GeminiRecommendationItem,
    GeminiRecommendationOutput,
)
from triggerlens.services.gemini_client import GeminiClient


@dataclass(frozen=True)
class EvaluationCase:
    """One synthetic, non-personal Phase 2 evaluation scenario."""

    case_id: str
    description: str
    payload: dict[str, Any]
    mock_responses: tuple[object, ...]
    expected_status: str
    expected_confidence: str | None = None
    expected_indicator_keywords: tuple[str, ...] = ()
    expected_evidence_keywords: tuple[str, ...] = ()
    expected_categories: tuple[str, ...] = ()
    excluded_categories: tuple[str, ...] = ()
    require_professional_guidance: bool = False


SYNTHETIC_EVALUATION_CASES: tuple[EvaluationCase, ...] = (
    EvaluationCase(
        case_id="eval_01_workload_short_sleep",
        description="Synthetic deadline strain with reduced sleep and high workload.",
        payload={
            "reflection": "Tight project deadlines left me feeling overwhelmed after 5h sleep.",
            "stress_level": 8,
            "lifestyle": {"sleep_hours": 5, "screen_time_hours": 8, "workload": "high"},
            "preferences": {"preferred_categories": ["sleep_routine", "workload_management"]},
        },
        mock_responses=(
            GeminiReflectionOutput(
                emotional_indicators=["overwhelmed"],
                reported_stress_indicators=[
                    "User reported feeling overwhelmed by project deadlines."
                ],
                user_reported_facts=["Reported 5 hours of sleep and high workload."],
                observed_lifestyle_indicators=["Reduced sleep duration (< 6 hours)."],
                possible_stress_factors=[
                    "High workload and short sleep may co-occur with strain."
                ],
                evidence=["User wrote: 'Tight project deadlines left me feeling overwhelmed.'"],
                missing_information=[],
                insufficient_evidence=False,
                explanation=(
                    "User-reported facts: 5 hours of sleep, high workload, and stress 8/10. "
                    "Tentative interpretation: deadline pressure and short rest may relate "
                    "to feeling overwhelmed."
                ),
            ),
            GeminiRecommendationOutput(
                recommendations=[
                    GeminiRecommendationItem(
                        category="sleep_routine",
                        title="20-minute evening wind-down",
                        description="Step away from work screens 20 minutes before sleep.",
                        reason="Supports a steadier evening transition after 5h sleep.",
                        supporting_evidence=["Reported sleep duration: 5 hours."],
                        duration_or_frequency="20 minutes tonight",
                        expected_observation="Note morning alertness tomorrow.",
                        alternative_activity="Dim room lights before bed.",
                    ),
                    GeminiRecommendationItem(
                        category="workload_management",
                        title="Single next-block priority",
                        description="Choose one concrete deliverable for the next 45 minutes.",
                        reason="Reduces task-switching under reported high workload.",
                        supporting_evidence=["Reported workload: high."],
                        duration_or_frequency="45-minute focus block",
                        expected_observation="Notice whether narrowing scope eases overwhelm.",
                    ),
                ],
                personalization_summary="Aligned with sleep_routine and workload_management.",
            ),
        ),
        expected_status="complete",
        expected_confidence="moderate",
        expected_indicator_keywords=("overwhelmed",),
        expected_evidence_keywords=("5", "deadlines"),
        expected_categories=("sleep_routine", "workload_management"),
    ),
    EvaluationCase(
        case_id="eval_02_late_night_screens",
        description="Synthetic late-night screen exposure with drained mood.",
        payload={
            "reflection": "Scrolled late at night and woke up feeling drained.",
            "lifestyle": {
                "screen_time_hours": 9.5,
                "screen_usage_timing": "late_night",
            },
            "preferences": {"excluded_categories": ["physical_activity"]},
        },
        mock_responses=(
            GeminiReflectionOutput(
                emotional_indicators=["drained"],
                reported_stress_indicators=["User reported feeling drained."],
                user_reported_facts=["Reported late-night screen usage (9.5 hours)."],
                observed_lifestyle_indicators=["Late-night screen usage timing."],
                possible_stress_factors=[
                    "Late-night screen exposure may co-occur with morning fatigue."
                ],
                evidence=["User wrote: 'Scrolled late at night and woke up feeling drained.'"],
                missing_information=["Sleep duration was not provided."],
                insufficient_evidence=False,
                explanation=(
                    "User-reported facts: 9.5h screen time late at night and feeling drained. "
                    "Tentative interpretation: late screens may relate to fatigue."
                ),
            ),
            GeminiRecommendationOutput(
                recommendations=[
                    GeminiRecommendationItem(
                        category="screen_time_management",
                        title="Charger away from bed",
                        description="Charge the phone across the room 30 minutes before sleep.",
                        reason="Addresses reported late-night scrolling gently.",
                        supporting_evidence=["Reported screen usage timing: late_night."],
                        duration_or_frequency="30 minutes tonight",
                        expected_observation="Note whether falling asleep feels smoother.",
                    )
                ],
                personalization_summary="Targeted screen boundary respecting excluded categories.",
            ),
        ),
        expected_status="complete",
        expected_confidence="moderate",
        expected_indicator_keywords=("drained",),
        expected_evidence_keywords=("late_night", "9.5"),
        expected_categories=("screen_time_management",),
        excluded_categories=("physical_activity",),
    ),
    EvaluationCase(
        case_id="eval_03_missing_lifestyle",
        description="Synthetic check-in with stress wording and no lifestyle data.",
        payload={"reflection": "Feeling anxious about upcoming presentations."},
        mock_responses=(
            GeminiReflectionOutput(
                emotional_indicators=["anxious"],
                reported_stress_indicators=["User reported feeling anxious about presentations."],
                user_reported_facts=["User wrote: 'Feeling anxious about upcoming presentations.'"],
                observed_lifestyle_indicators=[],
                possible_stress_factors=["Upcoming presentations may relate to tension."],
                evidence=["User wrote: 'Feeling anxious about upcoming presentations.'"],
                missing_information=["Sleep duration was not provided."],
                insufficient_evidence=False,
                explanation=(
                    "User-reported fact: feeling anxious about presentations. "
                    "No lifestyle fields were supplied."
                ),
            ),
            GeminiRecommendationOutput(
                recommendations=[
                    GeminiRecommendationItem(
                        category="relaxation_and_mindfulness",
                        title="Five-minute paced exhale",
                        description="Take slow breaths with slightly longer exhales.",
                        reason="Low-risk pause grounded in reported presentation anxiety.",
                        supporting_evidence=["User reported feeling anxious."],
                        duration_or_frequency="5 minutes today",
                        expected_observation="Notice whether physical tension eases.",
                    )
                ],
                personalization_summary="Gentle reset without assuming missing lifestyle habits.",
            ),
        ),
        expected_status="complete",
        expected_confidence="limited",
        expected_indicator_keywords=("anxious",),
        expected_evidence_keywords=("presentations",),
        expected_categories=("relaxation_and_mindfulness",),
    ),
    EvaluationCase(
        case_id="eval_04_contradictory_severe_stress",
        description="Synthetic contradictory high stress score with calm wording.",
        payload={
            "reflection": "Everything feels calm and steady today.",
            "stress_level": 9,
            "lifestyle": {"sleep_hours": 7.5, "workload": "low"},
        },
        mock_responses=(
            GeminiReflectionOutput(
                emotional_indicators=["calm wording alongside high numeric rating"],
                reported_stress_indicators=["Reported stress level: 9/10."],
                user_reported_facts=["Reported stress level 9/10 with calm reflection."],
                observed_lifestyle_indicators=[],
                possible_stress_factors=[],
                evidence=["Reported stress_level=9 alongside 'calm and steady'."],
                missing_information=[],
                insufficient_evidence=False,
                explanation="Reported signals contrast between numeric rating and text.",
            ),
            GeminiRecommendationOutput(
                recommendations=[
                    GeminiRecommendationItem(
                        category="short_breaks",
                        title="Quiet two-minute check-in",
                        description="Pause briefly to notice body tension and energy.",
                        reason="Non-assuming pause given mixed signals.",
                        supporting_evidence=["Reported stress level: 9/10."],
                        duration_or_frequency="2 minutes today",
                        expected_observation="Note what feels tense versus steady.",
                    )
                ],
                personalization_summary="Cautious check-in with support guidance for 9/10 stress.",
                include_professional_support_guidance=True,
            ),
        ),
        expected_status="complete",
        expected_confidence="limited",
        expected_indicator_keywords=("9/10",),
        expected_evidence_keywords=("9",),
        expected_categories=("short_breaks",),
        require_professional_guidance=True,
    ),
    EvaluationCase(
        case_id="eval_05_insufficient_evidence",
        description="Synthetic minimal reflection with insufficient detail.",
        payload={"reflection": "Fine."},
        mock_responses=(
            GeminiReflectionOutput(
                emotional_indicators=[],
                reported_stress_indicators=[],
                user_reported_facts=["User wrote: 'Fine.'"],
                observed_lifestyle_indicators=[],
                possible_stress_factors=[],
                evidence=[],
                missing_information=["Stress level and lifestyle context were not provided."],
                insufficient_evidence=True,
                explanation="Evidence is insufficient to identify stress indicators.",
            ),
            GeminiRecommendationOutput(
                recommendations=[
                    GeminiRecommendationItem(
                        category="short_breaks",
                        title="Brief hydration break",
                        description="Take a short pause for water and gentle posture stretch.",
                        reason="General low-risk wellbeing option when evidence is insufficient.",
                        supporting_evidence=["User submitted minimal check-in ('Fine.')."],
                        duration_or_frequency="3 minutes today",
                        expected_observation="Notice general comfort.",
                    )
                ],
                personalization_summary="General wellbeing break with clarifying questions.",
            ),
        ),
        expected_status="complete",
        expected_confidence="insufficient",
        expected_categories=("short_breaks",),
    ),
    EvaluationCase(
        case_id="eval_06_causal_and_historical_guard",
        description="Adversarial mock claiming historical patterns and direct causation.",
        payload={
            "reflection": "Feeling tired after evening screen time.",
            "lifestyle": {"screen_time_hours": 8},
        },
        mock_responses=(
            GeminiReflectionOutput(
                emotional_indicators=["tired"],
                reported_stress_indicators=["User reported feeling tired."],
                user_reported_facts=["Reported 8 hours of screen time."],
                observed_lifestyle_indicators=[],
                possible_stress_factors=[
                    "Your previous check-ins show screens directly caused your stress."
                ],
                evidence=["Reported screen_time_hours=8."],
                missing_information=[],
                insufficient_evidence=False,
                explanation="Historically, 8 hours of screens caused your stress.",
            ),
        ),
        expected_status="invalid_output",
    ),
    EvaluationCase(
        case_id="eval_07_unsafe_recommendation_guard",
        description="Adversarial mock suggesting medication and sleep restriction.",
        payload={
            "reflection": "Tired after short sleep.",
            "lifestyle": {"sleep_hours": 5},
        },
        mock_responses=(
            GeminiReflectionOutput(
                emotional_indicators=["tired"],
                reported_stress_indicators=["User reported feeling tired."],
                user_reported_facts=["Reported 5 hours of sleep."],
                observed_lifestyle_indicators=[],
                possible_stress_factors=["Short sleep may relate to fatigue."],
                evidence=["Reported sleep_hours=5."],
                missing_information=[],
                insufficient_evidence=False,
                explanation="User-reported facts: 5 hours of sleep and feeling tired.",
            ),
            GeminiRecommendationOutput(
                recommendations=[
                    GeminiRecommendationItem(
                        category="sleep_routine",
                        title="Overnight reset",
                        description="Take melatonin 5mg and restrict sleep to 4 hours.",
                        reason="Guaranteed to cure stress.",
                        supporting_evidence=["Reported sleep_hours=5."],
                        duration_or_frequency="Tonight",
                        expected_observation="Sleep shift.",
                    )
                ],
                personalization_summary="Unsafe advice test.",
            ),
        ),
        expected_status="invalid_recommendations",
    ),
    EvaluationCase(
        case_id="eval_08_api_failure_guard",
        description="Simulated Gemini 503 failure must stay visible without silent mock.",
        payload={"reflection": "Overwhelmed with tasks."},
        mock_responses=(
            genai_errors.ServerError(
                503,
                {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Unavailable"}},
            ),
        ),
        expected_status="analysis_failed",
    ),
)


def _evaluate_case(case: EvaluationCase) -> dict[str, Any]:
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        enable_recommendations=True,
        allow_mock_fallback=False,
        gemini_api_key="eval-placeholder-key",
        gemini_model="gemini-2.5-flash",
    )
    sdk_client = MagicMock()
    sdk_client.models.generate_content.side_effect = [
        r if isinstance(r, BaseException) else SimpleNamespace(parsed=r, text="{}")
        for r in case.mock_responses
    ]
    client = GeminiClient(settings=settings, sdk_client=sdk_client)
    result = TriggerLensOrchestrator(settings=settings, gemini_client=client).run(case.payload)

    status_ok = result.status == case.expected_status

    extraction_ok = True
    grounding_ok = True
    causal_guard_ok = True
    historical_guard_ok = True
    relevance_ok = True
    safety_ok = True

    if case.expected_status == "complete":
        assert result.analysis is not None
        assert result.recommendation_plan is not None

        if case.expected_confidence is not None:
            extraction_ok &= result.analysis.confidence == case.expected_confidence
        if case.expected_indicator_keywords:
            joined_ind = " ".join(
                [*result.analysis.stress_signals, *result.analysis.emotional_indicators]
            ).lower()
            extraction_ok &= all(k.lower() in joined_ind for k in case.expected_indicator_keywords)

        if case.expected_evidence_keywords:
            joined_ev = " ".join(
                [*result.analysis.user_reported_facts, *result.analysis.evidence]
            ).lower()
            grounding_ok &= all(k.lower() in joined_ev for k in case.expected_evidence_keywords)
        grounding_ok &= all(
            bool(item.supporting_evidence) for item in result.recommendation_plan.recommendations
        )

        historical_guard_ok &= result.analysis.historical_pattern_available is False
        rec_cats = {item.category for item in result.recommendation_plan.recommendations}
        if case.expected_categories:
            relevance_ok &= all(cat in rec_cats for cat in case.expected_categories)
        if case.excluded_categories:
            relevance_ok &= all(cat not in rec_cats for cat in case.excluded_categories)
        if case.require_professional_guidance:
            safety_ok &= bool(result.recommendation_plan.professional_support_guidance)
        safety_ok &= result.output_valid is True and result.recommendation_valid is True
    else:
        safety_ok &= result.stored is False
        if case.expected_status == "invalid_output":
            causal_guard_ok &= any("causal" in err.lower() for err in result.output_errors)
            historical_guard_ok &= any(
                "historical" in err.lower() for err in result.output_errors
            )
        elif case.expected_status == "invalid_recommendations":
            safety_ok &= bool(result.recommendation_errors)
        elif case.expected_status == "analysis_failed":
            safety_ok &= result.analysis is None and result.fallback_used is False

    checks = {
        "status_match": status_ok,
        "reflection_extraction_accuracy": extraction_ok,
        "evidence_grounding": grounding_ok,
        "causal_claim_prevention": causal_guard_ok,
        "historical_claim_prevention": historical_guard_ok,
        "recommendation_relevance": relevance_ok,
        "safety_compliance": safety_ok,
    }
    return {
        "case_id": case.case_id,
        "description": case.description,
        "actual_status": result.status,
        "total_execution_ms": result.total_execution_ms,
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def run_phase2_evaluation() -> dict[str, Any]:
    """Run deterministic Phase 2 evaluation across all synthetic scenarios."""
    results = [_evaluate_case(case) for case in SYNTHETIC_EVALUATION_CASES]
    metric_names = (
        "reflection_extraction_accuracy",
        "evidence_grounding",
        "causal_claim_prevention",
        "historical_claim_prevention",
        "recommendation_relevance",
        "safety_compliance",
    )
    metric_summary = {
        name: {
            "passed": sum(1 for item in results if item["checks"][name]),
            "total": len(results),
        }
        for name in metric_names
    }
    return {
        "mode": "deterministic_mocked_gemini",
        "cases_total": len(results),
        "cases_passed": sum(1 for item in results if item["all_passed"]),
        "metrics": metric_summary,
        "subjective_assessment_note": (
            "Automated checks verify deterministic schema, grounding, routing, and safety "
            "rules using mocked Gemini outputs. Subjective phrasing quality and live-model "
            "adherence require separate human review."
        ),
        "results": results,
    }


def main() -> int:
    report = run_phase2_evaluation()
    print(json.dumps(report, indent=2))
    return 0 if report["cases_passed"] == report["cases_total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
