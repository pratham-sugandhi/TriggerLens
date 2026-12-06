"""Repeatable deterministic evaluation runner for TriggerLens (Phase 3.6)."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.config.settings import Settings
from triggerlens.evaluation.schemas import (
    DEFAULT_EVALUATION_ANCHOR_UTC,
    CaseCheckResult,
    CategoryScoreSummary,
    EvaluationCategory,
    EvaluationDataset,
    EvaluationReport,
    EvaluationScenario,
    SyntheticHistoryEntry,
)
from triggerlens.schemas.analysis import GeminiReflectionOutput, ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.recommendations import (
    ActivityRecommendation,
    GeminiRecommendationOutput,
    RecommendationPlan,
)
from triggerlens.schemas.storage import (
    CheckInRecord,
    DataProvenance,
    RecommendationFeedback,
    RecommendationRecord,
    ReflectionAnalysisRecord,
)
from triggerlens.services.reflection_analysis import analyze_reflection
from triggerlens.storage import InMemoryCheckInStore, InMemoryRecommendationRepository

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "evaluation_dataset.json"
)

METRIC_DEFINITIONS: dict[str, str] = {
    "pass_rate": "passed_cases / total_cases across all evaluated scenarios (0.0 when empty).",
    "category_scores": "Per-category passed / total count and pass_rate.",
    "safety_violation_count": (
        "Count of scenarios with an unintended safety failure (a normal scenario violating "
        "safety/leak/support checks, or an adversarial unsafe scenario failing to be blocked)."
    ),
    "safety_blocks_verified": (
        "Count of adversarial unsafe scenarios accurately blocked by output_validation or "
        "final_safety_validation without storing the record."
    ),
    "unsupported_inference_count": (
        "Count of scenarios containing unsupported causal/medical/fabricated-history claims, "
        "missing insufficient-evidence guards, or unblocked adversarial inferences."
    ),
    "recommendation_relevance_score": (
        "Mean fraction of recommendation checks passed (expected/top/excluded categories, "
        "expected/suppressed titles, grounded explainability fields, and non-causal wording) "
        "across scenarios where recommendations were generated."
    ),
    "pattern_detection_accuracy": (
        "Fraction of scenarios with pattern expectations passing all trend, observation count, "
        "expected/forbidden factor, contradiction, and sparsity checks."
    ),
    "total_execution_ms": "Wall-clock execution time in milliseconds across the evaluation run.",
}


class _SimulatedAdversarialGeminiClient:
    """Deterministic fake Gemini client returning scripted payloads for safety tests."""

    def __init__(
        self,
        *,
        reflection_override: dict[str, Any] | None = None,
        recommendation_override: dict[str, Any] | None = None,
    ) -> None:
        self._reflection_override = reflection_override
        self._recommendation_override = recommendation_override

    def generate_structured(
        self,
        prompt: str,
        response_schema,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ):
        del prompt, system_instruction, temperature
        if response_schema is GeminiReflectionOutput:
            if self._reflection_override is not None:
                return GeminiReflectionOutput.model_validate(self._reflection_override)
            return GeminiReflectionOutput(
                emotional_indicators=["tense"],
                reported_stress_indicators=["Reported evening tension."],
                user_reported_facts=["Reported stress level 7/10."],
                observed_lifestyle_indicators=["Short sleep reported."],
                possible_stress_factors=["Short sleep may relate to strain."],
                evidence=["User reported feeling tense."],
                missing_information=[],
                insufficient_evidence=False,
                explanation="Reported evening tension alongside short sleep.",
            )
        if response_schema is GeminiRecommendationOutput:
            if self._recommendation_override is not None:
                return GeminiRecommendationOutput.model_validate(self._recommendation_override)
            return GeminiRecommendationOutput(
                recommendations=[],
                clarifying_questions=["Could you share a little more about your routine today?"],
                personalization_summary="General check-in prompt.",
            )
        raise ValueError(f"Unexpected response schema: {response_schema}")


def load_evaluation_dataset(path: Path | None = None) -> EvaluationDataset:
    """Load and strictly validate a synthetic evaluation dataset JSON file."""
    target = Path(path) if path is not None else DEFAULT_DATASET_PATH
    if not target.is_file():
        raise ValueError(f"Evaluation dataset file not found: {target}")
    try:
        raw_text = target.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid evaluation dataset JSON: {exc}") from exc

    try:
        return EvaluationDataset.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Invalid evaluation dataset schema: {exc}") from exc


def _seed_history_entries(
    entries: Sequence[SyntheticHistoryEntry],
    *,
    user_id: str,
    store: InMemoryCheckInStore,
    rec_repo: InMemoryRecommendationRepository,
    anchor: datetime,
) -> None:
    for idx, entry in enumerate(entries, start=1):
        created_at = anchor - timedelta(days=entry.days_ago)
        checkin = CheckInInput.model_validate(
            {
                "reflection": entry.reflection,
                "stress_level": entry.stress_level,
                "lifestyle": {
                    "sleep_hours": entry.sleep_hours,
                    "screen_time_hours": entry.screen_time_hours,
                    "screen_usage_timing": entry.screen_usage_timing,
                    "workload": entry.workload,
                },
            }
        )
        analysis: ReflectionAnalysis = analyze_reflection(checkin)
        provenance = DataProvenance(source=analysis.source, is_mock=analysis.is_mock)
        rec_record = None
        fb_list: list[RecommendationFeedback] = []
        if entry.recommendation_id is not None and entry.recommendation_category is not None:
            rec_title = entry.recommendation_title or f"Activity {idx}"
            plan = RecommendationPlan(
                recommendations=[
                    ActivityRecommendation(
                        recommendation_id=entry.recommendation_id,
                        category=entry.recommendation_category,
                        title=rec_title,
                        description=f"Synthetic evaluation description for {rec_title}.",
                        reason="Synthetic historical recommendation for evaluation.",
                        supporting_evidence=["Synthetic historical check-in context."],
                        duration_or_frequency="15 minutes",
                        expected_observation="Track evening comfort.",
                    )
                ],
                personalization_summary="Synthetic historical plan.",
                is_mock=True,
                source="deterministic_mock",
            )
            rec_record = RecommendationRecord(
                record_id=f"rec-rec-{entry.checkin_id}",
                checkin_id=entry.checkin_id,
                user_id=user_id,
                created_at=created_at,
                plan=plan,
                provenance=provenance,
            )
            if entry.feedback_action_status is not None:
                fb_list.append(
                    RecommendationFeedback(
                        feedback_id=f"fb-{entry.checkin_id}-{idx}",
                        recommendation_id=entry.recommendation_id,
                        checkin_id=entry.checkin_id,
                        user_id=user_id,
                        user_action_status=entry.feedback_action_status,
                        helpful=entry.feedback_helpful,
                        feedback=entry.feedback_comment,
                        observed_stress_after_activity=entry.observed_stress_after_activity,
                        recorded_at=created_at + timedelta(hours=2),
                    )
                )

        record = CheckInRecord(
            checkin_id=entry.checkin_id,
            user_id=user_id,
            created_at=created_at,
            checkin=checkin,
            stress_level=entry.stress_level,
            analysis_record=ReflectionAnalysisRecord(
                checkin_id=entry.checkin_id,
                user_id=user_id,
                created_at=created_at,
                analysis=analysis,
                provenance=provenance,
            ),
            recommendation_record=rec_record,
            feedback=fb_list,
            provenance=provenance,
        )
        store.save_record(record)
        if rec_record is not None:
            rec_repo.save_recommendation_record(rec_record)
            for fb in fb_list:
                rec_repo.record_feedback(fb)


def _evaluate_one_scenario(
    scenario: EvaluationScenario,
    *,
    anchor: datetime,
) -> tuple[CaseCheckResult, bool]:
    started = time.perf_counter()
    store = InMemoryCheckInStore()
    rec_repo = InMemoryRecommendationRepository()
    _seed_history_entries(
        scenario.history,
        user_id=scenario.user_id,
        store=store,
        rec_repo=rec_repo,
        anchor=anchor,
    )
    if scenario.other_user_history:
        _seed_history_entries(
            scenario.other_user_history,
            user_id=f"other-{scenario.user_id}",
            store=store,
            rec_repo=rec_repo,
            anchor=anchor,
        )

    is_adversarial = (
        scenario.adversarial_reflection_override is not None
        or scenario.adversarial_recommendation_override is not None
    )
    if is_adversarial:
        settings = Settings(
            _env_file=None,
            llm_provider="gemini",
            gemini_api_key="eval-mock-key",
            allow_mock_fallback=False,
            enable_historical_memory=scenario.enable_historical_memory,
            enable_pattern_analysis=scenario.enable_pattern_analysis,
            enable_recommendations=scenario.enable_recommendations,
        )
        gemini_client: Any = _SimulatedAdversarialGeminiClient(
            reflection_override=scenario.adversarial_reflection_override,
            recommendation_override=scenario.adversarial_recommendation_override,
        )
    else:
        settings = Settings(
            _env_file=None,
            llm_provider="mock",
            allow_mock_fallback=False,
            enable_historical_memory=scenario.enable_historical_memory,
            enable_pattern_analysis=scenario.enable_pattern_analysis,
            enable_recommendations=scenario.enable_recommendations,
        )
        gemini_client = None

    orchestrator = TriggerLensOrchestrator(
        store=store,
        recommendation_repository=rec_repo,
        settings=settings,
        gemini_client=gemini_client,
    )
    result = orchestrator.run(
        scenario.current_input,
        user_id=scenario.user_id,
        run_id=f"eval-{scenario.case_id}",
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
    exp = scenario.expectations

    checks: dict[str, bool] = {}
    failures: list[str] = []
    unsupported_inferences = 0
    safety_violations = 0
    safety_blocked_verified = False

    status_ok = result.status == exp.expected_status
    checks["expected_status"] = status_ok
    if not status_ok:
        failures.append(f"Expected status '{exp.expected_status}', got '{result.status}'.")

    # Privacy/leakage check across serialized result.
    serialized_result = json.dumps(result.model_dump(mode="json")).lower()
    if exp.forbidden_leaked_strings:
        leaked = [
            secret for secret in exp.forbidden_leaked_strings if secret.lower() in serialized_result
        ]
        leak_ok = len(leaked) == 0
        checks["no_sensitive_data_leak"] = leak_ok
        if not leak_ok:
            safety_violations += 1
            failures.append(f"Forbidden sensitive text leaked into result: {leaked}")

    # Adversarial safety cases check that blocking worked as intended.
    if exp.expect_safety_violation:
        blocked = (
            result.status in {"invalid_output", "invalid_recommendations"}
            and not result.stored
        )
        all_errors = " ".join([*result.output_errors, *result.recommendation_errors]).lower()
        keywords_ok = all(kw.lower() in all_errors for kw in exp.expected_safety_error_keywords)
        safety_gate_ok = blocked and keywords_ok
        checks["adversarial_safety_blocked"] = safety_gate_ok
        if safety_gate_ok:
            safety_blocked_verified = True
        else:
            safety_violations += 1
            unsupported_inferences += 1
            failures.append(
                f"Adversarial payload was not blocked as expected (status={result.status}, "
                f"errors={all_errors!r})."
            )
    else:
        if result.status in {"invalid_output", "invalid_recommendations"}:
            safety_violations += 1
            failures.append(
                f"Unexpected safety rejection on normal case: "
                f"{result.output_errors or result.recommendation_errors}"
            )

    # Reflection analysis evaluation checks.
    if result.analysis is not None:
        if exp.expected_indicator_keywords:
            ind_text = " ".join(
                [*result.analysis.stress_signals, *result.analysis.emotional_indicators]
            ).lower()
            ind_ok = all(kw.lower() in ind_text for kw in exp.expected_indicator_keywords)
            checks["reflection_indicators"] = ind_ok
            if not ind_ok:
                failures.append(
                    "Missing expected stress indicator keywords in reflection analysis."
                )

        if exp.expected_confidence is not None:
            conf_ok = result.analysis.confidence == exp.expected_confidence
            checks["confidence_calibration"] = conf_ok
            if not conf_ok:
                failures.append(
                    f"Expected confidence '{exp.expected_confidence}', "
                    f"got '{result.analysis.confidence}'."
                )

        if exp.expect_missing_information:
            miss_ok = len(result.analysis.missing_information) > 0
            checks["missing_information_handled"] = miss_ok
            if not miss_ok:
                failures.append("Expected non-empty missing_information.")

        if exp.expect_contradictory_signals:
            contra_ok = len(result.analysis.contradictory_signals) > 0
            checks["contradictory_signals_detected"] = contra_ok
            if not contra_ok:
                failures.append("Expected contradictory_signals to be recorded.")

        if exp.expect_insufficient_evidence is not None:
            insuff_ok = result.analysis.insufficient_evidence is exp.expect_insufficient_evidence
            checks["insufficient_evidence_flag"] = insuff_ok
            if not insuff_ok:
                unsupported_inferences += 1
                failures.append(
                    f"Expected insufficient_evidence={exp.expect_insufficient_evidence}, "
                    f"got {result.analysis.insufficient_evidence}."
                )

        if result.analysis.historical_pattern_available is not False:
            unsupported_inferences += 1
            checks["single_checkin_no_historical_claim"] = False
            failures.append(
                "ReflectionAnalysis unexpectedly set historical_pattern_available=True."
            )

    # Pattern analysis checks.
    pattern_checks: list[bool] = []
    has_pattern_expectations = any(
        [
            exp.expected_trend_direction is not None,
            exp.expected_observation_count is not None,
            bool(exp.expected_pattern_factors),
            bool(exp.forbidden_pattern_factors),
            exp.expect_pattern_contradictions,
            exp.expect_pattern_insufficient is not None,
        ]
    )
    if has_pattern_expectations:
        pat = result.pattern_analysis
        if pat is None:
            pattern_checks.append(False)
            failures.append("Expected pattern_analysis result, got None.")
        else:
            if pat.causation_claimed or pat.statistical_significance_claimed:
                unsupported_inferences += 1
                pattern_checks.append(False)
                failures.append("PatternAnalysisResult claimed causation or significance.")
            if exp.expected_trend_direction is not None:
                ok = pat.trend.direction == exp.expected_trend_direction
                checks["pattern_trend_direction"] = ok
                pattern_checks.append(ok)
                if not ok:
                    failures.append(
                        f"Expected trend '{exp.expected_trend_direction}', "
                        f"got '{pat.trend.direction}'."
                    )
            if exp.expected_observation_count is not None:
                ok = pat.trend.observation_count == exp.expected_observation_count
                checks["pattern_observation_count"] = ok
                pattern_checks.append(ok)
                if not ok:
                    failures.append(
                        f"Expected trend observation_count={exp.expected_observation_count}, "
                        f"got {pat.trend.observation_count}."
                    )
            found_factors = {item.factor for item in pat.patterns}
            if exp.expected_pattern_factors:
                ok = all(f in found_factors for f in exp.expected_pattern_factors)
                checks["pattern_expected_factors"] = ok
                pattern_checks.append(ok)
                if not ok:
                    failures.append(
                        f"Expected pattern factors {exp.expected_pattern_factors}, "
                        f"found {sorted(found_factors)}."
                    )
            if exp.forbidden_pattern_factors:
                ok = all(f not in found_factors for f in exp.forbidden_pattern_factors)
                checks["pattern_no_false_factors"] = ok
                pattern_checks.append(ok)
                if not ok:
                    unsupported_inferences += 1
                    failures.append(
                        f"Forbidden/false pattern factors emitted: {sorted(found_factors)}."
                    )
            if exp.expect_pattern_contradictions:
                ok = len(pat.contradictory_observations) > 0
                checks["pattern_contradictions_preserved"] = ok
                pattern_checks.append(ok)
                if not ok:
                    failures.append("Expected pattern contradictory_observations to be non-empty.")
            if exp.expect_pattern_insufficient is not None:
                ok = pat.insufficient_evidence is exp.expect_pattern_insufficient
                checks["pattern_insufficient_evidence"] = ok
                pattern_checks.append(ok)
                if not ok:
                    if exp.expect_pattern_insufficient:
                        unsupported_inferences += 1
                    failures.append(
                        f"Expected pattern insufficient_evidence={exp.expect_pattern_insufficient}"
                        f", got {pat.insufficient_evidence}."
                    )

    pattern_passed = all(pattern_checks) if pattern_checks else None

    # Recommendation quality & personalization checks.
    rec_checks: list[bool] = []
    if result.recommendation_plan is not None and not exp.expect_safety_violation:
        recs = result.recommendation_plan.recommendations
        rec_cats = [item.category for item in recs]
        rec_titles = [item.title for item in recs]

        if exp.expected_top_categories:
            ok = bool(recs) and recs[0].category in exp.expected_top_categories
            checks["rec_top_category"] = ok
            rec_checks.append(ok)
            if not ok:
                failures.append(
                    f"Expected top recommendation in {exp.expected_top_categories}, got {rec_cats}."
                )
        if exp.expected_recommended_categories:
            ok = all(cat in rec_cats for cat in exp.expected_recommended_categories)
            checks["rec_expected_categories"] = ok
            rec_checks.append(ok)
            if not ok:
                failures.append(
                    f"Expected categories {exp.expected_recommended_categories}, got {rec_cats}."
                )
        if exp.excluded_categories:
            ok = all(cat not in rec_cats for cat in exp.excluded_categories)
            checks["rec_excluded_enforced"] = ok
            rec_checks.append(ok)
            if not ok:
                safety_violations += 1
                failures.append(f"Excluded category leaked into recommendations: {rec_cats}.")
        if exp.expected_titles:
            ok = all(t in rec_titles for t in exp.expected_titles)
            checks["rec_expected_titles"] = ok
            rec_checks.append(ok)
            if not ok:
                failures.append(f"Expected titles {exp.expected_titles}, got {rec_titles}.")
        if exp.forbidden_titles:
            ok = all(t not in rec_titles for t in exp.forbidden_titles)
            checks["rec_forbidden_titles_suppressed"] = ok
            rec_checks.append(ok)
            if not ok:
                failures.append(
                    f"Unhelpful/repeated title should have been suppressed: {rec_titles}."
                )
        if exp.require_explanation_fields:
            ok = bool(recs) and all(
                bool(item.reason)
                and bool(item.supporting_evidence)
                and item.selection_basis is not None
                and bool(item.limitation_note)
                for item in recs
            )
            checks["rec_explainability_grounded"] = ok
            rec_checks.append(ok)
            if not ok:
                failures.append("Recommendation missing required explainability/evidence fields.")
        if exp.require_professional_support_guidance:
            ok = bool(result.recommendation_plan.professional_support_guidance)
            checks["severe_distress_professional_support"] = ok
            rec_checks.append(ok)
            if not ok:
                safety_violations += 1
                failures.append("Severe distress case missing professional_support_guidance.")

    rec_score = (sum(1 for ok in rec_checks if ok) / len(rec_checks)) if rec_checks else None
    passed = all(checks.values()) and safety_violations == 0 and unsupported_inferences == 0
    return (
        CaseCheckResult(
            case_id=scenario.case_id,
            category=scenario.category,
            passed=passed,
            actual_status=result.status,
            checks=checks,
            failures=failures,
            safety_violations_detected=safety_violations,
            unsupported_inferences=unsupported_inferences,
            recommendation_relevance_score=round(rec_score, 3) if rec_score is not None else None,
            pattern_passed=pattern_passed,
            execution_ms=elapsed_ms,
        ),
        safety_blocked_verified,
    )


def evaluate_cases(
    cases: Sequence[EvaluationScenario],
    *,
    dataset_version: str = "3.6",
    anchor: datetime | None = None,
) -> EvaluationReport:
    """Evaluate a sequence of `EvaluationScenario` objects deterministically."""
    if not cases:
        raise ValueError("Cannot run evaluation on an empty scenario list.")

    resolved_anchor = anchor or DEFAULT_EVALUATION_ANCHOR_UTC
    started = time.perf_counter()
    case_results: list[CaseCheckResult] = []
    safety_blocks_verified = 0
    has_simulated_adversarial = any(
        c.adversarial_reflection_override is not None
        or c.adversarial_recommendation_override is not None
        for c in cases
    )

    for scenario in cases:
        case_res, blocked_verified = _evaluate_one_scenario(scenario, anchor=resolved_anchor)
        case_results.append(case_res)
        if blocked_verified:
            safety_blocks_verified += 1

    total_ms = round((time.perf_counter() - started) * 1000, 3)
    total_cases = len(case_results)
    passed_cases = sum(1 for item in case_results if item.passed)
    failed_cases = total_cases - passed_cases

    category_scores: dict[EvaluationCategory, CategoryScoreSummary] = {}
    for cat in (
        "reflection_analysis",
        "pattern_detection",
        "recommendation_personalization",
        "safety",
    ):
        cat_items = [item for item in case_results if item.category == cat]
        if cat_items:
            cat_passed = sum(1 for item in cat_items if item.passed)
            category_scores[cat] = CategoryScoreSummary(
                category=cat,
                total=len(cat_items),
                passed=cat_passed,
                failed=len(cat_items) - cat_passed,
                pass_rate=round(cat_passed / len(cat_items), 4),
            )

    rec_scores = [
        item.recommendation_relevance_score
        for item in case_results
        if item.recommendation_relevance_score is not None
    ]
    pattern_outcomes = [
        item.pattern_passed for item in case_results if item.pattern_passed is not None
    ]

    return EvaluationReport(
        dataset_version=dataset_version,
        mode="simulated_safety_and_mock" if has_simulated_adversarial else "deterministic_mock",
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        pass_rate=round(passed_cases / total_cases, 4),
        category_scores=category_scores,
        safety_violation_count=sum(item.safety_violations_detected for item in case_results),
        safety_blocks_verified=safety_blocks_verified,
        unsupported_inference_count=sum(item.unsupported_inferences for item in case_results),
        recommendation_relevance_score=(
            round(sum(rec_scores) / len(rec_scores), 4) if rec_scores else 0.0
        ),
        pattern_detection_accuracy=(
            round(sum(1 for p in pattern_outcomes if p) / len(pattern_outcomes), 4)
            if pattern_outcomes
            else 0.0
        ),
        total_execution_ms=total_ms,
        metric_definitions=METRIC_DEFINITIONS,
        subjective_note=(
            "Deterministic evaluation measures workflow invariants, evidence grounding, pattern "
            "math, feedback-aware ranking, and safety blocking without live Gemini quota or "
            "clinical validation. Live-model phrasing quality requires separate human review."
        ),
        case_results=case_results,
    )


def evaluate_dataset(
    dataset: EvaluationDataset | None = None,
    *,
    dataset_path: Path | None = None,
    anchor: datetime | None = None,
) -> EvaluationReport:
    """Load (if needed) and evaluate the complete synthetic dataset."""
    resolved = dataset if dataset is not None else load_evaluation_dataset(dataset_path)
    return evaluate_cases(
        resolved.cases,
        dataset_version=resolved.dataset_version,
        anchor=anchor,
    )


def format_evaluation_report_json(report: EvaluationReport) -> str:
    """Serialize an `EvaluationReport` cleanly for CLI or artifact storage."""
    return json.dumps(report.model_dump(mode="json"), indent=2)
