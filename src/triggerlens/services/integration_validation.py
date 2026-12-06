"""End-to-end 10-step integration validator for offline and live TriggerLens modes (Phase 3.7)."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.config.preflight import validate_preflight
from triggerlens.config.settings import Settings, get_settings
from triggerlens.schemas.analysis import GeminiReflectionOutput, ReflectionAnalysis
from triggerlens.schemas.recommendations import (
    GeminiRecommendationItem,
    GeminiRecommendationOutput,
)
from triggerlens.schemas.storage import RecommendationFeedback, UserProfile
from triggerlens.services.gemini_client import GeminiClient, GeminiClientError
from triggerlens.storage.errors import StorageError
from triggerlens.storage.factory import create_storage_repositories
from triggerlens.storage.firebase_client import FirebaseRealtimeDatabase, initialize_firebase_app
from triggerlens.storage.in_memory import (
    InMemoryCheckInStore,
    InMemoryRecommendationRepository,
    InMemoryUserProfileRepository,
)
from triggerlens.storage.protocols import (
    CheckInRepository,
    RecommendationRepository,
    UserProfileRepository,
)

IntegrationMode = Literal[
    "offline_mock",
    "live_gemini_only",
    "live_firebase_only",
    "full_live",
]


class IntegrationValidationResult(BaseModel):
    """Structured result for the Phase 3.7 10-step integration flow."""

    model_config = ConfigDict(extra="forbid")

    mode: IntegrationMode
    executed: bool
    ok: bool
    user_id: str | None = None
    steps_completed: list[str] = Field(default_factory=list)
    reflection_source: str | None = None
    recommendation_source: str | None = None
    pattern_analyzed: bool = False
    feedback_influenced_ranking: bool = False
    cleaned_up: bool | None = None
    cleanup_error: str | None = None
    error: str | None = None
    total_execution_ms: float = Field(default=0.0, ge=0.0)
    note: str = Field(min_length=1)


class _OfflineIntegrationGeminiClient:
    """Deterministic fake Gemini client modeling the 10-step flow without credentials."""

    def generate_structured(
        self,
        prompt: str,
        response_schema,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ):
        del system_instruction, temperature
        if response_schema is GeminiReflectionOutput:
            return GeminiReflectionOutput(
                emotional_indicators=["stressed", "tired"],
                reported_stress_indicators=["Feeling tense after evening screen work."],
                user_reported_facts=[
                    "Stress level 8/10.",
                    "Short sleep and late-night screens reported.",
                ],
                observed_lifestyle_indicators=["Short sleep (< 6h) and late-night screens."],
                possible_stress_factors=["Late-night screen use and short sleep may co-occur."],
                evidence=["User reflection describes tension after late screen work."],
                missing_information=[],
                insufficient_evidence=False,
                explanation=(
                    "User-reported facts note 8/10 stress alongside short sleep and late screens."
                ),
            )
        if response_schema is GeminiRecommendationOutput:
            # Offer diverse items so unhelpful/repeated items are replaced by personalization.
            if "30-minute pre-sleep screen buffer" in prompt and (
                "previously_unhelpful_or_dismissed_propose_alternatives" in prompt
            ):
                return GeminiRecommendationOutput(
                    recommendations=[
                        GeminiRecommendationItem(
                            category="screen_time_management",
                            title="30-minute pre-sleep screen buffer",
                            description="Place phone away 30 minutes before bed.",
                            reason="Addresses evening screen exposure.",
                            supporting_evidence=["Late-night screen timing."],
                            duration_or_frequency="30 minutes tonight",
                            expected_observation="Notice evening wind-down.",
                        ),
                        GeminiRecommendationItem(
                            category="sleep_routine",
                            title="Fixed wake-anchor and calm room transition",
                            description="Lower room lighting 20 minutes before bed.",
                            reason="Fresh sleep-routine step aligned with helpful category.",
                            supporting_evidence=["Reported short sleep."],
                            duration_or_frequency="20 minutes tonight",
                            expected_observation="Note next-morning alertness.",
                        ),
                    ],
                    personalization_summary=(
                        "Adapted recommendations based on historical patterns and prior feedback."
                    ),
                    pattern_summary=(
                        "Observed co-occurrence between short sleep and elevated stress across "
                        "check-ins without claiming causation."
                    ),
                )
            return GeminiRecommendationOutput(
                recommendations=[
                    GeminiRecommendationItem(
                        category="screen_time_management",
                        title="30-minute pre-sleep screen buffer",
                        description="Place phone away 30 minutes before bed.",
                        reason="Addresses late-night screen exposure.",
                        supporting_evidence=["Late-night screen timing."],
                        duration_or_frequency="30 minutes tonight",
                        expected_observation="Notice evening calmness.",
                    ),
                    GeminiRecommendationItem(
                        category="sleep_routine",
                        title="Consistent 20-minute wind-down window",
                        description="Take 20 calm minutes before sleep.",
                        reason="Supports evening routine alongside short sleep.",
                        supporting_evidence=["Reported short sleep."],
                        duration_or_frequency="20 minutes tonight",
                        expected_observation="Notice morning rest.",
                    ),
                ],
                personalization_summary="Tailored to evening screen use and sleep context.",
            )
        raise ValueError(f"Unsupported schema: {response_schema}")


def run_end_to_end_integration(
    *,
    use_live_gemini: bool = False,
    use_live_firebase: bool = False,
    settings: Settings | None = None,
    gemini_client: Any | None = None,
    profile_repository: UserProfileRepository | None = None,
    checkin_repository: CheckInRepository | None = None,
    recommendation_repository: RecommendationRepository | None = None,
    cleanup_firebase: bool = False,
) -> IntegrationValidationResult:
    """Run the 10-step Phase 3.7 integration flow in offline or explicit live mode."""
    started = time.perf_counter()
    resolved_settings = settings if settings is not None else get_settings()
    if use_live_gemini and use_live_firebase:
        mode: IntegrationMode = "full_live"
    elif use_live_gemini:
        mode = "live_gemini_only"
    elif use_live_firebase:
        mode = "live_firebase_only"
    else:
        mode = "offline_mock"

    if use_live_gemini or use_live_firebase:
        preflight = validate_preflight(
            resolved_settings,
            require_gemini=use_live_gemini,
            require_firebase=use_live_firebase,
        )
        if not preflight.ok:
            return IntegrationValidationResult(
                mode=mode,
                executed=False,
                ok=False,
                error="; ".join(preflight.errors),
                total_execution_ms=round((time.perf_counter() - started) * 1000, 3),
                note="Live integration skipped because required credentials/config are missing.",
            )

    test_uid = f"smoke-test-user-{uuid4().hex[:12]}"
    steps: list[str] = []
    db_wrapper: FirebaseRealtimeDatabase | None = None
    cleaned_up: bool | None = None
    cleanup_error: str | None = None

    try:
        # Configure storage repositories (in-memory or Firebase).
        if use_live_firebase and checkin_repository is None:
            fb_settings = resolved_settings.model_copy(update={"storage_backend": "firebase"})
            app = initialize_firebase_app(fb_settings, app_name=f"int-{uuid4().hex[:8]}")
            db_wrapper = FirebaseRealtimeDatabase(
                app=app,
                database_url=fb_settings.firebase_database_url,
            )
            bundle = create_storage_repositories(fb_settings)
            prof_repo: UserProfileRepository = profile_repository or bundle.profile_repository
            chk_repo: CheckInRepository = checkin_repository or bundle.checkin_store
            rec_repo: RecommendationRepository = (
                recommendation_repository or bundle.recommendation_repository
            )
        else:
            prof_repo = profile_repository or InMemoryUserProfileRepository()
            chk_repo = checkin_repository or InMemoryCheckInStore()
            rec_repo = recommendation_repository or InMemoryRecommendationRepository()

        # Configure Gemini client (strict allow_mock_fallback=False in live mode).
        if use_live_gemini:
            run_settings = resolved_settings.model_copy(
                update={
                    "llm_provider": "gemini",
                    "allow_mock_fallback": False,
                    "enable_historical_memory": True,
                    "enable_pattern_analysis": True,
                    "enable_recommendations": True,
                }
            )
            client = gemini_client if gemini_client is not None else GeminiClient(
                settings=run_settings
            )
        elif gemini_client is not None:
            run_settings = resolved_settings.model_copy(
                update={
                    "llm_provider": "gemini",
                    "allow_mock_fallback": False,
                    "enable_historical_memory": True,
                    "enable_pattern_analysis": True,
                    "enable_recommendations": True,
                }
            )
            client = gemini_client
        else:
            # Offline integration exercises Gemini-style schema flow via scripted fake client.
            run_settings = resolved_settings.model_copy(
                update={
                    "llm_provider": "gemini",
                    "gemini_api_key": resolved_settings.gemini_api_key or "offline-mock-key",
                    "allow_mock_fallback": False,
                    "enable_historical_memory": True,
                    "enable_pattern_analysis": True,
                    "enable_recommendations": True,
                }
            )
            client = _OfflineIntegrationGeminiClient()

        # Step 1: Create synthetic user profile.
        created_profile = prof_repo.upsert(UserProfile(user_id=test_uid))
        fetched_profile = prof_repo.get(user_id=test_uid)
        if fetched_profile is None or fetched_profile.user_id != created_profile.user_id:
            raise StorageError("User profile creation/read-back failed.")
        steps.append("1_create_synthetic_profile")

        orchestrator = TriggerLensOrchestrator(
            store=chk_repo,
            profile_repository=prof_repo,
            recommendation_repository=rec_repo,
            settings=run_settings,
            gemini_client=client,
            enable_historical_memory=True,
            enable_pattern_analysis=True,
            enable_recommendations=True,
        )

        # Submit check-ins #1 and #2 so multi-checkin history & patterns build cleanly.
        base_payload = {
            "reflection": (
                "Synthetic test check-in: slept 5 hours and used screens late before bed."
            ),
            "stress_level": 8,
            "lifestyle": {
                "sleep_hours": 5.0,
                "screen_time_hours": 9.0,
                "screen_usage_timing": "late night before sleep",
                "workload": "high",
            },
            "preferences": {
                "preferred_categories": ["sleep_routine"],
            },
        }
        first = orchestrator.run(
            base_payload,
            user_id=test_uid,
            run_id=f"run-step2-{uuid4().hex[:8]}",
        )
        if first.status != "complete" or not first.stored or first.analysis is None:
            raise RuntimeError(
                f"Initial check-in failed (status={first.status}, "
                f"error={first.analysis_error or first.storage_error})."
            )
        steps.append("2_submit_first_checkin")
        steps.append("3_gemini_reflection_analysis")

        # Save check-in #2 so history volume builds before check-in #3 pattern analysis.
        second = orchestrator.run(
            {
                **base_payload,
                "reflection": (
                    "Synthetic follow-up: tired again after 5 hours sleep and late screens."
                ),
            },
            user_id=test_uid,
            run_id=f"run-step2b-{uuid4().hex[:8]}",
        )
        if second.status != "complete" or not second.stored:
            raise RuntimeError(f"Second check-in failed (status={second.status}).")

        # Step 4-7: Third check-in runs historical retrieval, pattern detection, rec gen & storage.
        third = orchestrator.run(
            base_payload,
            user_id=test_uid,
            run_id=f"run-step4-{uuid4().hex[:8]}",
        )
        if (
            third.status != "complete"
            or not third.stored
            or third.historical_context is None
            or not third.historical_context_used
            or third.pattern_analysis is None
            or third.recommendation_plan is None
            or third.checkin_id is None
        ):
            raise RuntimeError(f"Pattern/recommendation run failed (status={third.status}).")

        steps.append("4_retrieve_historical_context")
        steps.append("5_detect_patterns")
        steps.append("6_generate_personalized_recommendations")

        persisted_rec = rec_repo.get_for_checkin(
            user_id=test_uid,
            checkin_id=third.checkin_id,
        )
        if persisted_rec is None or not persisted_rec.plan.recommendations:
            raise StorageError("Saved recommendations could not be read back from repository.")
        steps.append("7_save_recommendations")

        # Step 8: Submit synthetic feedback (mark top non-sleep item unhelpful, sleep item helpful).
        target_unhelpful = persisted_rec.plan.recommendations[0]
        target_helpful = next(
            (r for r in persisted_rec.plan.recommendations if r.category == "sleep_routine"),
            persisted_rec.plan.recommendations[-1],
        )
        now = datetime.now(UTC)
        rec_repo.record_feedback(
            RecommendationFeedback(
                feedback_id=f"fb-unhelp-{uuid4().hex[:8]}",
                recommendation_id=target_unhelpful.recommendation_id,
                checkin_id=third.checkin_id,
                user_id=test_uid,
                user_action_status="tried",
                helpful=False,
                feedback="Did not help me unwind.",
                recorded_at=now,
            )
        )
        if target_helpful.recommendation_id != target_unhelpful.recommendation_id:
            rec_repo.record_feedback(
                RecommendationFeedback(
                    feedback_id=f"fb-help-{uuid4().hex[:8]}",
                    recommendation_id=target_helpful.recommendation_id,
                    checkin_id=third.checkin_id,
                    user_id=test_uid,
                    user_action_status="completed",
                    helpful=True,
                    feedback="Helpful calming step.",
                    observed_stress_after_activity=5,
                    recorded_at=now + timedelta(seconds=1),
                )
            )
        steps.append("8_submit_synthetic_feedback")

        # Step 9 & 10: Run follow-up check-in and verify feedback influenced ranking.
        fourth = orchestrator.run(
            base_payload,
            user_id=test_uid,
            run_id=f"run-step9-{uuid4().hex[:8]}",
        )
        if fourth.status != "complete" or not fourth.stored or fourth.recommendation_plan is None:
            raise RuntimeError(f"Follow-up check-in failed (status={fourth.status}).")
        steps.append("9_run_followup_checkin")

        followup_titles = {item.title for item in fourth.recommendation_plan.recommendations}
        feedback_reflected = target_unhelpful.title not in followup_titles or any(
            any(
                "unhelpful" in factor or "helpful" in factor or "repeat" in factor
                for factor in item.ranking_factors
            )
            for item in fourth.recommendation_plan.recommendations
        )
        if not feedback_reflected:
            raise RuntimeError("Follow-up recommendations did not reflect prior feedback signals.")
        steps.append("10_verify_feedback_ranking_influence")

        assert isinstance(third.analysis, ReflectionAnalysis)
        return IntegrationValidationResult(
            mode=mode,
            executed=True,
            ok=True,
            user_id=test_uid,
            steps_completed=steps,
            reflection_source=fourth.analysis_source,
            recommendation_source=fourth.recommendation_plan.source,
            pattern_analyzed=fourth.pattern_analysis is not None,
            feedback_influenced_ranking=feedback_reflected,
            cleaned_up=cleaned_up,
            cleanup_error=cleanup_error,
            total_execution_ms=round((time.perf_counter() - started) * 1000, 3),
            note=f"Completed all 10 integration steps successfully in mode='{mode}'.",
        )
    except (GeminiClientError, StorageError, RuntimeError, ValueError) as exc:
        return IntegrationValidationResult(
            mode=mode,
            executed=True,
            ok=False,
            user_id=test_uid,
            steps_completed=steps,
            cleaned_up=cleaned_up,
            cleanup_error=cleanup_error,
            error=str(exc),
            total_execution_ms=round((time.perf_counter() - started) * 1000, 3),
            note=f"Integration stopped in mode='{mode}': {type(exc).__name__}.",
        )
    finally:
        if db_wrapper is not None and cleanup_firebase:
            try:
                db_wrapper.reference(f"users/{test_uid}").delete()
                cleaned_up = True
            except Exception as exc:
                cleaned_up = False
                cleanup_error = f"Cleanup failed for users/{test_uid}: {type(exc).__name__}"
        elif db_wrapper is not None and not cleanup_firebase:
            cleaned_up = False
            cleanup_error = "Cleanup skipped (cleanup_firebase=False)."
