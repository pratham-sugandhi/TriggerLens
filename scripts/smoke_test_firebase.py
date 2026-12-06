"""Opt-in live Firebase Realtime Database smoke test for Phase 3.7.

Requires `--confirm-live` and valid `FIREBASE_CREDENTIALS_PATH` and
`FIREBASE_DATABASE_URL` settings (or `FIREBASE_DATABASE_EMULATOR_HOST`).
Uses a dedicated synthetic `smoke-test-user-*` namespace, tests profile,
check-in, duplicate prevention, recommendation, feedback, date-range query,
user isolation, and history metadata, and deletes ONLY the temporary test
namespace when `--confirm-cleanup` is explicitly provided.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from dotenv import load_dotenv

from triggerlens.config.preflight import validate_preflight
from triggerlens.config.settings import Settings
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.recommendations import ActivityRecommendation, RecommendationPlan
from triggerlens.schemas.storage import (
    CheckInRecord,
    DataProvenance,
    RecommendationFeedback,
    RecommendationRecord,
    ReflectionAnalysisRecord,
    UserProfile,
)
from triggerlens.services.reflection_analysis import analyze_reflection
from triggerlens.storage.errors import StorageError
from triggerlens.storage.factory import create_storage_repositories
from triggerlens.storage.firebase_client import FirebaseRealtimeDatabase, initialize_firebase_app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Opt-in live Firebase RTDB smoke test.")
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required flag confirming intent to write a synthetic test namespace in RTDB.",
    )
    parser.add_argument(
        "--confirm-cleanup",
        action="store_true",
        help="Explicit opt-in required to delete the synthetic smoke-test-user-* node afterward.",
    )
    args = parser.parse_args(argv)
    if not args.confirm_live:
        print(
            json.dumps(
                {
                    "ok": False,
                    "status": "not_run",
                    "reason": (
                        "Pass --confirm-live (and optionally --confirm-cleanup) to run "
                        "the live Firebase RTDB smoke test."
                    ),
                },
                indent=2,
            )
        )
        return 1

    load_dotenv()
    base_settings = Settings()
    logging.basicConfig(level=base_settings.log_level)

    preflight = validate_preflight(base_settings, require_firebase=True)
    if not preflight.ok:
        print(
            json.dumps(
                {
                    "ok": False,
                    "status": "preflight_failed",
                    "errors": preflight.errors,
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1

    settings = base_settings.model_copy(update={"storage_backend": "firebase"})
    test_user_id = f"smoke-test-user-{uuid4().hex[:12]}"
    other_user_id = f"smoke-other-user-{uuid4().hex[:12]}"
    test_checkin_id = f"smoke-chk-{uuid4().hex[:12]}"
    test_run_id = f"smoke-run-{uuid4().hex[:12]}"
    now = datetime.now(UTC)

    try:
        app = initialize_firebase_app(settings, app_name=f"smoke-{uuid4().hex[:8]}")
        db_wrapper = FirebaseRealtimeDatabase(
            app=app,
            database_url=settings.firebase_database_url,
        )
        bundle = create_storage_repositories(settings)
    except StorageError as exc:
        print(
            json.dumps(
                {"ok": False, "status": "config_or_init_failed", "error": str(exc)},
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1

    cleanup_succeeded: bool | None = None
    cleanup_error: str | None = None
    run_error: str | None = None

    try:
        # 1. Profile creation & retrieval
        bundle.profile_repository.upsert(UserProfile(user_id=test_user_id))
        fetched_profile = bundle.profile_repository.get(user_id=test_user_id)
        if fetched_profile is None or fetched_profile.user_id != test_user_id:
            raise StorageError("Profile creation/retrieval failed.")

        # 2. Check-in persistence & retrieval + duplicate prevention
        checkin = CheckInInput.model_validate(
            {
                "reflection": "Synthetic smoke test reflection.",
                "stress_level": 4,
                "lifestyle": {"sleep_hours": 7.5, "workload": "moderate"},
            }
        )
        analysis = analyze_reflection(checkin)
        provenance = DataProvenance(
            source=analysis.source,
            is_mock=analysis.is_mock,
            run_id=test_run_id,
        )
        record = CheckInRecord(
            checkin_id=test_checkin_id,
            user_id=test_user_id,
            run_id=test_run_id,
            created_at=now,
            checkin=checkin,
            stress_level=4,
            analysis_record=ReflectionAnalysisRecord(
                checkin_id=test_checkin_id,
                user_id=test_user_id,
                created_at=now,
                analysis=analysis,
                provenance=provenance,
            ),
            provenance=provenance,
        )
        bundle.checkin_store.save_record(record)
        duplicate_saved = bundle.checkin_store.save_record(record)
        if duplicate_saved.checkin_id != test_checkin_id:
            raise StorageError("Duplicate check-in idempotency check failed.")
        if bundle.checkin_store.count_by_user(user_id=test_user_id) != 1:
            raise StorageError("Duplicate check-in created extra stored records.")

        # 3. Date-range query & user isolation
        ranged = bundle.checkin_store.list_by_date_range(
            user_id=test_user_id,
            start=now - timedelta(hours=1),
            end=now + timedelta(hours=1),
        )
        if len(ranged) != 1:
            raise StorageError("Date-range query did not return the expected single record.")
        if bundle.checkin_store.get_by_id(user_id=other_user_id, checkin_id=test_checkin_id):
            raise StorageError("Cross-user isolation check failed.")

        # 4. Recommendation & feedback persistence and retrieval
        rec_id = f"smoke-rec-{uuid4().hex[:10]}"
        plan = RecommendationPlan(
            recommendations=[
                ActivityRecommendation(
                    recommendation_id=rec_id,
                    category="short_breaks",
                    title="Synthetic smoke break",
                    description="Synthetic smoke test activity.",
                    reason="Synthetic smoke verification.",
                    supporting_evidence=["Synthetic smoke check-in."],
                    duration_or_frequency="5 minutes",
                    expected_observation="Synthetic check.",
                )
            ],
            personalization_summary="Synthetic smoke summary.",
            is_mock=True,
            source="deterministic_mock",
        )
        rec_record = RecommendationRecord(
            checkin_id=test_checkin_id,
            user_id=test_user_id,
            created_at=now,
            plan=plan,
            provenance=provenance,
        )
        bundle.recommendation_repository.save_recommendation_record(rec_record)
        fetched_rec = bundle.recommendation_repository.get_for_checkin(
            user_id=test_user_id,
            checkin_id=test_checkin_id,
        )
        if fetched_rec is None:
            raise StorageError("Recommendation retrieval failed.")

        bundle.recommendation_repository.record_feedback(
            RecommendationFeedback(
                recommendation_id=rec_id,
                checkin_id=test_checkin_id,
                user_id=test_user_id,
                user_action_status="completed",
                helpful=True,
                observed_stress_after_activity=3,
                recorded_at=now,
            )
        )
        fb_list = bundle.recommendation_repository.list_feedback_for_checkin(
            user_id=test_user_id,
            checkin_id=test_checkin_id,
        )
        if len(fb_list) != 1 or fb_list[0].helpful is not True:
            raise StorageError("Feedback retrieval verification failed.")

        # 5. Profile & history metadata update verification
        bundle.profile_repository.record_checkin_activity(
            user_id=test_user_id,
            checkin_at=now,
            history_state="BUILDING_HISTORY",
            checkin_count=1,
            preferences=checkin.preferences,
        )
        history_meta_raw = db_wrapper.reference(f"users/{test_user_id}/history_metadata").get()
        if not isinstance(history_meta_raw, dict) or history_meta_raw.get("total_checkins") != 1:
            raise StorageError("History metadata update check failed.")
    except StorageError as exc:
        run_error = str(exc)
    finally:
        if args.confirm_cleanup:
            try:
                db_wrapper.reference(f"users/{test_user_id}").delete()
                cleanup_succeeded = True
            except Exception as exc:
                cleanup_succeeded = False
                cleanup_error = (
                    f"Cleanup failed for users/{test_user_id}: {type(exc).__name__}"
                )
        else:
            cleanup_succeeded = False
            cleanup_error = "Cleanup skipped (pass --confirm-cleanup to delete test namespace)."

    if run_error is not None or (args.confirm_cleanup and cleanup_succeeded is False):
        print(
            json.dumps(
                {
                    "ok": False,
                    "status": "smoke_test_failed",
                    "test_user_namespace": test_user_id,
                    "error": run_error,
                    "cleanup_succeeded": cleanup_succeeded,
                    "cleanup_error": cleanup_error,
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                "ok": True,
                "status": "passed",
                "test_user_namespace": test_user_id,
                "cleanup_succeeded": cleanup_succeeded,
                "cleanup_error": cleanup_error,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
