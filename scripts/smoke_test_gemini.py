"""Opt-in live Gemini API integration smoke test for Phase 3.7.

Requires `--confirm-live` and valid `GEMINI_API_KEY` configuration.
Uses `allow_mock_fallback=False` strictly so live failures are never masked
by mock fallback, uses synthetic reflections only, and never prints API keys
or raw reflection text.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from uuid import uuid4

from dotenv import load_dotenv

from triggerlens.config.preflight import validate_preflight
from triggerlens.config.settings import Settings
from triggerlens.safety.validation import (
    validate_output_safety,
    validate_recommendations_safety,
)
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.services.gemini_client import (
    GeminiClient,
    GeminiClientError,
    reset_active_run_id,
    set_active_run_id,
)
from triggerlens.services.gemini_reflection_analysis import analyze_reflection_with_gemini
from triggerlens.services.integration_validation import run_end_to_end_integration
from triggerlens.services.recommendation_engine import generate_recommendations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Opt-in live Gemini integration smoke test.")
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required flag confirming intent to execute live Gemini API calls.",
    )
    args = parser.parse_args(argv)
    if not args.confirm_live:
        print(
            json.dumps(
                {
                    "ok": False,
                    "status": "not_run",
                    "reason": "Pass --confirm-live to run live Gemini API validation.",
                },
                indent=2,
            )
        )
        return 1

    load_dotenv()
    base_settings = Settings()
    logging.basicConfig(level=base_settings.log_level)

    preflight = validate_preflight(base_settings, require_gemini=True)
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

    # Strict live mode: never allow silent mock fallback.
    live_settings = base_settings.model_copy(
        update={
            "llm_provider": "gemini",
            "allow_mock_fallback": False,
            "enable_historical_memory": True,
            "enable_pattern_analysis": True,
            "enable_recommendations": True,
        }
    )

    smoke_run_id = f"smoke-gemini-{uuid4().hex[:10]}"
    started = time.perf_counter()
    token = set_active_run_id(smoke_run_id)
    try:
        client = GeminiClient(settings=live_settings)
        connectivity_reply = client.check_connectivity()

        synthetic_checkin = CheckInInput.model_validate(
            {
                "reflection": (
                    "Synthetic smoke reflection: felt overwhelmed by deadlines after "
                    "5 hours of sleep and late-night screen use."
                ),
                "stress_level": 7,
                "lifestyle": {
                    "sleep_hours": 5.0,
                    "screen_time_hours": 8.5,
                    "screen_usage_timing": "late night before sleep",
                    "workload": "high",
                },
                "preferences": {"preferred_categories": ["sleep_routine", "short_breaks"]},
            }
        )

        reflection_analysis = analyze_reflection_with_gemini(
            synthetic_checkin,
            client=client,
            settings=live_settings,
        )
        output_safety = validate_output_safety(reflection_analysis)
        if not output_safety.passed:
            raise GeminiClientError(
                f"Live Gemini reflection failed safety validation: {output_safety.errors}"
            )

        rec_plan = generate_recommendations(
            synthetic_checkin,
            reflection_analysis,
            client=client,
            settings=live_settings,
        )
        rec_safety = validate_recommendations_safety(
            rec_plan,
            checkin=synthetic_checkin,
            analysis=reflection_analysis,
        )
        if not rec_safety.passed:
            raise GeminiClientError(
                f"Live Gemini recommendations failed safety validation: {rec_safety.errors}"
            )

        e2e_result = run_end_to_end_integration(
            use_live_gemini=True,
            use_live_firebase=False,
            settings=live_settings,
            gemini_client=client,
        )
        if not e2e_result.ok:
            raise GeminiClientError(
                f"Live Gemini end-to-end integration failed: {e2e_result.error}"
            )
    except GeminiClientError as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "status": "live_gemini_failed",
                    "run_id": smoke_run_id,
                    "model": live_settings.gemini_model,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "total_execution_ms": round((time.perf_counter() - started) * 1000, 3),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1
    finally:
        reset_active_run_id(token)

    print(
        json.dumps(
            {
                "ok": True,
                "status": "passed",
                "run_id": smoke_run_id,
                "model": live_settings.gemini_model,
                "connectivity_ok": bool(connectivity_reply),
                "reflection_source": reflection_analysis.source,
                "reflection_confidence": reflection_analysis.confidence,
                "recommendation_source": rec_plan.source,
                "recommendation_count": len(rec_plan.recommendations),
                "safety_passed": True,
                "e2e_steps_completed": e2e_result.steps_completed,
                "feedback_influenced_ranking": e2e_result.feedback_influenced_ranking,
                "total_execution_ms": round((time.perf_counter() - started) * 1000, 3),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
