"""Interactive terminal interface for running daily TriggerLens check-ins.

Reuses the existing `TriggerLensOrchestrator`, repository factory, pre-flight
configuration checks, safety validation, and Pydantic result schemas without
duplicating the pipeline or introducing any separate model logic.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Ensure `python scripts/interactive_predict.py` works from project root even if the
# package is not installed editable in the active Python environment.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from triggerlens.agents.orchestrator import TriggerLensOrchestrator  # noqa: E402
from triggerlens.config.preflight import validate_preflight  # noqa: E402
from triggerlens.config.settings import Settings  # noqa: E402
from triggerlens.schemas.analysis import DISCLAIMER, ReflectionAnalysis  # noqa: E402
from triggerlens.schemas.checkin import REFLECTION_MAX_LENGTH, WorkloadLevel  # noqa: E402
from triggerlens.schemas.patterns import PatternAnalysisResult  # noqa: E402
from triggerlens.schemas.recommendations import RecommendationPlan  # noqa: E402
from triggerlens.schemas.results import OrchestratorResult  # noqa: E402
from triggerlens.schemas.storage import validate_identifier  # noqa: E402
from triggerlens.storage.errors import StorageError  # noqa: E402
from triggerlens.storage.factory import StorageBundle, create_storage_repositories  # noqa: E402

_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_-]{16,}")
_DEFAULT_INTERACTIVE_USER_ID = "interactive-user"
_WORKLOAD_ALIASES: dict[str, WorkloadLevel] = {
    "low": "low",
    "l": "low",
    "moderate": "moderate",
    "m": "moderate",
    "high": "high",
    "h": "high",
}


def sanitize_terminal_text(text: str, settings: Settings | None = None) -> str:
    """Redact API keys and local credential paths before printing to terminal."""
    redacted = _API_KEY_PATTERN.sub("[REDACTED]", text)
    if settings is not None:
        if settings.gemini_api_key and settings.gemini_api_key.strip():
            redacted = redacted.replace(settings.gemini_api_key.strip(), "[REDACTED]")
        if settings.firebase_credentials_path and settings.firebase_credentials_path.strip():
            redacted = redacted.replace(
                settings.firebase_credentials_path.strip(),
                "[REDACTED_CREDENTIALS_PATH]",
            )
    return redacted


def resolve_runtime_configuration(
    base_settings: Settings,
    *,
    force_live_gemini: bool = False,
    enable_full_pipeline: bool = False,
    model_override: str | None = None,
    output_fn: Callable[[str], None] = print,
) -> tuple[Settings, StorageBundle] | None:
    """Resolve safe settings and storage backend without leaking secrets.

    - Uses Firebase ONLY when `STORAGE_BACKEND=firebase` and valid config exists;
      otherwise falls back cleanly to in-memory storage.
    - Never silently falls back from Gemini to mock mode when Gemini is enabled
      or explicitly requested with `force_live_gemini=True`.
    """
    updates: dict[str, Any] = {}
    if force_live_gemini:
        updates["llm_provider"] = "gemini"
        updates["allow_mock_fallback"] = False
    if enable_full_pipeline:
        updates["enable_historical_memory"] = True
        updates["enable_pattern_analysis"] = True
        updates["enable_recommendations"] = True
    if model_override is not None and model_override.strip():
        updates["gemini_model"] = model_override.strip()

    effective = base_settings.model_copy(update=updates) if updates else base_settings

    # Check Gemini preflight whenever Gemini is active or explicitly requested.
    provider = (effective.llm_provider or "mock").strip().lower() or "mock"
    if provider == "gemini":
        gemini_preflight = validate_preflight(effective, require_gemini=True)
        if not gemini_preflight.ok:
            output_fn("")
            output_fn("[Error] Live Gemini mode is enabled/requested, but configuration failed:")
            for err in gemini_preflight.errors:
                output_fn(f"  - {sanitize_terminal_text(err, effective)}")
            for check in gemini_preflight.checks:
                if check.required and check.status != "ok" and check.action:
                    output_fn(f"  Action ({check.name}): {check.action}")
            output_fn("  Refusing silent fallback to mock mode.")
            return None

    # Requirement 7: Use Firebase only when STORAGE_BACKEND=firebase and valid config exists.
    if effective.storage_backend == "firebase":
        firebase_preflight = validate_preflight(effective, require_firebase=True)
        if firebase_preflight.ok:
            try:
                bundle = create_storage_repositories(effective)
                return effective, bundle
            except StorageError as exc:
                safe_msg = sanitize_terminal_text(str(exc), effective)
                output_fn(
                    "[Warning] Firebase initialization failed "
                    f"({safe_msg}); using in-memory storage instead."
                )
        else:
            reasons = "; ".join(
                sanitize_terminal_text(err, effective) for err in firebase_preflight.errors
            )
            output_fn(
                "[Warning] STORAGE_BACKEND=firebase is set, but valid Firebase configuration "
                f"is missing ({reasons}). Using in-memory storage instead."
            )
        effective = effective.model_copy(update={"storage_backend": "memory"})

    bundle = create_storage_repositories(effective)
    return effective, bundle


def _prompt_required_reflection(
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> str:
    while True:
        raw = input_fn("\n1) Daily reflection text (required): ")
        cleaned = raw.strip()
        if not cleaned:
            output_fn("   Reflection text cannot be empty. Please enter a brief reflection.")
            continue
        if len(cleaned) > REFLECTION_MAX_LENGTH:
            output_fn(
                f"   Reflection text is too long ({len(cleaned)} chars; "
                f"max {REFLECTION_MAX_LENGTH}). Please shorten it."
            )
            continue
        return cleaned


def _prompt_required_stress_level(
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> int:
    while True:
        raw = input_fn("2) Stress level (1-10, required): ").strip()
        if not raw:
            output_fn("   Stress level is required. Enter a whole number from 1 to 10.")
            continue
        try:
            value = int(raw)
        except ValueError:
            output_fn("   Invalid stress level. Enter a whole number from 1 to 10.")
            continue
        if value < 1 or value > 10:
            output_fn("   Stress level must be between 1 and 10.")
            continue
        return value


def _prompt_optional_hours(
    prompt_label: str,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> float | None:
    while True:
        raw = input_fn(f"{prompt_label} (hours 0-24, Enter to skip): ").strip()
        if not raw:
            return None
        try:
            value = float(raw)
        except ValueError:
            output_fn("   Please enter a valid number between 0 and 24, or press Enter to skip.")
            continue
        if not math.isfinite(value) or value < 0 or value > 24:
            output_fn("   Hours must be between 0 and 24.")
            continue
        return value


def _prompt_optional_timing(
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> str | None:
    while True:
        raw = input_fn(
            "5) Screen usage timing (optional, e.g. 'late night before sleep', Enter to skip): "
        ).strip()
        if not raw:
            return None
        if len(raw) > 200:
            output_fn("   Screen usage timing must be 200 characters or fewer.")
            continue
        return raw


def _prompt_optional_workload(
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> WorkloadLevel | None:
    while True:
        raw = (
            input_fn("6) Workload (optional: low / moderate / high, Enter to skip): ")
            .strip()
            .lower()
        )
        if not raw:
            return None
        mapped = _WORKLOAD_ALIASES.get(raw)
        if mapped is None:
            output_fn("   Please enter 'low', 'moderate', or 'high', or press Enter to skip.")
            continue
        return mapped


def collect_checkin_input(
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Prompt the user for one check-in and build a raw input payload for the orchestrator."""
    reflection = _prompt_required_reflection(input_fn, output_fn)
    stress_level = _prompt_required_stress_level(input_fn, output_fn)
    sleep_hours = _prompt_optional_hours("3) Sleep duration", input_fn, output_fn)
    screen_time_hours = _prompt_optional_hours("4) Screen usage duration", input_fn, output_fn)
    screen_usage_timing = _prompt_optional_timing(input_fn, output_fn)
    workload = _prompt_optional_workload(input_fn, output_fn)

    lifestyle: dict[str, Any] = {}
    if sleep_hours is not None:
        lifestyle["sleep_hours"] = sleep_hours
    if screen_time_hours is not None:
        lifestyle["screen_time_hours"] = screen_time_hours
    if screen_usage_timing is not None:
        lifestyle["screen_usage_timing"] = screen_usage_timing
    if workload is not None:
        lifestyle["workload"] = workload

    payload: dict[str, Any] = {
        "reflection": reflection,
        "stress_level": stress_level,
    }
    if lifestyle:
        payload["lifestyle"] = lifestyle
    return payload


def _format_list(items: list[str], empty_label: str = "None") -> str:
    if not items:
        return f"  - {empty_label}"
    return "\n".join(f"  - {item}" for item in items)


def _format_provider_label(result: OrchestratorResult, settings: Settings) -> str:
    source = result.analysis_source
    if source == "gemini":
        label = f"Gemini (model={settings.gemini_model})"
    elif source == "deterministic_mock":
        label = "Mock (deterministic_mock)"
    else:
        configured = (settings.llm_provider or "mock").strip().lower() or "mock"
        label = f"Configured={configured} (not completed)"
    if result.fallback_used:
        label += " [fallback_used=True]"
    return label


def format_result_summary(
    result: OrchestratorResult,
    settings: Settings,
    *,
    effective_backend: str,
) -> str:
    """Format an `OrchestratorResult` cleanly into Sections A, B, C, and D."""
    lines: list[str] = []
    lines.append("\n" + "=" * 72)
    lines.append(f"TriggerLens Analysis Results (status={result.status})")
    lines.append("=" * 72)

    if result.status != "complete":
        lines.append("\n[Pipeline Notice]")
        if result.error_metadata is not None:
            safe_err = sanitize_terminal_text(result.error_metadata.message, settings)
            lines.append(
                f"  Failed stage: {result.error_metadata.failed_node} "
                f"({result.error_metadata.error_type}): {safe_err}"
            )
        if result.validation_errors:
            lines.append("  Input validation errors:")
            lines.append(_format_list(result.validation_errors))
        if result.analysis_error:
            lines.append(
                "  Analysis error: "
                + sanitize_terminal_text(result.analysis_error, settings)
            )
        if result.output_errors:
            lines.append("  Safety/output validation errors:")
            lines.append(_format_list(result.output_errors))
        if result.recommendation_error:
            lines.append(
                "  Recommendation error: "
                + sanitize_terminal_text(result.recommendation_error, settings)
            )
        if result.recommendation_errors:
            lines.append("  Recommendation safety validation errors:")
            lines.append(_format_list(result.recommendation_errors))

    # A. Reflection Analysis
    lines.append("\nA. Reflection Analysis")
    lines.append("-" * 72)
    analysis: ReflectionAnalysis | None = result.analysis
    if analysis is not None:
        lines.append("Reported emotional indicators:")
        lines.append(_format_list(analysis.emotional_indicators, "None identified"))
        lines.append("Possible stress factors:")
        lines.append(_format_list(analysis.possible_stress_factors, "None identified"))
        lines.append("Supporting evidence:")
        lines.append(_format_list(analysis.evidence, "None recorded"))
        conf_line = f"Confidence: {analysis.confidence}"
        if analysis.confidence_rationale:
            conf_line += f" ({analysis.confidence_rationale})"
        lines.append(conf_line)
        lines.append("Missing information:")
        lines.append(_format_list(analysis.missing_information, "None"))
        if analysis.contradictory_signals:
            lines.append("Contradictory signals:")
            lines.append(_format_list(analysis.contradictory_signals))
        lines.append(f"Note: {analysis.disclaimer}")
    else:
        lines.append("  Unavailable (reflection analysis did not pass validation or failed).")

    # B. Pattern Analysis
    lines.append("\nB. Pattern Analysis")
    lines.append("-" * 72)
    pattern: PatternAnalysisResult | None = result.pattern_analysis
    if pattern is not None:
        lines.append(f"History classification: {pattern.history_status}")
        if pattern.patterns:
            lines.append("Detected historical patterns:")
            for item in pattern.patterns:
                lines.append(
                    f"  * {item.factor_label} [confidence={item.confidence}, "
                    f"evidence={item.supporting_observation_count}/"
                    f"{item.total_evaluated_observations}]"
                )
                lines.append(f"    Explanation: {item.explanation}")
                if item.limitations:
                    lines.append("    Limitations: " + "; ".join(item.limitations))
        else:
            lines.append("Detected historical patterns:")
            lines.append("  - None (no recurring historical patterns established)")

        lines.append(f"Trend direction: {pattern.trend.direction}")
        lines.append(f"  Trend details: {pattern.trend.explanation}")
        lines.append(
            "Evidence count: "
            f"{pattern.total_checkins_analyzed} check-in(s) analyzed; "
            f"{pattern.trend.observation_count} stress rating observation(s); "
            f"{pattern.confidence.supporting_count} supporting / "
            f"{pattern.confidence.contradictory_count} contradictory"
        )
        lines.append(
            f"Confidence: {pattern.confidence.level} ({pattern.confidence.rationale})"
        )
        warnings: list[str] = []
        if pattern.insufficient_evidence:
            warnings.append(pattern.note)
        warnings.extend(pattern.limitations)
        warnings.extend(pattern.trend.limitations)
        # Preserve order while deduplicating identical warning strings.
        deduped_warnings = list(dict.fromkeys(warnings))
        lines.append("Insufficient-history / analysis warnings:")
        lines.append(_format_list(deduped_warnings, "None"))
    else:
        if not settings.enable_pattern_analysis:
            lines.append(
                "  Pattern analysis is disabled in current settings "
                "(set ENABLE_PATTERN_ANALYSIS=true and ENABLE_HISTORICAL_MEMORY=true, "
                "or run with --full)."
            )
        else:
            lines.append("  Pattern analysis was not executed for this run.")
        if result.history_metadata is not None:
            lines.append(
                f"  Prior check-in history count: {result.history_metadata.total_checkins} "
                f"({result.history_metadata.history_state}) - no historical patterns claimed."
            )

    # C. Personalized Recommendations
    lines.append("\nC. Personalized Recommendations")
    lines.append("-" * 72)
    plan: RecommendationPlan | None = result.recommendation_plan
    if plan is not None:
        if plan.professional_support_guidance:
            lines.append(f"Support notice: {plan.professional_support_guidance}")
        if plan.recommendations:
            lines.append("Suggested activities:")
            for idx, rec in enumerate(plan.recommendations, start=1):
                lines.append(f"  {idx}. {rec.title} [{rec.category}]")
                lines.append(f"     Description: {rec.description}")
                lines.append(f"     Why recommended: {rec.reason}")
                lines.append(
                    "     Supporting evidence: " + "; ".join(rec.supporting_evidence)
                )
                lines.append(f"     Duration & frequency: {rec.duration_or_frequency}")
                limitations_text = (
                    rec.limitation_note
                    if rec.limitation_note
                    else (
                        "General awareness suggestion based on limited evidence; "
                        "not medical guidance."
                        if plan.based_on_insufficient_evidence
                        else "Personal reflection suggestion; adjust or skip if unhelpful."
                    )
                )
                lines.append(f"     Limitations: {limitations_text}")
        else:
            lines.append("Suggested activities:")
            lines.append("  - None generated for this reflection.")
        if plan.clarifying_questions:
            lines.append("Clarifying questions:")
            lines.append(_format_list(plan.clarifying_questions))
        lines.append(f"Summary: {plan.personalization_summary}")
        lines.append(
            "Plan limitations: "
            f"based_on_insufficient_evidence={plan.based_on_insufficient_evidence}; "
            f"{plan.disclaimer}"
        )
    else:
        if not settings.enable_recommendations:
            lines.append(
                "  Recommendations are disabled in current settings "
                "(set ENABLE_RECOMMENDATIONS=true or run with --full)."
            )
        else:
            lines.append("  Recommendations were not generated (blocked or failed upstream).")

    # D. Execution Information
    lines.append("\nD. Execution Information")
    lines.append("-" * 72)
    lines.append(f"Provider used: {_format_provider_label(result, settings)}")
    lines.append(f"Run ID: {result.run_id or 'unavailable'}")
    duration_text = (
        f"{result.total_execution_ms:.3f} ms"
        if result.total_execution_ms is not None
        else "unavailable"
    )
    lines.append(f"Execution duration: {duration_text}")
    backend_label = result.storage_backend or effective_backend
    storage_line = f"Storage status: stored={result.stored} (backend={backend_label}"
    if result.checkin_id:
        storage_line += f", checkin_id={result.checkin_id}"
    storage_line += ")"
    lines.append(storage_line)
    if result.storage_error:
        lines.append(
            f"Storage error: {sanitize_terminal_text(result.storage_error, settings)}"
        )
    lines.append("=" * 72)
    return "\n".join(lines)


def _prompt_continue_loop(
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> bool:
    while True:
        choice = (
            input_fn(
                "\nNext step: [1] Enter another reflection  [2] Exit application: "
            )
            .strip()
            .lower()
        )
        if choice in {"1", "another", "y", "yes", "continue"}:
            return True
        if choice in {"2", "exit", "quit", "q", "n", "no"}:
            return False
        output_fn("   Please enter 1 to enter another reflection, or 2 to exit.")


def run_interactive_session(
    *,
    settings: Settings,
    user_id: str = _DEFAULT_INTERACTIVE_USER_ID,
    force_live_gemini: bool = False,
    enable_full_pipeline: bool = False,
    model_override: str | None = None,
    orchestrator_factory: Callable[..., TriggerLensOrchestrator] = TriggerLensOrchestrator,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Run the interactive terminal loop reusing `TriggerLensOrchestrator`."""
    try:
        validated_user_id = validate_identifier(user_id, "user_id")
    except ValueError as exc:
        output_fn(f"[Error] Invalid user_id: {exc}")
        return 1

    resolved = resolve_runtime_configuration(
        settings,
        force_live_gemini=force_live_gemini,
        enable_full_pipeline=enable_full_pipeline,
        model_override=model_override,
        output_fn=output_fn,
    )
    if resolved is None:
        return 1
    effective_settings, bundle = resolved

    try:
        orchestrator = orchestrator_factory(
            settings=effective_settings,
            store=bundle.checkin_store,
            profile_repository=bundle.profile_repository,
            recommendation_repository=bundle.recommendation_repository,
        )
    except Exception as exc:  # pragma: no cover - defensive startup guard
        safe_msg = sanitize_terminal_text(str(exc), effective_settings)
        output_fn(f"[Error] Failed to initialize TriggerLens orchestrator: {safe_msg}")
        return 1

    provider_mode = (effective_settings.llm_provider or "mock").strip().lower() or "mock"
    provider_banner = (
        f"gemini (model={effective_settings.gemini_model})"
        if provider_mode == "gemini"
        else "deterministic_mock"
    )
    output_fn("\n" + "=" * 72)
    output_fn("TriggerLens Interactive Stress-Awareness Companion")
    output_fn("=" * 72)
    output_fn(f"Disclaimer: {DISCLAIMER}")
    output_fn(
        f"User ID: {validated_user_id} | Provider: {provider_banner} | "
        f"Storage: {bundle.backend}"
    )
    output_fn(
        "Features: "
        f"memory={effective_settings.enable_historical_memory}, "
        f"patterns={effective_settings.enable_pattern_analysis}, "
        f"recommendations={effective_settings.enable_recommendations}"
    )

    try:
        while True:
            raw_input = collect_checkin_input(input_fn=input_fn, output_fn=output_fn)
            try:
                result = orchestrator.run(raw_input, user_id=validated_user_id)
            except Exception as exc:
                safe_err = sanitize_terminal_text(str(exc), effective_settings)
                output_fn(
                    f"\n[Error] Unable to complete check-in ({type(exc).__name__}): {safe_err}"
                )
            else:
                output_fn(
                    format_result_summary(
                        result,
                        effective_settings,
                        effective_backend=bundle.backend,
                    )
                )

            if not _prompt_continue_loop(input_fn, output_fn):
                output_fn("Exiting TriggerLens. Take care.")
                break
    except (KeyboardInterrupt, EOFError):
        output_fn("\nSession interrupted. Exiting TriggerLens.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Interactive terminal check-in interface for TriggerLens."
    )
    parser.add_argument(
        "--user-id",
        default=_DEFAULT_INTERACTIVE_USER_ID,
        help="User identifier for scoped storage & history (default: interactive-user).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Require live Gemini API calls (sets LLM_PROVIDER=gemini, allow_mock_fallback=False).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Enable historical memory, pattern analysis, and recommendations for this session.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional Gemini model override for this session (e.g. gemini-3.5-flash).",
    )
    args = parser.parse_args(argv)

    load_dotenv()
    settings = Settings()
    return run_interactive_session(
        settings=settings,
        user_id=args.user_id,
        force_live_gemini=args.live,
        enable_full_pipeline=args.full,
        model_override=args.model,
    )


if __name__ == "__main__":
    raise SystemExit(main())
