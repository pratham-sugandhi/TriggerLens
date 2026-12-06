"""Safe pre-flight environment and integration configuration validation (Phase 3.7)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field

from triggerlens.config.settings import Settings, get_settings

_GEMINI_KEY_PLACEHOLDERS = {
    "your-gemini-api-key-here",
    "your_gemini_api_key_here",
    "replace-with-gemini-api-key",
}


class PreflightCheckItem(BaseModel):
    """Status of one configuration setting without exposing credential values."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    status: Literal["ok", "missing", "invalid", "warning"]
    required: bool
    configured: bool
    summary: str = Field(min_length=1)
    action: str | None = None


class PreflightReport(BaseModel):
    """Structured, redacted pre-flight configuration validation summary."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    require_gemini: bool
    require_firebase: bool
    llm_mode: str
    storage_backend: str
    enable_historical_memory: bool
    enable_pattern_analysis: bool
    enable_recommendations: bool
    allow_mock_fallback: bool
    credentials_redacted: Literal[True] = True
    checks: list[PreflightCheckItem] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _is_valid_firebase_url(url: str | None) -> bool:
    if not url or not url.strip():
        return False
    parsed = urlparse(url.strip())
    if parsed.scheme == "https" and bool(parsed.netloc):
        return True
    emulator_host = os.environ.get("FIREBASE_DATABASE_EMULATOR_HOST", "").strip()
    return bool(emulator_host) and parsed.scheme == "http" and bool(parsed.netloc)


def _validate_service_account_file(path_value: str) -> tuple[bool, str]:
    path = Path(path_value.strip()).expanduser()
    if not path.is_file():
        return False, "Credentials file does not exist at FIREBASE_CREDENTIALS_PATH."
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, "Credentials file is unreadable or contains invalid JSON."
    if (
        not isinstance(raw, dict)
        or raw.get("type") != "service_account"
        or not raw.get("project_id")
    ):
        return False, "Credentials JSON is missing expected 'service_account' structure."
    return True, "Valid service-account JSON file detected (contents redacted)."


def validate_preflight(
    settings: Settings | None = None,
    *,
    require_gemini: bool = False,
    require_firebase: bool = False,
) -> PreflightReport:
    """Validate TriggerLens runtime configuration safely without printing secrets."""
    resolved = settings if settings is not None else get_settings()
    provider = (resolved.llm_provider or "mock").strip().lower() or "mock"
    gemini_required = require_gemini or provider == "gemini"
    firebase_required = require_firebase or resolved.storage_backend == "firebase"
    emulator_host = os.environ.get("FIREBASE_DATABASE_EMULATOR_HOST", "").strip()

    checks: list[PreflightCheckItem] = []
    errors: list[str] = []
    warnings: list[str] = []

    # 1. GEMINI_API_KEY
    raw_key = (resolved.gemini_api_key or "").strip()
    is_placeholder = raw_key.lower() in _GEMINI_KEY_PLACEHOLDERS
    has_gemini_key = bool(raw_key) and not is_placeholder
    if has_gemini_key:
        checks.append(
            PreflightCheckItem(
                name="GEMINI_API_KEY",
                status="ok",
                required=gemini_required,
                configured=True,
                summary="GEMINI_API_KEY is configured ([REDACTED]).",
            )
        )
    elif gemini_required:
        msg = (
            "GEMINI_API_KEY is missing or still set to a placeholder."
            if raw_key
            else "GEMINI_API_KEY is missing."
        )
        errors.append(f"{msg} Set a valid API key in .env or environment variables.")
        checks.append(
            PreflightCheckItem(
                name="GEMINI_API_KEY",
                status="invalid" if is_placeholder else "missing",
                required=True,
                configured=False,
                summary=msg,
                action="Set a valid GEMINI_API_KEY before running live Gemini validation.",
            )
        )
    else:
        checks.append(
            PreflightCheckItem(
                name="GEMINI_API_KEY",
                status="warning",
                required=False,
                configured=False,
                summary="GEMINI_API_KEY is not configured; deterministic mock mode remains active.",
            )
        )

    # 2. GEMINI_MODEL
    model_name = (resolved.gemini_model or "").strip()
    if model_name:
        checks.append(
            PreflightCheckItem(
                name="GEMINI_MODEL",
                status="ok",
                required=gemini_required,
                configured=True,
                summary=f"GEMINI_MODEL set to '{model_name}'.",
            )
        )
    else:
        errors.append("GEMINI_MODEL is blank.")
        checks.append(
            PreflightCheckItem(
                name="GEMINI_MODEL",
                status="invalid",
                required=gemini_required,
                configured=False,
                summary="GEMINI_MODEL is empty.",
                action="Set GEMINI_MODEL (for example 'gemini-2.5-flash').",
            )
        )

    # 3. STORAGE_BACKEND
    checks.append(
        PreflightCheckItem(
            name="STORAGE_BACKEND",
            status="ok",
            required=True,
            configured=True,
            summary=f"STORAGE_BACKEND='{resolved.storage_backend}'.",
        )
    )

    # 4. FIREBASE_DATABASE_URL
    if _is_valid_firebase_url(resolved.firebase_database_url):
        checks.append(
            PreflightCheckItem(
                name="FIREBASE_DATABASE_URL",
                status="ok",
                required=firebase_required,
                configured=True,
                summary=f"FIREBASE_DATABASE_URL set to '{resolved.firebase_database_url}'.",
            )
        )
    elif firebase_required:
        msg = "FIREBASE_DATABASE_URL is missing or invalid."
        errors.append(msg)
        checks.append(
            PreflightCheckItem(
                name="FIREBASE_DATABASE_URL",
                status="invalid",
                required=True,
                configured=False,
                summary=msg,
                action="Set FIREBASE_DATABASE_URL to your Firebase RTDB https:// URL.",
            )
        )
    else:
        checks.append(
            PreflightCheckItem(
                name="FIREBASE_DATABASE_URL",
                status="warning",
                required=False,
                configured=False,
                summary="FIREBASE_DATABASE_URL is not configured (using in-memory storage).",
            )
        )

    # 5. FIREBASE_CREDENTIALS_PATH
    creds_path = (resolved.firebase_credentials_path or "").strip()
    if creds_path:
        valid_file, file_msg = _validate_service_account_file(creds_path)
        if valid_file:
            checks.append(
                PreflightCheckItem(
                    name="FIREBASE_CREDENTIALS_PATH",
                    status="ok",
                    required=firebase_required,
                    configured=True,
                    summary=file_msg,
                )
            )
        else:
            if firebase_required:
                errors.append(file_msg)
            else:
                warnings.append(file_msg)
            checks.append(
                PreflightCheckItem(
                    name="FIREBASE_CREDENTIALS_PATH",
                    status="invalid",
                    required=firebase_required,
                    configured=False,
                    summary=file_msg,
                    action="Provide a valid local Firebase service-account JSON file path.",
                )
            )
    elif emulator_host:
        checks.append(
            PreflightCheckItem(
                name="FIREBASE_CREDENTIALS_PATH",
                status="ok",
                required=firebase_required,
                configured=True,
                summary=f"Using FIREBASE_DATABASE_EMULATOR_HOST='{emulator_host}'.",
            )
        )
    elif firebase_required:
        msg = "FIREBASE_CREDENTIALS_PATH is missing while Firebase validation/backend is requested."
        errors.append(msg)
        checks.append(
            PreflightCheckItem(
                name="FIREBASE_CREDENTIALS_PATH",
                status="missing",
                required=True,
                configured=False,
                summary=msg,
                action=(
                    "Set FIREBASE_CREDENTIALS_PATH to a local service-account JSON path or set "
                    "FIREBASE_DATABASE_EMULATOR_HOST for emulator runs."
                ),
            )
        )
    else:
        checks.append(
            PreflightCheckItem(
                name="FIREBASE_CREDENTIALS_PATH",
                status="warning",
                required=False,
                configured=False,
                summary="FIREBASE_CREDENTIALS_PATH is unset; in-memory storage remains active.",
            )
        )

    # 6. Feature flags & live fallback safety guard
    if require_gemini and resolved.allow_mock_fallback:
        msg = (
            "ALLOW_MOCK_FALLBACK=true is incompatible with strict live Gemini validation; "
            "live validation enforces allow_mock_fallback=False."
        )
        warnings.append(msg)

    for flag_name, flag_val in (
        ("ENABLE_HISTORICAL_MEMORY", resolved.enable_historical_memory),
        ("ENABLE_RECOMMENDATIONS", resolved.enable_recommendations),
        ("ENABLE_PATTERN_ANALYSIS", resolved.enable_pattern_analysis),
    ):
        checks.append(
            PreflightCheckItem(
                name=flag_name,
                status="ok",
                required=False,
                configured=True,
                summary=f"{flag_name}={str(flag_val).lower()}.",
            )
        )

    return PreflightReport(
        ok=len(errors) == 0,
        require_gemini=require_gemini,
        require_firebase=require_firebase,
        llm_mode=provider,
        storage_backend=resolved.storage_backend,
        enable_historical_memory=resolved.enable_historical_memory,
        enable_pattern_analysis=resolved.enable_pattern_analysis,
        enable_recommendations=resolved.enable_recommendations,
        allow_mock_fallback=resolved.allow_mock_fallback,
        checks=checks,
        errors=errors,
        warnings=warnings,
    )
