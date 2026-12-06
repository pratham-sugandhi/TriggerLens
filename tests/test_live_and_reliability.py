"""Tests for Phase 3.7 pre-flight validation, reliability, cleanup, and integration."""

import copy
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx as httpx2
import pytest
from firebase_admin import exceptions as firebase_exceptions
from google.genai import errors as genai_errors

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.config.preflight import validate_preflight
from triggerlens.config.settings import Settings
from triggerlens.schemas.storage import CheckInRecord, UserProfile
from triggerlens.services.gemini_client import (
    GeminiAuthenticationError,
    GeminiClient,
    GeminiInvalidResponseError,
    GeminiRateLimitError,
    GeminiTimeoutError,
)
from triggerlens.services.integration_validation import run_end_to_end_integration
from triggerlens.storage import (
    FirebaseCheckInRepository,
    FirebaseRealtimeDatabase,
    FirebaseRecommendationRepository,
    FirebaseUserProfileRepository,
    StorageConnectionError,
)


def test_preflight_detects_missing_and_invalid_configuration(tmp_path: Path) -> None:
    missing_gemini = Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_api_key="your-gemini-api-key-here",
    )
    report_g = validate_preflight(missing_gemini, require_gemini=True)
    assert report_g.ok is False
    assert report_g.credentials_redacted is True
    assert any("GEMINI_API_KEY" in err for err in report_g.errors)
    assert "your-gemini-api-key-here" not in json.dumps(report_g.model_dump())

    missing_fb = Settings(
        _env_file=None,
        storage_backend="firebase",
        firebase_credentials_path=None,
    )
    report_fb = validate_preflight(missing_fb, require_firebase=True)
    assert report_fb.ok is False
    assert any("FIREBASE_CREDENTIALS_PATH" in err for err in report_fb.errors)

    bad_path_settings = Settings(
        _env_file=None,
        storage_backend="firebase",
        firebase_credentials_path=str(tmp_path / "missing.json"),
    )
    report_bad_path = validate_preflight(bad_path_settings, require_firebase=True)
    assert report_bad_path.ok is False
    assert any("does not exist" in err for err in report_bad_path.errors)

    malformed_creds = tmp_path / "bad_sa.json"
    malformed_creds.write_text(json.dumps({"not": "service_account"}), encoding="utf-8")
    report_bad_json = validate_preflight(
        Settings(
            _env_file=None,
            storage_backend="firebase",
            firebase_credentials_path=str(malformed_creds),
        ),
        require_firebase=True,
    )
    assert report_bad_json.ok is False
    assert any("service_account" in err for err in report_bad_json.errors)

    valid_creds = tmp_path / "valid_sa.json"
    valid_creds.write_text(
        json.dumps(
            {
                "type": "service_account",
                "project_id": "demo-project",
                "private_key": "SECRET_KEY_MATERIAL",
            }
        ),
        encoding="utf-8",
    )
    ok_report = validate_preflight(
        Settings(
            _env_file=None,
            gemini_api_key="AIzaDummyValidKeyForPreflightCheckOnly123456",
            storage_backend="firebase",
            firebase_credentials_path=str(valid_creds),
        ),
        require_gemini=True,
        require_firebase=True,
    )
    assert ok_report.ok is True
    dumped = json.dumps(ok_report.model_dump())
    assert "SECRET_KEY_MATERIAL" not in dumped
    assert "AIzaDummyValidKey" not in dumped


def test_gemini_retries_bounded_on_transient_errors_and_no_retry_on_auth_or_input(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    secret_key = "AIzaSecretUnitTestKey9876543210abcd"

    # 1. Auth error (401): NEVER retried, secret redacted.
    auth_sdk = MagicMock()
    auth_sdk.models.generate_content.side_effect = genai_errors.APIError(
        401,
        {"error": {"code": 401, "status": "UNAUTHENTICATED", "message": f"Bad {secret_key}"}},
    )
    auth_client = GeminiClient(
        settings=Settings(
            _env_file=None,
            gemini_api_key=secret_key,
            gemini_max_retries=3,
            gemini_retry_backoff_seconds=0.0,
        ),
        sdk_client=auth_sdk,
    )
    with pytest.raises(GeminiAuthenticationError) as exc_info:
        auth_client.generate_text("hello")
    assert auth_sdk.models.generate_content.call_count == 1
    assert secret_key not in str(exc_info.value)
    assert secret_key not in caplog.text

    # 2. Blank input: NEVER calls SDK or retries.
    with pytest.raises(ValueError, match="empty"):
        auth_client.generate_text("   ")
    assert auth_sdk.models.generate_content.call_count == 1

    # 3. Transient rate limit (429): retries boundedly then succeeds.
    rate_sdk = MagicMock()
    rate_sdk.models.generate_content.side_effect = [
        genai_errors.ClientError(
            429,
            {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Rate limit"}},
        ),
        SimpleNamespace(text="OK"),
    ]
    rate_client = GeminiClient(
        settings=Settings(
            _env_file=None,
            gemini_api_key=secret_key,
            gemini_max_retries=2,
            gemini_retry_backoff_seconds=0.0,
        ),
        sdk_client=rate_sdk,
    )
    assert rate_client.generate_text("Reply OK") == "OK"
    assert rate_sdk.models.generate_content.call_count == 2

    # Exhausted rate limits raise GeminiRateLimitError after max_retries + 1 attempts.
    exhaust_sdk = MagicMock()
    exhaust_sdk.models.generate_content.side_effect = genai_errors.ClientError(
        429,
        {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota hit"}},
    )
    exhaust_client = GeminiClient(
        settings=Settings(
            _env_file=None,
            gemini_api_key=secret_key,
            gemini_max_retries=2,
            gemini_retry_backoff_seconds=0.0,
        ),
        sdk_client=exhaust_sdk,
    )
    with pytest.raises(GeminiRateLimitError):
        exhaust_client.generate_text("hello")
    assert exhaust_sdk.models.generate_content.call_count == 3

    # 4. Timeout respects bounded retry limit (max_retries=1 -> 2 attempts).
    timeout_sdk = MagicMock()
    timeout_sdk.models.generate_content.side_effect = httpx2.ReadTimeout("timed out")
    timeout_client = GeminiClient(
        settings=Settings(
            _env_file=None,
            gemini_api_key=secret_key,
            gemini_max_retries=1,
            gemini_retry_backoff_seconds=0.0,
        ),
        sdk_client=timeout_sdk,
    )
    with pytest.raises(GeminiTimeoutError):
        timeout_client.generate_text("hello")
    assert timeout_sdk.models.generate_content.call_count == 2

    # 5. Malformed structured response fails immediately without retries.
    malformed_sdk = MagicMock()
    malformed_sdk.models.generate_content.return_value = SimpleNamespace(
        parsed=None,
        text="{not valid json",
    )
    malformed_client = GeminiClient(
        settings=Settings(
            _env_file=None,
            gemini_api_key=secret_key,
            gemini_max_retries=2,
            gemini_retry_backoff_seconds=0.0,
        ),
        sdk_client=malformed_sdk,
    )
    from triggerlens.schemas.analysis import GeminiReflectionOutput

    with pytest.raises(GeminiInvalidResponseError):
        malformed_client.generate_structured(
            prompt="Analyze",
            response_schema=GeminiReflectionOutput,
        )
    assert malformed_sdk.models.generate_content.call_count == 1


def test_orchestrator_correlates_run_id_and_redacts_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    secret_key = "AIzaSecretCorrelationKey987654321"
    private_reflection = "PRIVATE_SENSITIVE_REFLECTION_DO_NOT_LOG"
    sdk_client = MagicMock()
    sdk_client.models.generate_content.side_effect = genai_errors.ServerError(
        503,
        {"error": {"code": 503, "status": "UNAVAILABLE", "message": f"Down ({secret_key})"}},
    )
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_api_key=secret_key,
        allow_mock_fallback=False,
        gemini_max_retries=0,
    )
    client = GeminiClient(settings=settings, sdk_client=sdk_client)
    res = TriggerLensOrchestrator(settings=settings, gemini_client=client).run(
        {"reflection": private_reflection, "stress_level": 7},
        run_id="corr-run-777",
    )
    assert res.status == "analysis_failed"
    assert res.stored is False
    assert "corr-run-777" in caplog.text
    assert secret_key not in caplog.text
    assert private_reflection not in caplog.text


def test_firebase_connection_failure_duplicates_user_isolation_and_cleanup() -> None:
    class _FakeQuery:
        def __init__(self, snapshot: Any) -> None:
            self._snapshot = snapshot

        def start_at(self, value: Any) -> "_FakeQuery":
            del value
            return self

        def end_at(self, value: Any) -> "_FakeQuery":
            del value
            return self

        def limit_to_last(self, limit: int) -> "_FakeQuery":
            del limit
            return self

        def get(self) -> Any:
            return copy.deepcopy(self._snapshot)

    class _FakeRef:
        def __init__(self, root: dict[str, Any], parts: list[str], *, fail_delete: bool = False):
            self._root = root
            self._parts = parts
            self._fail_delete = fail_delete

        def child(self, path: str) -> "_FakeRef":
            extra = [p for p in path.split("/") if p]
            return _FakeRef(self._root, [*self._parts, *extra], fail_delete=self._fail_delete)

        def _get_raw(self) -> Any:
            cur: Any = self._root
            for part in self._parts:
                if not isinstance(cur, dict) or part not in cur:
                    return None
                cur = cur[part]
            return copy.deepcopy(cur)

        def get(self) -> Any:
            return self._get_raw()

        def set(self, value: Any) -> None:
            cur = self._root
            for part in self._parts[:-1]:
                cur = cur.setdefault(part, {})
            cur[self._parts[-1]] = copy.deepcopy(value)

        def delete(self) -> None:
            if self._fail_delete:
                raise firebase_exceptions.UnavailableError("Delete failed")
            cur: Any = self._root
            for part in self._parts[:-1]:
                if not isinstance(cur, dict) or part not in cur:
                    return
                cur = cur[part]
            if isinstance(cur, dict):
                cur.pop(self._parts[-1], None)

        def transaction(self, fn):
            result = fn(self._get_raw())
            self.set(result)
            return copy.deepcopy(result)

        def order_by_child(self, key: str) -> _FakeQuery:
            del key
            return _FakeQuery(self._get_raw())

    # 1. Connection failure propagates cleanly as StorageConnectionError.
    broken_ref = MagicMock()
    broken_ref.child.return_value.get.side_effect = firebase_exceptions.UnavailableError("offline")
    broken_repo = FirebaseCheckInRepository(FirebaseRealtimeDatabase(root_reference=broken_ref))
    with pytest.raises(StorageConnectionError):
        broken_repo.get_by_id(user_id="user-1", checkin_id="chk-1")

    # 2. Cleanup deletes ONLY test user node while keeping unrelated user data intact, and
    # duplicate handling works cleanly.
    root_data: dict[str, Any] = {
        "users": {"real-user-keep": {"profile": {"user_id": "real-user-keep"}}}
    }
    fake_db = FirebaseRealtimeDatabase(root_reference=_FakeRef(root_data, []))
    chk_repo = FirebaseCheckInRepository(fake_db)
    prof_repo = FirebaseUserProfileRepository(fake_db)
    rec_repo = FirebaseRecommendationRepository(fake_db)

    e2e = run_end_to_end_integration(
        use_live_gemini=False,
        use_live_firebase=False,
        profile_repository=prof_repo,
        checkin_repository=chk_repo,
        recommendation_repository=rec_repo,
    )
    assert e2e.ok is True
    assert e2e.user_id is not None
    assert len(e2e.steps_completed) == 10
    assert chk_repo.count_by_user(user_id=e2e.user_id) == 4
    # Duplicate save of existing record by run_id does not increase count.
    existing = chk_repo.list_by_user(user_id=e2e.user_id)[0]
    assert isinstance(existing, CheckInRecord)
    chk_repo.save_record(existing)
    assert chk_repo.count_by_user(user_id=e2e.user_id) == 4

    # Deleting synthetic namespace never touches unrelated real-user-keep.
    fake_db.reference(f"users/{e2e.user_id}").delete()
    assert f"{e2e.user_id}" not in root_data["users"]
    assert "real-user-keep" in root_data["users"]

    # Real Firebase profile repository confirms user isolation.
    prof_repo.upsert(UserProfile(user_id="other-user-only"))
    assert prof_repo.get(user_id=e2e.user_id) is None


def test_offline_10_step_integration_regression() -> None:
    result = run_end_to_end_integration(use_live_gemini=False, use_live_firebase=False)
    assert result.mode == "offline_mock"
    assert result.executed is True
    assert result.ok is True
    assert len(result.steps_completed) == 10
    assert result.pattern_analyzed is True
    assert result.feedback_influenced_ranking is True


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_GEMINI_TESTS") != "1"
    or not os.environ.get("GEMINI_API_KEY"),
    reason=(
        "Opt-in live Gemini integration test requires RUN_LIVE_GEMINI_TESTS=1 "
        "and GEMINI_API_KEY."
    ),
)
def test_optional_live_gemini_end_to_end() -> None:
    res = run_end_to_end_integration(use_live_gemini=True, use_live_firebase=False)
    assert res.executed is True
    assert res.ok is True


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_FIREBASE_TESTS") != "1"
    or not os.environ.get("FIREBASE_CREDENTIALS_PATH"),
    reason=(
        "Opt-in live Firebase integration test requires RUN_LIVE_FIREBASE_TESTS=1 "
        "and FIREBASE_CREDENTIALS_PATH."
    ),
)
def test_optional_live_firebase_end_to_end() -> None:
    res = run_end_to_end_integration(
        use_live_gemini=False,
        use_live_firebase=True,
        cleanup_firebase=True,
    )
    assert res.executed is True
    assert res.ok is True
    assert res.cleaned_up is True


def test_sanitize_gemini_response_schema_strips_additional_properties() -> None:
    from google import genai
    from pydantic import ValidationError

    from triggerlens.schemas.analysis import GeminiReflectionOutput
    from triggerlens.services.gemini_client import _sanitize_gemini_response_schema

    dummy_client = genai.Client(api_key="dummy-test-key-not-sent-over-network")
    sanitized = _sanitize_gemini_response_schema(dummy_client, GeminiReflectionOutput)

    serialized = str(sanitized)
    assert "additional_properties" not in serialized
    assert "additionalProperties" not in serialized
    assert "properties" in sanitized

    with pytest.raises(ValidationError):
        GeminiReflectionOutput.model_validate_json('{"unexpected_extra_key": 1}')
