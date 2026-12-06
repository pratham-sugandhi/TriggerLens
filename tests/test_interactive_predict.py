"""Tests for the interactive terminal prediction interface (`scripts/interactive_predict.py`)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import httpx2
import pytest
from google.genai import errors as genai_errors

# Ensure scripts directory is importable for testing CLI helpers directly.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _PROJECT_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import interactive_predict  # noqa: E402
from triggerlens.agents.orchestrator import TriggerLensOrchestrator  # noqa: E402
from triggerlens.config.settings import Settings  # noqa: E402
from triggerlens.storage.errors import StorageConnectionError  # noqa: E402


def _make_io_pair(responses: list[str]):
    iterator = iter(responses)
    outputs: list[str] = []

    def fake_input(prompt: str) -> str:
        outputs.append(prompt)
        return next(iterator)

    def fake_output(message: str) -> None:
        outputs.append(message)

    return fake_input, fake_output, outputs


def test_interactive_reprompts_empty_reflection_and_invalid_inputs() -> None:
    fake_input, fake_output, outputs = _make_io_pair(
        [
            "   ",  # empty reflection -> rejected
            "Felt tense after back-to-back calls and late emails.",  # valid reflection
            "not-a-number",  # invalid stress -> rejected
            "15",  # out-of-range stress -> rejected
            "7",  # valid stress
            "abc",  # invalid sleep -> rejected
            "5.5",  # valid sleep
            "",  # skip screen time
            "",  # skip screen usage timing
            "extreme",  # invalid workload -> rejected
            "high",  # valid workload
            "invalid-choice",  # invalid loop choice -> rejected
            "2",  # exit
        ]
    )

    exit_code = interactive_predict.run_interactive_session(
        settings=Settings(
            _env_file=None,
            llm_provider=None,
            storage_backend="memory",
            enable_historical_memory=True,
            enable_pattern_analysis=True,
            enable_recommendations=True,
        ),
        input_fn=fake_input,
        output_fn=fake_output,
    )

    joined = "\n".join(outputs)
    assert exit_code == 0
    assert "Reflection text cannot be empty." in joined
    assert "Invalid stress level." in joined
    assert "Stress level must be between 1 and 10." in joined
    assert "Please enter a valid number between 0 and 24" in joined
    assert "Please enter 'low', 'moderate', or 'high'" in joined
    assert "A. Reflection Analysis" in joined
    assert "B. Pattern Analysis" in joined
    assert "C. Personalized Recommendations" in joined
    assert "D. Execution Information" in joined
    assert "Exiting TriggerLens" in joined


def test_interactive_loop_accumulates_memory_patterns_and_preserves_user_isolation() -> None:
    captured_orchestrators: list[TriggerLensOrchestrator] = []

    def _capture_factory(**kwargs):
        orch = TriggerLensOrchestrator(**kwargs)
        captured_orchestrators.append(orch)
        return orch

    fake_input, fake_output, outputs = _make_io_pair(
        [
            # First check-in
            "Overwhelmed by deadlines after sleeping only 5 hours and scrolling late.",
            "8",
            "5",
            "9",
            "late night before sleep",
            "high",
            "1",  # enter another reflection
            # Second check-in
            "Another late night on screens with only 5 hours of sleep and tight deadlines.",
            "8",
            "5",
            "8.5",
            "late night before sleep",
            "high",
            "2",  # exit
        ]
    )

    exit_code = interactive_predict.run_interactive_session(
        settings=Settings(_env_file=None, storage_backend="memory"),
        user_id="alice-cli",
        enable_full_pipeline=True,
        orchestrator_factory=_capture_factory,
        input_fn=fake_input,
        output_fn=fake_output,
    )

    joined = "\n".join(outputs)
    assert exit_code == 0
    assert len(captured_orchestrators) == 1
    orch = captured_orchestrators[0]
    assert orch.store.count_by_user(user_id="alice-cli") == 2
    assert orch.store.count_by_user(user_id="bob-other") == 0
    # First check-in must never claim historical patterns when none existed;
    # second check-in evaluates accumulated history.
    assert "History classification: NEW_USER" in joined
    assert "History classification: BUILDING_HISTORY" in joined
    assert "Provider used: Mock (deterministic_mock)" in joined


def test_firebase_backend_without_valid_config_falls_back_to_in_memory() -> None:
    fake_input, fake_output, outputs = _make_io_pair(
        [
            "Calm evening walk after finishing work early.",
            "3",
            "",
            "",
            "",
            "",
            "2",
        ]
    )

    exit_code = interactive_predict.run_interactive_session(
        settings=Settings(
            _env_file=None,
            storage_backend="firebase",
            firebase_credentials_path=None,
        ),
        input_fn=fake_input,
        output_fn=fake_output,
    )

    joined = "\n".join(outputs)
    assert exit_code == 0
    assert "Using in-memory storage instead." in joined
    assert "Storage status: stored=True (backend=memory" in joined


def test_live_gemini_missing_key_refuses_silent_mock_fallback() -> None:
    fake_input, fake_output, outputs = _make_io_pair([])

    exit_code = interactive_predict.run_interactive_session(
        settings=Settings(_env_file=None, gemini_api_key=None),
        force_live_gemini=True,
        input_fn=fake_input,
        output_fn=fake_output,
    )

    joined = "\n".join(outputs)
    assert exit_code == 1
    assert "Refusing silent fallback to mock mode." in joined


def test_live_gemini_api_failure_handled_gracefully_and_secrets_redacted() -> None:
    secret_key = "AIzaSySecretKeyNeverLeakInTerminal123456"
    fake_input, fake_output, outputs = _make_io_pair(
        [
            "Feeling drained after intense meetings all afternoon.",
            "7",
            "",
            "",
            "",
            "",
            "2",
        ]
    )

    class _FailingModels:
        def generate_content(self, **kwargs):
            del kwargs
            raise genai_errors.APIError(
                401,
                {
                    "error": {
                        "message": f"Invalid key {secret_key}",
                        "status": "UNAUTHENTICATED",
                    }
                },
                httpx2.Response(401),
            )

    class _FailingClient:
        vertexai = False
        models = _FailingModels()

    with patch("triggerlens.services.gemini_client.genai.Client", return_value=_FailingClient()):
        exit_code = interactive_predict.run_interactive_session(
            settings=Settings(
                _env_file=None,
                gemini_api_key=secret_key,
                gemini_model="gemini-3.5-flash",
                allow_mock_fallback=False,
            ),
            force_live_gemini=True,
            input_fn=fake_input,
            output_fn=fake_output,
        )

    joined = "\n".join(outputs)
    assert exit_code == 0
    assert secret_key not in joined
    assert "AIza" not in joined
    assert "status=analysis_failed" in joined
    assert "A. Reflection Analysis" in joined
    assert "D. Execution Information" in joined


def test_storage_error_during_run_is_handled_gracefully() -> None:
    fake_input, fake_output, outputs = _make_io_pair(
        [
            "Stressful commute and tight project schedule today.",
            "6",
            "",
            "",
            "",
            "",
            "2",
        ]
    )

    class _BrokenStore:
        def list_by_user(self, *, user_id: str):
            del user_id
            raise StorageConnectionError("Database temporarily unreachable")

        def save_record(self, record):
            del record
            raise StorageConnectionError("Database temporarily unreachable")

        def count_by_user(self, *, user_id: str) -> int:
            del user_id
            return 0

    def _broken_factory(**kwargs):
        kwargs["store"] = _BrokenStore()
        return TriggerLensOrchestrator(**kwargs)

    exit_code = interactive_predict.run_interactive_session(
        settings=Settings(_env_file=None, storage_backend="memory"),
        orchestrator_factory=_broken_factory,
        input_fn=fake_input,
        output_fn=fake_output,
    )

    joined = "\n".join(outputs)
    assert exit_code == 0
    assert "status=storage_failed" in joined
    assert "Database temporarily unreachable" in joined


def test_invalid_user_id_rejected_cleanly() -> None:
    fake_input, fake_output, outputs = _make_io_pair([])
    with pytest.MonkeyPatch.context():
        exit_code = interactive_predict.run_interactive_session(
            settings=Settings(_env_file=None),
            user_id="bad/user/id",
            input_fn=fake_input,
            output_fn=fake_output,
        )
    assert exit_code == 1
    assert any("Invalid user_id" in line for line in outputs)
