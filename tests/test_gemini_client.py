"""Unit tests for Phase 2.1 Gemini settings and client wrapper (mocked, no real API calls)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx2
import pytest
from google.genai import errors as genai_errors

from triggerlens.config.settings import DEFAULT_GEMINI_MODEL, Settings, get_settings
from triggerlens.services import gemini_client as gemini_module
from triggerlens.services.gemini_client import (
    GeminiAPIError,
    GeminiAuthenticationError,
    GeminiClient,
    GeminiConfigurationError,
    GeminiEmptyResponseError,
    GeminiNetworkError,
)


def _make_settings(
    *,
    api_key: str | None = "unit-test-placeholder",
    model: str = DEFAULT_GEMINI_MODEL,
) -> Settings:
    return Settings(_env_file=None, gemini_api_key=api_key, gemini_model=model)


def test_settings_reads_gemini_env_vars_and_hides_key_from_repr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    get_settings.cache_clear()
    monkeypatch.setenv("GEMINI_API_KEY", "env-placeholder-value")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")

    try:
        settings = Settings(_env_file=None)
        assert settings.gemini_api_key == "env-placeholder-value"
        assert settings.gemini_model == "gemini-2.5-pro"
        assert "env-placeholder-value" not in repr(settings)
    finally:
        get_settings.cache_clear()


def test_gemini_client_initializes_sdk_from_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, str] = {}

    class DummySDKClient:
        def __init__(self, *, api_key: str) -> None:
            captured["api_key"] = api_key
            self.models = MagicMock()

    monkeypatch.setattr(gemini_module.genai, "Client", DummySDKClient)

    client = GeminiClient(settings=_make_settings(api_key="my-test-key", model="gemini-2.5-flash"))

    assert captured["api_key"] == "my-test-key"
    assert client.model == "gemini-2.5-flash"


@pytest.mark.parametrize("bad_key", [None, "", "   "])
def test_gemini_client_rejects_missing_api_key(bad_key: str | None) -> None:
    with pytest.raises(GeminiConfigurationError, match="GEMINI_API_KEY"):
        GeminiClient(settings=_make_settings(api_key=bad_key))


@pytest.mark.parametrize("bad_model", ["", "   "])
def test_gemini_client_rejects_blank_model(bad_model: str) -> None:
    with pytest.raises(GeminiConfigurationError, match="GEMINI_MODEL"):
        GeminiClient(settings=_make_settings(model=bad_model), sdk_client=MagicMock())


def test_generate_text_and_check_connectivity_return_stripped_text() -> None:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.return_value = SimpleNamespace(text="  OK  ")

    client = GeminiClient(settings=_make_settings(), sdk_client=sdk_client)
    result = client.check_connectivity()

    assert result == "OK"
    call_kwargs = sdk_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == DEFAULT_GEMINI_MODEL
    assert call_kwargs["contents"] == "Reply with OK."
    assert call_kwargs["config"].http_options.timeout == 30000


def test_generate_text_rejects_blank_prompt() -> None:
    client = GeminiClient(settings=_make_settings(), sdk_client=MagicMock())
    with pytest.raises(ValueError, match="prompt"):
        client.generate_text("   ")


@pytest.mark.parametrize(
    ("code", "payload"),
    [
        (401, {"error": {"code": 401, "status": "UNAUTHENTICATED", "message": "Invalid key"}}),
        (403, {"error": {"code": 403, "status": "PERMISSION_DENIED", "message": "Forbidden"}}),
        (
            400,
            {
                "error": {
                    "code": 400,
                    "status": "INVALID_ARGUMENT",
                    "message": "API key not valid. Please pass a valid API key.",
                }
            },
        ),
    ],
)
def test_generate_text_maps_auth_errors_and_redacts_key(
    code: int,
    payload: dict[str, object],
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_placeholder = "secret-placeholder-123"
    sdk_client = MagicMock()
    err_payload = {
        "error": {
            **payload["error"],  # type: ignore[index]
            "message": f"{payload['error']['message']} ({secret_placeholder})",  # type: ignore[index]
        }
    }
    sdk_client.models.generate_content.side_effect = genai_errors.APIError(code, err_payload)

    client = GeminiClient(
        settings=_make_settings(api_key=secret_placeholder),
        sdk_client=sdk_client,
    )

    with pytest.raises(GeminiAuthenticationError) as exc_info:
        client.generate_text("hello")

    assert secret_placeholder not in str(exc_info.value)
    assert secret_placeholder not in caplog.text


def test_generate_text_maps_non_auth_api_error() -> None:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.side_effect = genai_errors.ServerError(
        503,
        {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Service unavailable"}},
    )

    client = GeminiClient(settings=_make_settings(), sdk_client=sdk_client)

    with pytest.raises(GeminiAPIError, match="503"):
        client.generate_text("hello")


@pytest.mark.parametrize(
    "network_exc",
    [
        TimeoutError("timed out"),
        ConnectionError("connection reset"),
        httpx2.ConnectError("dns lookup failed"),
    ],
)
def test_generate_text_maps_network_errors(network_exc: Exception) -> None:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.side_effect = network_exc

    client = GeminiClient(settings=_make_settings(), sdk_client=sdk_client)

    with pytest.raises(GeminiNetworkError, match="Network error"):
        client.generate_text("hello")


def test_generate_text_rejects_none_response() -> None:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.return_value = None

    client = GeminiClient(settings=_make_settings(), sdk_client=sdk_client)

    with pytest.raises(GeminiEmptyResponseError, match="no response"):
        client.generate_text("hello")


@pytest.mark.parametrize("empty_text", [None, "", "   \n\t  "])
def test_generate_text_rejects_empty_text(empty_text: str | None) -> None:
    sdk_client = MagicMock()
    sdk_client.models.generate_content.return_value = SimpleNamespace(text=empty_text)

    client = GeminiClient(settings=_make_settings(), sdk_client=sdk_client)

    with pytest.raises(GeminiEmptyResponseError, match="empty"):
        client.generate_text("hello")


def test_generate_text_handles_unreadable_response_text() -> None:
    class UnreadableResponse:
        @property
        def text(self) -> str:
            raise ValueError("No text parts")

    sdk_client = MagicMock()
    sdk_client.models.generate_content.return_value = UnreadableResponse()

    client = GeminiClient(settings=_make_settings(), sdk_client=sdk_client)

    with pytest.raises(GeminiEmptyResponseError, match="no readable text"):
        client.generate_text("hello")
