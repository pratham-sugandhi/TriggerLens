"""Gemini API client wrapper for Phase 2.1 and 2.2.

Provides configuration-driven initialization, structured Pydantic output support,
request timeouts, and normalized error handling around the `google-genai` SDK.
"""

import contextvars
import importlib
import logging
import re
import time
from typing import Any, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ValidationError

from triggerlens.config.settings import Settings, get_settings

logger = logging.getLogger(__name__)

_CONNECTIVITY_PROMPT = "Reply with OK."
_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_-]{16,}")
_ACTIVE_RUN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "triggerlens_active_run_id",
    default=None,
)
ModelT = TypeVar("ModelT", bound=BaseModel)


def get_active_run_id() -> str | None:
    """Return the active TriggerLens `run_id` correlation ID, if set."""
    return _ACTIVE_RUN_ID.get()


def set_active_run_id(run_id: str | None) -> contextvars.Token[str | None]:
    """Bind `run_id` into the current execution context for log correlation."""
    return _ACTIVE_RUN_ID.set(run_id)


def reset_active_run_id(token: contextvars.Token[str | None]) -> None:
    """Restore the previous `run_id` correlation context."""
    _ACTIVE_RUN_ID.reset(token)


class GeminiClientError(Exception):
    """Base error raised by the TriggerLens Gemini client."""


class GeminiConfigurationError(GeminiClientError):
    """Raised when required Gemini settings are missing or invalid."""


class GeminiAuthenticationError(GeminiClientError):
    """Raised when Gemini rejects the configured API key."""


class GeminiNetworkError(GeminiClientError):
    """Raised when a network or transport failure occurs reaching Gemini."""


class GeminiTimeoutError(GeminiNetworkError):
    """Raised when a Gemini API request exceeds the configured timeout."""


class GeminiEmptyResponseError(GeminiClientError):
    """Raised when Gemini returns an empty or unreadable text response."""


class GeminiInvalidResponseError(GeminiClientError):
    """Raised when Gemini returns output that fails structured schema validation."""


class GeminiAPIError(GeminiClientError):
    """Raised when Gemini returns a non-auth API error."""


class GeminiRateLimitError(GeminiAPIError):
    """Raised when Gemini returns a rate-limit or quota-exhaustion response."""


def _strip_unsupported_schema_fields(node: Any) -> Any:
    """Recursively remove schema keys rejected by Gemini REST `response_schema`."""
    if isinstance(node, dict):
        return {
            key: _strip_unsupported_schema_fields(value)
            for key, value in node.items()
            if key not in {"additional_properties", "additionalProperties"}
        }
    if isinstance(node, list):
        return [_strip_unsupported_schema_fields(item) for item in node]
    return node


def _sanitize_gemini_response_schema(client: Any, response_schema: type[ModelT]) -> dict[str, Any]:
    """Convert a Pydantic model to a Gemini Schema dict without `additional_properties`."""
    from google.genai import _transformers

    schema_obj = _transformers.t_schema(client, response_schema)
    return _strip_unsupported_schema_fields(schema_obj.model_dump(exclude_none=True))


def _collect_error_types(
    base_types: tuple[type[BaseException], ...],
    candidates: tuple[tuple[str, str], ...],
) -> tuple[type[BaseException], ...]:
    error_types: list[type[BaseException]] = list(base_types)
    for module_name, attr_name in candidates:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        exc_type = getattr(module, attr_name, None)
        if isinstance(exc_type, type) and issubclass(exc_type, BaseException):
            error_types.append(exc_type)
    return tuple(error_types)


_TIMEOUT_ERRORS = _collect_error_types(
    (TimeoutError,),
    (
        ("httpx", "TimeoutException"),
        ("httpx2", "TimeoutException"),
        ("requests", "Timeout"),
    ),
)

_NETWORK_ERRORS = _collect_error_types(
    (OSError,),
    (
        ("httpx", "HTTPError"),
        ("httpx2", "HTTPError"),
        ("requests", "RequestException"),
    ),
)


def _sanitize_message(message: str, api_key: str) -> str:
    """Ensure the configured API key never appears in raised error text."""
    sanitized = message
    if api_key and api_key in sanitized:
        sanitized = sanitized.replace(api_key, "[REDACTED]")
    return _API_KEY_PATTERN.sub("[REDACTED]", sanitized)


def _is_authentication_error(exc: genai_errors.APIError) -> bool:
    """Return True when an SDK APIError represents an auth/credential failure."""
    if exc.code in {401, 403}:
        return True
    if exc.status in {"UNAUTHENTICATED", "PERMISSION_DENIED"}:
        return True
    detail_text = " ".join(
        str(part) for part in (exc.message or "", exc.details or "") if part
    ).lower()
    return any(
        marker in detail_text
        for marker in (
            "api_key_invalid",
            "api key not valid",
            "invalid api key",
            "unauthenticated",
            "permission denied",
        )
    )


def _is_timeout_api_error(exc: genai_errors.APIError) -> bool:
    """Return True when an SDK APIError represents a request or gateway timeout."""
    return exc.code in {408, 504} or exc.status in {"DEADLINE_EXCEEDED"}


def _is_rate_limit_api_error(exc: genai_errors.APIError) -> bool:
    """Return True when an SDK APIError indicates rate limiting or quota exhaustion."""
    if exc.code == 429 or exc.status == "RESOURCE_EXHAUSTED":
        return True
    detail_text = " ".join(
        str(part) for part in (exc.message or "", exc.details or "") if part
    ).lower()
    return any(marker in detail_text for marker in ("rate limit", "too many requests", "quota"))


def _is_transient_server_error(exc: genai_errors.APIError) -> bool:
    """Return True for retryable 5xx server failures."""
    return exc.code in {500, 502, 503} or exc.status in {"UNAVAILABLE", "INTERNAL"}


class GeminiClient:
    """Thin, testable wrapper over `google.genai.Client`."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        retry_backoff_seconds: float | None = None,
        sdk_client: Any | None = None,
    ) -> None:
        resolved_settings = settings if settings is not None else get_settings()
        raw_api_key = api_key if api_key is not None else resolved_settings.gemini_api_key
        if not raw_api_key or not raw_api_key.strip():
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is missing. Set it in your environment or .env file."
            )

        raw_model = model if model is not None else resolved_settings.gemini_model
        if not raw_model or not raw_model.strip():
            raise GeminiConfigurationError(
                "GEMINI_MODEL is empty. Set a valid Gemini model name."
            )

        resolved_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else resolved_settings.gemini_timeout_seconds
        )
        if resolved_timeout <= 0:
            raise GeminiConfigurationError("GEMINI_TIMEOUT_SECONDS must be greater than 0.")

        self._api_key = raw_api_key.strip()
        self.model = raw_model.strip()
        self.timeout_seconds = float(resolved_timeout)
        self._timeout_ms = max(1, int(self.timeout_seconds * 1000))

        if max_retries is not None:
            resolved_retries = max_retries
        elif "gemini_max_retries" in resolved_settings.model_fields_set or sdk_client is None:
            resolved_retries = resolved_settings.gemini_max_retries
        else:
            resolved_retries = 0
        if resolved_retries < 0:
            raise GeminiConfigurationError("GEMINI_MAX_RETRIES must be non-negative.")

        resolved_backoff = (
            retry_backoff_seconds
            if retry_backoff_seconds is not None
            else resolved_settings.gemini_retry_backoff_seconds
        )
        if resolved_backoff < 0:
            raise GeminiConfigurationError("GEMINI_RETRY_BACKOFF_SECONDS must be non-negative.")

        self.max_retries = int(resolved_retries)
        self.retry_backoff_seconds = float(resolved_backoff)

        self._using_injected_sdk = sdk_client is not None
        if sdk_client is not None:
            self._client = sdk_client
        else:
            try:
                self._client = genai.Client(api_key=self._api_key)
            except Exception as exc:
                safe_msg = _sanitize_message(str(exc), self._api_key)
                raise GeminiConfigurationError(
                    f"Failed to initialize Gemini client: {safe_msg}"
                ) from exc

    def _call_generate_content(
        self,
        *,
        prompt: str,
        config: genai_types.GenerateContentConfig | None = None,
    ) -> Any:
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty.")

        run_id = get_active_run_id()
        kwargs: dict[str, Any] = {"model": self.model, "contents": prompt}
        if config is not None:
            kwargs["config"] = config

        total_attempts = self.max_retries + 1
        for attempt in range(1, total_attempts + 1):
            started = time.perf_counter()
            logger.debug(
                "Requesting Gemini completion "
                "(run_id=%s, model=%s, attempt=%d/%d, prompt_chars=%d, timeout_s=%.1f)",
                run_id,
                self.model,
                attempt,
                total_attempts,
                len(prompt),
                self.timeout_seconds,
            )
            try:
                response = self._client.models.generate_content(**kwargs)
                elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
                logger.debug(
                    "Gemini completion succeeded (run_id=%s, model=%s, attempt=%d/%d, ms=%.3f)",
                    run_id,
                    self.model,
                    attempt,
                    total_attempts,
                    elapsed_ms,
                )
                return response
            except genai_errors.APIError as exc:
                safe_detail = _sanitize_message(
                    str(exc.message or exc.status or "Gemini API error"),
                    self._api_key,
                )
                if _is_authentication_error(exc):
                    logger.warning(
                        "Gemini authentication failed (run_id=%s, model=%s, code=%s)",
                        run_id,
                        self.model,
                        exc.code,
                    )
                    raise GeminiAuthenticationError(
                        f"Gemini authentication failed (code={exc.code}): {safe_detail}"
                    ) from exc

                if _is_rate_limit_api_error(exc):
                    logger.warning(
                        "Gemini rate limit exceeded "
                        "(run_id=%s, model=%s, code=%s, attempt=%d/%d)",
                        run_id,
                        self.model,
                        exc.code,
                        attempt,
                        total_attempts,
                    )
                    if attempt < total_attempts:
                        self._sleep_before_retry(attempt)
                        continue
                    raise GeminiRateLimitError(
                        f"Gemini rate limit exceeded (code={exc.code}): {safe_detail}"
                    ) from exc

                if _is_timeout_api_error(exc):
                    logger.warning(
                        "Gemini request timed out (run_id=%s, model=%s, code=%s, attempt=%d/%d)",
                        run_id,
                        self.model,
                        exc.code,
                        attempt,
                        total_attempts,
                    )
                    if attempt < total_attempts:
                        self._sleep_before_retry(attempt)
                        continue
                    raise GeminiTimeoutError(
                        f"Network error: Gemini request timed out after "
                        f"{self.timeout_seconds:.1f}s (code={exc.code}): {safe_detail}"
                    ) from exc

                logger.warning(
                    "Gemini API request failed (run_id=%s, model=%s, code=%s, attempt=%d/%d)",
                    run_id,
                    self.model,
                    exc.code,
                    attempt,
                    total_attempts,
                )
                if _is_transient_server_error(exc) and attempt < total_attempts:
                    self._sleep_before_retry(attempt)
                    continue
                raise GeminiAPIError(
                    f"Gemini API request failed (code={exc.code}): {safe_detail}"
                ) from exc
            except genai_errors.UnknownApiResponseError as exc:
                safe_detail = _sanitize_message(str(exc), self._api_key)
                logger.warning(
                    "Gemini returned an unreadable API response (run_id=%s, model=%s)",
                    run_id,
                    self.model,
                )
                raise GeminiInvalidResponseError(
                    f"Gemini returned an unreadable API response: {safe_detail}"
                ) from exc
            except _TIMEOUT_ERRORS as exc:
                safe_detail = _sanitize_message(str(exc), self._api_key)
                logger.warning(
                    "Gemini request timed out (run_id=%s, model=%s, attempt=%d/%d): %s",
                    run_id,
                    self.model,
                    attempt,
                    total_attempts,
                    type(exc).__name__,
                )
                if attempt < total_attempts:
                    self._sleep_before_retry(attempt)
                    continue
                raise GeminiTimeoutError(
                    f"Network error: Gemini request timed out after "
                    f"{self.timeout_seconds:.1f}s: {safe_detail}"
                ) from exc
            except _NETWORK_ERRORS as exc:
                safe_detail = _sanitize_message(str(exc), self._api_key)
                logger.warning(
                    "Gemini network error (run_id=%s, model=%s, attempt=%d/%d): %s",
                    run_id,
                    self.model,
                    attempt,
                    total_attempts,
                    type(exc).__name__,
                )
                if attempt < total_attempts:
                    self._sleep_before_retry(attempt)
                    continue
                raise GeminiNetworkError(
                    f"Network error while contacting Gemini: {safe_detail}"
                ) from exc

        raise GeminiNetworkError("Gemini request exhausted retries without a response.")

    def _sleep_before_retry(self, attempt: int) -> None:
        if self.retry_backoff_seconds > 0:
            time.sleep(self.retry_backoff_seconds * attempt)

    def generate_text(self, prompt: str) -> str:
        """Send a text prompt to Gemini and return the non-empty response text."""
        config = genai_types.GenerateContentConfig(
            http_options=genai_types.HttpOptions(timeout=self._timeout_ms),
        )
        response = self._call_generate_content(prompt=prompt, config=config)
        if response is None:
            raise GeminiEmptyResponseError("Gemini returned no response object.")

        try:
            text = response.text
        except ValueError as exc:
            raise GeminiEmptyResponseError("Gemini response contained no readable text.") from exc

        if not isinstance(text, str) or not text.strip():
            raise GeminiEmptyResponseError("Gemini returned an empty text response.")

        return text.strip()

    def generate_structured(
        self,
        *,
        prompt: str,
        response_schema: type[ModelT],
        system_instruction: str | None = None,
        temperature: float = 0.2,
    ) -> ModelT:
        """Request structured output validated against `response_schema`."""
        resolved_schema: Any = (
            response_schema
            if self._using_injected_sdk
            else _sanitize_gemini_response_schema(self._client, response_schema)
        )
        config = genai_types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=resolved_schema,
            temperature=temperature,
            http_options=genai_types.HttpOptions(timeout=self._timeout_ms),
        )
        response = self._call_generate_content(prompt=prompt, config=config)
        if response is None:
            raise GeminiEmptyResponseError("Gemini returned no response object.")

        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            if isinstance(parsed, response_schema):
                return parsed
            try:
                return response_schema.model_validate(parsed)
            except ValidationError as exc:
                raise GeminiInvalidResponseError(
                    f"Gemini structured response failed schema validation: {exc}"
                ) from exc

        try:
            raw_text = response.text
        except ValueError as exc:
            raise GeminiEmptyResponseError("Gemini response contained no readable text.") from exc

        if not isinstance(raw_text, str) or not raw_text.strip():
            raise GeminiEmptyResponseError("Gemini returned an empty structured response.")

        try:
            return response_schema.model_validate_json(raw_text)
        except ValidationError as exc:
            raise GeminiInvalidResponseError(
                f"Gemini structured response failed schema validation: {exc}"
            ) from exc

    def check_connectivity(self) -> str:
        """Run a minimal connectivity prompt and return the model reply."""
        return self.generate_text(_CONNECTIVITY_PROMPT)
