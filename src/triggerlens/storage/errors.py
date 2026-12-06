"""Normalized storage exceptions and Firebase SDK error mapping."""

from typing import NoReturn

from firebase_admin import db as firebase_db
from firebase_admin import exceptions as firebase_exceptions
from pydantic import ValidationError


class StorageError(Exception):
    """Base error raised by TriggerLens storage repositories."""


class StorageConfigurationError(StorageError):
    """Raised when storage configuration or credential paths are missing or invalid."""


class StorageAuthenticationError(StorageError):
    """Raised when Firebase authentication or permission validation fails."""


class StorageInitializationError(StorageError):
    """Raised when initializing the Firebase Admin app fails."""


class StorageTimeoutError(StorageError):
    """Raised when a storage operation times out."""


class StorageConnectionError(StorageError):
    """Raised when a network/transport failure prevents reaching storage."""


class StorageSerializationError(StorageError):
    """Raised when JSON serialization or Pydantic deserialization fails."""


class StorageConflictError(StorageError):
    """Raised when a storage write or transaction conflicts."""


class StorageNotFoundError(StorageError):
    """Raised when a required parent or target record does not exist."""


class StorageOperationError(StorageError):
    """Raised for unexpected Firebase or storage backend errors."""


def map_firebase_exception(exc: BaseException, *, operation: str) -> NoReturn:
    """Translate Firebase SDK and transport exceptions into safe `StorageError`s.

    Never includes credentials, tokens, or raw user payload values in error text.
    """
    if isinstance(exc, StorageError):
        raise exc
    if isinstance(exc, ValidationError):
        raise StorageSerializationError(
            f"Storage serialization error during {operation}: schema validation failed."
        ) from exc
    if isinstance(exc, (TypeError, ValueError)) and "json" in str(exc).lower():
        raise StorageSerializationError(
            f"Storage JSON serialization error during {operation}."
        ) from exc
    if isinstance(
        exc,
        (firebase_exceptions.UnauthenticatedError, firebase_exceptions.PermissionDeniedError),
    ):
        raise StorageAuthenticationError(
            f"Firebase authentication or permission error during {operation}."
        ) from exc
    if isinstance(exc, (firebase_exceptions.DeadlineExceededError, TimeoutError)):
        raise StorageTimeoutError(
            f"Firebase request timed out during {operation}."
        ) from exc
    if isinstance(exc, (firebase_exceptions.UnavailableError, ConnectionError)):
        raise StorageConnectionError(
            f"Firebase network error during {operation}."
        ) from exc
    if isinstance(
        exc,
        (
            firebase_exceptions.ConflictError,
            firebase_exceptions.AlreadyExistsError,
            firebase_exceptions.AbortedError,
            firebase_db.TransactionAbortedError,
        ),
    ):
        raise StorageConflictError(
            f"Firebase write conflict during {operation}."
        ) from exc
    if isinstance(exc, firebase_exceptions.NotFoundError):
        raise StorageNotFoundError(
            f"Firebase target record not found during {operation}."
        ) from exc
    if isinstance(exc, firebase_exceptions.InvalidArgumentError):
        raise StorageConfigurationError(
            f"Invalid Firebase argument during {operation}."
        ) from exc
    if isinstance(exc, firebase_exceptions.FirebaseError):
        raise StorageOperationError(
            f"Firebase operation failed during {operation} ({type(exc).__name__})."
        ) from exc
    if isinstance(exc, OSError):
        raise StorageConnectionError(
            f"Transport error during {operation} ({type(exc).__name__})."
        ) from exc
    raise StorageOperationError(
        f"Unexpected storage error during {operation} ({type(exc).__name__})."
    ) from exc
