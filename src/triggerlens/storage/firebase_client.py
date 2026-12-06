"""Firebase Admin SDK initialization and Realtime Database client wrapper."""

import json
import logging
import os
from pathlib import Path
from threading import RLock
from typing import Any

import firebase_admin
from firebase_admin import credentials, db

from triggerlens.config.settings import Settings, get_settings
from triggerlens.storage.errors import (
    StorageAuthenticationError,
    StorageConfigurationError,
    StorageInitializationError,
    map_firebase_exception,
)

logger = logging.getLogger(__name__)

_APP_INIT_LOCK = RLock()


def _validate_database_url(database_url: str | None) -> str:
    if not database_url or not database_url.strip():
        raise StorageConfigurationError(
            "FIREBASE_DATABASE_URL is required when STORAGE_BACKEND=firebase."
        )
    cleaned = database_url.strip()
    if not (cleaned.startswith("https://") or cleaned.startswith("http://")):
        raise StorageConfigurationError(
            "FIREBASE_DATABASE_URL must start with https:// (or http:// for local emulator)."
        )
    return cleaned


def _load_credential(
    *,
    credentials_path: str | None,
    credential: Any | None,
) -> Any:
    if credential is not None:
        return credential

    if credentials_path and credentials_path.strip():
        resolved_path = Path(credentials_path.strip()).expanduser()
        if not resolved_path.is_file():
            raise StorageConfigurationError(
                "FIREBASE_CREDENTIALS_PATH does not point to an existing service-account file."
            )
        try:
            return credentials.Certificate(str(resolved_path))
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            raise StorageAuthenticationError(
                "Failed to load Firebase service-account credentials file."
            ) from exc

    if os.environ.get("FIREBASE_DATABASE_EMULATOR_HOST"):
        return None

    raise StorageConfigurationError(
        "FIREBASE_CREDENTIALS_PATH is missing. Provide a local service-account JSON path "
        "when STORAGE_BACKEND=firebase."
    )


def initialize_firebase_app(
    settings: Settings | None = None,
    *,
    credential: Any | None = None,
    app_name: str | None = None,
) -> firebase_admin.App:
    """Safely initialize or reuse a named Firebase Admin `App` without duplicates."""
    resolved_settings = settings if settings is not None else get_settings()
    resolved_url = _validate_database_url(resolved_settings.firebase_database_url)
    resolved_name = (app_name or resolved_settings.firebase_app_name or "[DEFAULT]").strip()
    if not resolved_name:
        raise StorageConfigurationError("firebase_app_name must not be blank.")

    with _APP_INIT_LOCK:
        try:
            existing_app = firebase_admin.get_app(resolved_name)
            logger.debug("Reusing initialized Firebase app (name=%s)", resolved_name)
            return existing_app
        except ValueError:
            pass

        loaded_credential = _load_credential(
            credentials_path=resolved_settings.firebase_credentials_path,
            credential=credential,
        )
        options: dict[str, Any] = {
            "databaseURL": resolved_url,
            "httpTimeout": float(resolved_settings.firebase_timeout_seconds),
        }
        try:
            app = firebase_admin.initialize_app(
                credential=loaded_credential,
                options=options,
                name=resolved_name,
            )
            logger.info("Initialized Firebase Admin app (name=%s)", resolved_name)
            return app
        except Exception as exc:
            logger.warning(
                "Firebase Admin initialization failed (name=%s, error=%s)",
                resolved_name,
                type(exc).__name__,
            )
            raise StorageInitializationError(
                f"Failed to initialize Firebase Admin app ({type(exc).__name__})."
            ) from exc


class FirebaseRealtimeDatabase:
    """Thin wrapper over `firebase_admin.db.Reference` supporting test injection."""

    def __init__(
        self,
        *,
        app: firebase_admin.App | None = None,
        root_reference: Any | None = None,
        database_url: str | None = None,
    ) -> None:
        if root_reference is not None:
            self._root = root_reference
            self._app = app
            self._database_url = database_url
        else:
            if app is None:
                raise StorageInitializationError(
                    "FirebaseRealtimeDatabase requires either an initialized App or root_reference."
                )
            self._app = app
            self._database_url = database_url
            try:
                self._root = db.reference("/", app=app, url=database_url)
            except Exception as exc:
                map_firebase_exception(exc, operation="reference_init")

    def reference(self, path: str) -> Any:
        """Return a child database reference for a validated relative path."""
        cleaned = path.strip("/")
        if not cleaned:
            return self._root
        try:
            return self._root.child(cleaned)
        except Exception as exc:
            map_firebase_exception(exc, operation="reference")
