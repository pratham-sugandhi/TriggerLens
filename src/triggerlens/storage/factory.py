"""Configuration-driven storage repository factory."""

from dataclasses import dataclass
from typing import Any

from triggerlens.config.settings import Settings, StorageBackend, get_settings
from triggerlens.storage.errors import StorageConfigurationError
from triggerlens.storage.firebase import (
    FirebaseCheckInRepository,
    FirebaseRecommendationRepository,
    FirebaseUserProfileRepository,
)
from triggerlens.storage.firebase_client import (
    FirebaseRealtimeDatabase,
    initialize_firebase_app,
)
from triggerlens.storage.in_memory import (
    InMemoryCheckInStore,
    InMemoryRecommendationRepository,
    InMemoryUserProfileRepository,
)
from triggerlens.storage.protocols import (
    CheckInRepository,
    RecommendationRepository,
    UserProfileRepository,
)


@dataclass(frozen=True)
class StorageBundle:
    """Cohesive set of repositories for the configured storage backend."""

    backend: StorageBackend
    checkin_store: CheckInRepository
    profile_repository: UserProfileRepository
    recommendation_repository: RecommendationRepository


def create_storage_repositories(
    settings: Settings | None = None,
    *,
    credential: Any | None = None,
    firebase_root_reference: Any | None = None,
) -> StorageBundle:
    """Create repositories for `memory` (default) or `firebase` without silent fallback."""
    resolved = settings if settings is not None else get_settings()
    backend = resolved.storage_backend

    if backend == "memory":
        return StorageBundle(
            backend="memory",
            checkin_store=InMemoryCheckInStore(),
            profile_repository=InMemoryUserProfileRepository(),
            recommendation_repository=InMemoryRecommendationRepository(),
        )

    if backend == "firebase":
        if firebase_root_reference is not None:
            database = FirebaseRealtimeDatabase(
                root_reference=firebase_root_reference,
                database_url=resolved.firebase_database_url,
            )
        else:
            app = initialize_firebase_app(resolved, credential=credential)
            database = FirebaseRealtimeDatabase(
                app=app,
                database_url=resolved.firebase_database_url,
            )
        return StorageBundle(
            backend="firebase",
            checkin_store=FirebaseCheckInRepository(database, settings=resolved),
            profile_repository=FirebaseUserProfileRepository(database),
            recommendation_repository=FirebaseRecommendationRepository(database),
        )

    raise StorageConfigurationError(f"Unsupported STORAGE_BACKEND: {backend}")
