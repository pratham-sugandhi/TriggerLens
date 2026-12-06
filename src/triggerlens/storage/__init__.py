"""Storage repository abstractions, factory, and backend implementations."""

from triggerlens.storage.errors import (
    StorageAuthenticationError,
    StorageConfigurationError,
    StorageConflictError,
    StorageConnectionError,
    StorageError,
    StorageInitializationError,
    StorageNotFoundError,
    StorageOperationError,
    StorageSerializationError,
    StorageTimeoutError,
)
from triggerlens.storage.factory import StorageBundle, create_storage_repositories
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

__all__ = [
    "CheckInRepository",
    "FirebaseCheckInRepository",
    "FirebaseRealtimeDatabase",
    "FirebaseRecommendationRepository",
    "FirebaseUserProfileRepository",
    "InMemoryCheckInStore",
    "InMemoryRecommendationRepository",
    "InMemoryUserProfileRepository",
    "RecommendationRepository",
    "StorageAuthenticationError",
    "StorageBundle",
    "StorageConfigurationError",
    "StorageConflictError",
    "StorageConnectionError",
    "StorageError",
    "StorageInitializationError",
    "StorageNotFoundError",
    "StorageOperationError",
    "StorageSerializationError",
    "StorageTimeoutError",
    "UserProfileRepository",
    "create_storage_repositories",
    "initialize_firebase_app",
]
