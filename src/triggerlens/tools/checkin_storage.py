"""In-memory check-in storage boundary.

Re-exports `InMemoryCheckInStore` from `triggerlens.storage.in_memory` so
existing callers continue working without duplicating repository logic.
"""

from triggerlens.storage.in_memory import InMemoryCheckInStore

__all__ = ["InMemoryCheckInStore"]
