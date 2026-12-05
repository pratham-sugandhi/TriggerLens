"""Historical memory boundary.

Phase 1 does not connect PostgreSQL or pgvector. Retrieval returns an explicit
empty stub.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class MemoryRetrievalResult(BaseModel):
    """Placeholder historical-memory response."""

    model_config = ConfigDict(extra="forbid")

    implemented: Literal[False] = False
    records: list[dict[str, str]] = Field(default_factory=list)
    note: str


class HistoricalMemoryRetriever:
    """Future reader for prior check-ins and embeddings."""

    def retrieve(self, *, user_id: str, limit: int = 14) -> MemoryRetrievalResult:
        """Return a stub result.

        `user_id` and `limit` reserve the later query shape. They are not used
        to read a database.
        """
        del user_id, limit
        return MemoryRetrievalResult(
            implemented=False,
            records=[],
            note=(
                "Historical retrieval is a Phase 1 stub. PostgreSQL and pgvector are not connected."
            ),
        )
