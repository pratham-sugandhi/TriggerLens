"""In-memory check-in storage.

PostgreSQL is intentionally not connected in Phase 1. The store exists so the
orchestrator has a real persistence boundary that later phases can replace.
"""

from triggerlens.schemas.analysis import ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.recommendations import RecommendationPlan
from triggerlens.schemas.storage import StoredCheckIn


class InMemoryCheckInStore:
    """Process-local list of completed check-ins."""

    def __init__(self) -> None:
        self._items: list[StoredCheckIn] = []

    def save(
        self,
        checkin: CheckInInput,
        analysis: ReflectionAnalysis,
        recommendation_plan: RecommendationPlan | None = None,
        *,
        run_id: str | None = None,
    ) -> StoredCheckIn:
        """Append one completed check-in idempotently by `run_id` and return it."""
        if run_id is not None:
            for existing in self._items:
                if existing.run_id == run_id:
                    return existing

        record = StoredCheckIn(
            run_id=run_id,
            checkin=checkin,
            analysis=analysis,
            recommendation_plan=recommendation_plan,
        )
        self._items.append(record)
        return record

    def list_all(self) -> list[StoredCheckIn]:
        """Return a copy of the stored records in insertion order."""
        return list(self._items)
