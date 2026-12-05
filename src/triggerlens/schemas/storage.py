"""Stored check-in record. Keeps records in memory only."""

from pydantic import BaseModel, ConfigDict

from triggerlens.schemas.analysis import ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.recommendations import RecommendationPlan


class StoredCheckIn(BaseModel):
    """A validated check-in paired with its validated analysis and optional recommendations."""

    model_config = ConfigDict(extra="forbid")

    run_id: str | None = None
    checkin: CheckInInput
    analysis: ReflectionAnalysis
    recommendation_plan: RecommendationPlan | None = None
