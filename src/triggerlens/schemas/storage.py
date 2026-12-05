"""Stored check-in record. Phase 1 keeps this in memory only."""

from pydantic import BaseModel, ConfigDict

from triggerlens.schemas.analysis import ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput


class StoredCheckIn(BaseModel):
    """A validated check-in paired with its validated analysis."""

    model_config = ConfigDict(extra="forbid")

    checkin: CheckInInput
    analysis: ReflectionAnalysis
