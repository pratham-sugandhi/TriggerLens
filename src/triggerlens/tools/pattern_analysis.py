"""Pattern analysis boundary.

Phase 1 does not infer historical patterns. The tool returns an explicit
not-implemented result so callers cannot mistake it for an insight.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from triggerlens.schemas.storage import StoredCheckIn


class PatternAnalysisResult(BaseModel):
    """Placeholder pattern-analysis response."""

    model_config = ConfigDict(extra="forbid")

    implemented: Literal[False] = False
    patterns: list[str] = Field(default_factory=list)
    note: str


class PatternAnalysisTool:
    """Future home for cross-check-in pattern analysis."""

    def analyze(self, history: list[StoredCheckIn]) -> PatternAnalysisResult:
        """Return a stub result. `history` is accepted and not inspected."""
        del history
        return PatternAnalysisResult(
            implemented=False,
            patterns=[],
            note=(
                "Pattern analysis is not implemented in Phase 1. No historical trends are computed."
            ),
        )
