"""Phase 1 stubs must not look like live memory or pattern analysis."""

from triggerlens.memory.retrieval import HistoricalMemoryRetriever
from triggerlens.tools.pattern_analysis import PatternAnalysisTool


def test_memory_retrieval_is_not_connected() -> None:
    result = HistoricalMemoryRetriever().retrieve(user_id="local-user")
    assert result.implemented is False
    assert result.records == []
    assert "not connected" in result.note


def test_pattern_analysis_is_implemented_and_handles_empty_history() -> None:
    result = PatternAnalysisTool().analyze([])
    assert result.implemented is True
    assert result.insufficient_evidence is True
    assert result.patterns == []
    assert result.trend.direction == "insufficient_data"
