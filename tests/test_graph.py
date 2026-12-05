"""Graph execution tests for the Phase 1 check-in workflow."""

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.graph.state import initial_state
from triggerlens.graph.workflow import build_checkin_graph

VALID_CHECKIN = {
    "reflection": "I felt overwhelmed by deadlines and I am tired.",
    "lifestyle": {
        "sleep_hours": 5,
        "screen_time_hours": 9,
        "workload": "high",
    },
}


def test_graph_accepts_valid_checkin() -> None:
    graph = build_checkin_graph()
    result = graph.invoke(initial_state(VALID_CHECKIN))

    assert result["status"] == "complete"
    assert result["output_valid"] is True
    assert result["validation_errors"] == []
    assert result["trace"] == [
        "input_validation",
        "reflection_analysis",
        "output_validation",
    ]
    assert result["analysis"]["is_mock"] is True
    assert result["analysis"]["source"] == "deterministic_mock"
    assert "Reported sleep is under 6 hours." in result["analysis"]["stress_signals"]
    assert "Reported workload is high." in result["analysis"]["stress_signals"]


def test_graph_stops_when_reflection_is_missing() -> None:
    graph = build_checkin_graph()
    result = graph.invoke(initial_state({"lifestyle": {"sleep_hours": 8}}))

    assert result["status"] == "invalid_input"
    assert result["analysis"] is None
    assert result["output_valid"] is False
    assert result["trace"] == ["input_validation"]
    assert any(error.startswith("reflection:") for error in result["validation_errors"])


def test_graph_stops_on_invalid_lifestyle() -> None:
    graph = build_checkin_graph()
    result = graph.invoke(
        initial_state(
            {
                "reflection": "I worked late.",
                "lifestyle": {"sleep_hours": 25, "workload": "extreme"},
            }
        )
    )

    assert result["status"] == "invalid_input"
    assert result["analysis"] is None
    assert any("sleep_hours" in error for error in result["validation_errors"])
    assert any("workload" in error for error in result["validation_errors"])


def test_successful_graph_execution_stores_mock_analysis() -> None:
    orchestrator = TriggerLensOrchestrator()
    result = orchestrator.run(VALID_CHECKIN)

    assert result.status == "complete"
    assert result.stored is True
    assert result.analysis is not None
    assert result.analysis.is_mock is True
    assert result.analysis.source == "deterministic_mock"
    assert "not a medical diagnosis" in result.analysis.disclaimer
    assert result.run_record.used_mock_analysis is True
    assert result.run_record.node_trace == result.trace
    assert len(orchestrator.store.list_all()) == 1

    rejected = orchestrator.run({"reflection": "   "})
    assert rejected.status == "invalid_input"
    assert rejected.stored is False
    assert rejected.analysis is None
    assert len(orchestrator.store.list_all()) == 1
