"""TriggerLens orchestrator.

The orchestrator is the single entry point for a check-in. It runs the Phase 1
graph, stores a completed result in memory, and returns a structured run record.
It does not call historical memory or pattern analysis; those boundaries are
stubs until a later phase.
"""

from typing import Any

from triggerlens.graph.state import initial_state
from triggerlens.graph.workflow import build_checkin_graph
from triggerlens.schemas.analysis import ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.results import OrchestratorResult
from triggerlens.services.observability import build_run_record
from triggerlens.tools.checkin_storage import InMemoryCheckInStore


class TriggerLensOrchestrator:
    """Run one stress-awareness check-in through the Phase 1 workflow."""

    def __init__(self, graph=None, store: InMemoryCheckInStore | None = None) -> None:
        self.graph = graph if graph is not None else build_checkin_graph()
        self.store = store if store is not None else InMemoryCheckInStore()

    def run(self, raw_input: dict[str, Any]) -> OrchestratorResult:
        """Validate, analyze, and conditionally store one check-in."""
        final_state = self.graph.invoke(initial_state(raw_input))
        analysis = None
        stored = False
        if final_state.get("output_valid") and final_state.get("analysis") is not None:
            analysis = ReflectionAnalysis.model_validate(final_state["analysis"])
            checkin = CheckInInput.model_validate(final_state["validated_input"])
            self.store.save(checkin, analysis)
            stored = True

        return OrchestratorResult(
            status=final_state.get("status", "received"),
            output_valid=bool(final_state.get("output_valid")),
            validation_errors=list(final_state.get("validation_errors") or []),
            output_errors=list(final_state.get("output_errors") or []),
            analysis=analysis,
            trace=list(final_state.get("trace") or []),
            stored=stored,
            run_record=build_run_record(final_state),
        )
