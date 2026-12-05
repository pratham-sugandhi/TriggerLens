"""TriggerLens orchestrator.

The orchestrator is the single entry point for a check-in. It runs the
LangGraph workflow, stores a completed result in memory, and returns a
structured run record. It does not call historical memory or pattern analysis;
those boundaries remain stubs until a later phase.
"""

from typing import Any

from triggerlens.config.settings import Settings
from triggerlens.graph.state import initial_state
from triggerlens.graph.workflow import build_checkin_graph
from triggerlens.schemas.analysis import ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.recommendations import RecommendationPlan
from triggerlens.schemas.results import OrchestratorResult
from triggerlens.services.gemini_client import GeminiClient
from triggerlens.services.observability import build_run_record
from triggerlens.tools.checkin_storage import InMemoryCheckInStore


class TriggerLensOrchestrator:
    """Run one stress-awareness check-in through the TriggerLens workflow."""

    def __init__(
        self,
        graph=None,
        store: InMemoryCheckInStore | None = None,
        *,
        settings: Settings | None = None,
        gemini_client: GeminiClient | None = None,
        enable_recommendations: bool | None = None,
        recommendation_client: GeminiClient | None = None,
    ) -> None:
        self.graph = (
            graph
            if graph is not None
            else build_checkin_graph(
                settings=settings,
                gemini_client=gemini_client,
                enable_recommendations=enable_recommendations,
                recommendation_client=recommendation_client,
            )
        )
        self.store = store if store is not None else InMemoryCheckInStore()

    def run(self, raw_input: dict[str, Any]) -> OrchestratorResult:
        """Validate, analyze, optionally recommend, and conditionally store one check-in."""
        final_state = self.graph.invoke(initial_state(raw_input))
        analysis = None
        recommendation_plan = None
        stored = False

        if final_state.get("output_valid") and final_state.get("analysis") is not None:
            analysis = ReflectionAnalysis.model_validate(final_state["analysis"])

        if final_state.get("recommendation_plan") is not None:
            recommendation_plan = RecommendationPlan.model_validate(
                final_state["recommendation_plan"]
            )

        if (
            final_state.get("status") == "complete"
            and analysis is not None
            and final_state.get("validated_input") is not None
        ):
            checkin = CheckInInput.model_validate(final_state["validated_input"])
            self.store.save(checkin, analysis, recommendation_plan=recommendation_plan)
            stored = True

        run_record = build_run_record(final_state)
        return OrchestratorResult(
            status=final_state.get("status", "received"),
            output_valid=bool(final_state.get("output_valid")),
            validation_errors=list(final_state.get("validation_errors") or []),
            output_errors=list(final_state.get("output_errors") or []),
            analysis_error=run_record.analysis_error,
            analysis_source=run_record.analysis_source,
            fallback_used=run_record.fallback_used,
            analysis=analysis,
            recommendation_valid=run_record.recommendation_valid,
            recommendation_error=run_record.recommendation_error,
            recommendation_errors=list(final_state.get("recommendation_errors") or []),
            recommendation_plan=recommendation_plan,
            trace=list(final_state.get("trace") or []),
            stored=stored,
            run_record=run_record,
        )
