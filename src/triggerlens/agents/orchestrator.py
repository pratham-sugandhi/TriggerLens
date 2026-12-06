"""TriggerLens orchestrator.

The orchestrator is the single entry point for a check-in. It runs the
LangGraph workflow, persists completed runs through repository abstractions
(`memory` default or `firebase` when configured), classifies prior history
volume without fabricating patterns, and surfaces storage errors visibly.
"""

import logging
import time
from datetime import UTC, datetime
from typing import Any

from triggerlens.config.settings import Settings, get_settings
from triggerlens.graph.state import initial_state
from triggerlens.graph.workflow import build_checkin_graph
from triggerlens.memory.retrieval import HistoricalMemoryRetriever
from triggerlens.schemas.analysis import ReflectionAnalysis
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.schemas.recommendations import RecommendationPlan
from triggerlens.schemas.results import OrchestratorResult, WorkflowErrorMetadata
from triggerlens.schemas.storage import (
    DEFAULT_USER_ID,
    CheckInRecord,
    DataProvenance,
    RecommendationRecord,
    ReflectionAnalysisRecord,
    validate_identifier,
)
from triggerlens.services.gemini_client import (
    GeminiClient,
    reset_active_run_id,
    set_active_run_id,
)
from triggerlens.services.history_classification import (
    build_historical_memory_metadata,
    classify_user_history,
)
from triggerlens.services.observability import build_run_record
from triggerlens.storage.errors import StorageError
from triggerlens.storage.factory import create_storage_repositories
from triggerlens.storage.in_memory import InMemoryCheckInStore
from triggerlens.storage.protocols import (
    CheckInRepository,
    RecommendationRepository,
    UserProfileRepository,
)
from triggerlens.tools.pattern_analysis import PatternAnalysisTool

logger = logging.getLogger(__name__)


class TriggerLensOrchestrator:
    """Run one stress-awareness check-in through the TriggerLens workflow."""

    def __init__(
        self,
        graph=None,
        store: CheckInRepository | None = None,
        *,
        settings: Settings | None = None,
        gemini_client: GeminiClient | None = None,
        enable_recommendations: bool | None = None,
        recommendation_client: GeminiClient | None = None,
        profile_repository: UserProfileRepository | None = None,
        recommendation_repository: RecommendationRepository | None = None,
        firebase_root_reference: Any | None = None,
        enable_historical_memory: bool | None = None,
        memory_retriever: HistoricalMemoryRetriever | None = None,
        enable_pattern_analysis: bool | None = None,
        pattern_tool: PatternAnalysisTool | None = None,
    ) -> None:
        self._settings = settings if settings is not None else get_settings()
        self._storage_backend = self._settings.storage_backend

        if store is None and self._settings.storage_backend == "firebase":
            bundle = create_storage_repositories(
                self._settings,
                firebase_root_reference=firebase_root_reference,
            )
            self.store: CheckInRepository = bundle.checkin_store
            self.profile_repository: UserProfileRepository | None = (
                profile_repository
                if profile_repository is not None
                else bundle.profile_repository
            )
            self.recommendation_repository: RecommendationRepository | None = (
                recommendation_repository
                if recommendation_repository is not None
                else bundle.recommendation_repository
            )
        else:
            self.store = store if store is not None else InMemoryCheckInStore()
            self.profile_repository = profile_repository
            self.recommendation_repository = recommendation_repository

        memory_enabled = (
            enable_historical_memory
            if enable_historical_memory is not None
            else (memory_retriever is not None or self._settings.enable_historical_memory)
        )
        self.memory_retriever: HistoricalMemoryRetriever | None = memory_retriever
        if self.memory_retriever is None and memory_enabled:
            self.memory_retriever = HistoricalMemoryRetriever(
                checkin_repository=self.store,
                recommendation_repository=self.recommendation_repository,
                settings=self._settings,
                backend_name=self._storage_backend,
            )

        patterns_enabled = (
            enable_pattern_analysis
            if enable_pattern_analysis is not None
            else (pattern_tool is not None or self._settings.enable_pattern_analysis)
        )
        self.pattern_tool: PatternAnalysisTool | None = (
            pattern_tool
            if pattern_tool is not None
            else (PatternAnalysisTool() if patterns_enabled else None)
        )

        self.graph = (
            graph
            if graph is not None
            else build_checkin_graph(
                settings=self._settings,
                gemini_client=gemini_client,
                enable_recommendations=enable_recommendations,
                recommendation_client=recommendation_client,
                enable_historical_memory=memory_enabled,
                memory_retriever=self.memory_retriever,
                enable_pattern_analysis=patterns_enabled,
                pattern_tool=self.pattern_tool,
            )
        )

    def run(
        self,
        raw_input: dict[str, Any],
        *,
        run_id: str | None = None,
        user_id: str = DEFAULT_USER_ID,
        checkin_id: str | None = None,
    ) -> OrchestratorResult:
        """Validate, analyze, optionally recommend, and conditionally store one check-in."""
        resolved_user_id = validate_identifier(user_id, "user_id")
        started = time.perf_counter()
        state_seed = initial_state(
            raw_input,
            run_id=run_id,
            user_id=resolved_user_id,
            checkin_id=checkin_id,
        )

        try:
            prior_records = self.store.list_by_user(user_id=resolved_user_id)
            history_metadata = build_historical_memory_metadata(
                user_id=resolved_user_id,
                records=prior_records,
                settings=self._settings,
            )
        except StorageError as exc:
            total_execution_ms = round((time.perf_counter() - started) * 1000, 3)
            logger.warning("Storage read failed before workflow (%s)", type(exc).__name__)
            err_meta = WorkflowErrorMetadata(
                failed_node="storage",
                error_type=type(exc).__name__,
                message=str(exc),
            )
            run_record = build_run_record(
                state_seed,
                total_execution_ms=total_execution_ms,
                storage_backend=self._storage_backend,
                storage_error=str(exc),
                error_metadata_override=err_meta,
                status_override="storage_failed",
            )
            return OrchestratorResult(
                run_id=state_seed["run_id"],
                user_id=resolved_user_id,
                checkin_id=state_seed["checkin_id"],
                status="storage_failed",
                output_valid=False,
                trace=[],
                execution_trace=[],
                error_metadata=err_meta,
                total_execution_ms=total_execution_ms,
                storage_backend=self._storage_backend,
                storage_error=str(exc),
                stored=False,
                run_record=run_record,
            )

        run_token = set_active_run_id(state_seed["run_id"])
        try:
            final_state = self.graph.invoke(state_seed)
        finally:
            reset_active_run_id(run_token)
        total_execution_ms = round((time.perf_counter() - started) * 1000, 3)

        resolved_run_id = final_state.get("run_id")
        resolved_checkin_id = final_state.get("checkin_id")
        analysis = None
        recommendation_plan = None
        stored = False
        storage_error: str | None = None
        status_override = None
        error_metadata_override = None

        if final_state.get("output_valid") and final_state.get("analysis") is not None:
            analysis = ReflectionAnalysis.model_validate(final_state["analysis"])

        if final_state.get("recommendation_plan") is not None:
            recommendation_plan = RecommendationPlan.model_validate(
                final_state["recommendation_plan"]
            )

        if (
            final_state.get("status") == "complete"
            and not final_state.get("stored")
            and analysis is not None
            and final_state.get("validated_input") is not None
            and resolved_checkin_id is not None
        ):
            checkin = CheckInInput.model_validate(final_state["validated_input"])
            now = datetime.now(UTC)
            analysis_provenance = DataProvenance(
                source=analysis.source,
                is_mock=analysis.is_mock,
                model_name=self._settings.gemini_model if analysis.source == "gemini" else None,
                fallback_used=bool(final_state.get("fallback_used")),
                run_id=resolved_run_id,
                total_execution_ms=total_execution_ms,
            )
            analysis_record = ReflectionAnalysisRecord(
                checkin_id=resolved_checkin_id,
                user_id=resolved_user_id,
                created_at=now,
                analysis=analysis,
                provenance=analysis_provenance,
            )
            recommendation_record = (
                RecommendationRecord(
                    checkin_id=resolved_checkin_id,
                    user_id=resolved_user_id,
                    created_at=now,
                    plan=recommendation_plan,
                    provenance=DataProvenance(
                        source=recommendation_plan.source,
                        is_mock=recommendation_plan.is_mock,
                        model_name=(
                            self._settings.gemini_model
                            if recommendation_plan.source == "gemini"
                            else None
                        ),
                        fallback_used=False,
                        run_id=resolved_run_id,
                        total_execution_ms=total_execution_ms,
                    ),
                )
                if recommendation_plan is not None
                else None
            )
            record = CheckInRecord(
                checkin_id=resolved_checkin_id,
                user_id=resolved_user_id,
                run_id=resolved_run_id,
                created_at=now,
                checkin=checkin,
                stress_level=checkin.stress_level,
                analysis_record=analysis_record,
                recommendation_record=recommendation_record,
                provenance=analysis_provenance,
            )
            try:
                saved_record = self.store.save_record(record)
                resolved_checkin_id = saved_record.checkin_id
                stored = True

                if (
                    self.recommendation_repository is not None
                    and saved_record.recommendation_record is not None
                ):
                    self.recommendation_repository.save_recommendation_record(
                        saved_record.recommendation_record
                    )

                if self.profile_repository is not None:
                    updated_count = self.store.count_by_user(user_id=resolved_user_id)
                    updated_state = classify_user_history(
                        updated_count,
                        building_threshold=self._settings.history_building_min_checkins,
                        established_threshold=self._settings.history_established_min_checkins,
                    )
                    self.profile_repository.record_checkin_activity(
                        user_id=resolved_user_id,
                        checkin_at=saved_record.created_at,
                        history_state=updated_state,
                        checkin_count=updated_count,
                        preferences=checkin.preferences,
                    )
            except StorageError as exc:
                stored = False
                storage_error = str(exc)
                status_override = "storage_failed"
                error_metadata_override = WorkflowErrorMetadata(
                    failed_node="storage",
                    error_type=type(exc).__name__,
                    message=storage_error,
                )
                logger.warning("Storage write failed after workflow (%s)", type(exc).__name__)

        run_record = build_run_record(
            final_state,
            total_execution_ms=total_execution_ms,
            history_metadata=history_metadata,
            storage_backend=self._storage_backend,
            storage_error=storage_error,
            error_metadata_override=error_metadata_override,
            status_override=status_override,
        )
        return OrchestratorResult(
            run_id=resolved_run_id,
            user_id=resolved_user_id,
            checkin_id=resolved_checkin_id,
            status=run_record.status,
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
            execution_trace=run_record.execution_trace,
            error_metadata=run_record.error_metadata,
            total_execution_ms=total_execution_ms,
            history_metadata=history_metadata,
            historical_context=run_record.historical_context,
            historical_context_used=run_record.historical_context_used,
            pattern_analysis=run_record.pattern_analysis,
            storage_backend=self._storage_backend,
            storage_error=run_record.storage_error,
            stored=stored,
            run_record=run_record,
        )
