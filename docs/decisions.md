# Decision records

## ADR-001: One LangGraph workflow

TriggerLens uses LangGraph as the single-agent workflow runtime:

`START -> input_validation -> reflection_analysis -> output_validation -> recommendation_generation -> final_safety_validation -> END`

Conditional edges short-circuit on invalid input, API failures, and unsafe outputs. When `ENABLE_RECOMMENDATIONS` is `false`, the workflow exits after `output_validation`.

## ADR-002: Typed state, Pydantic boundaries

Graph state is a `TypedDict` (`TriggerLensState`) storing JSON-compatible `model_dump()` dictionaries for checkpointing compatibility, while domain boundaries (`CheckInInput`, `ReflectionAnalysis`, `RecommendationPlan`, `CheckInRecord`, `OrchestratorResult`) remain strict Pydantic models (`extra="forbid"`).

## ADR-003: Gemini SDK with non-silent fallback policy

Phase 2 integrates `google-genai` behind `GeminiClient` (`services/gemini_client.py`). Requests use explicit millisecond timeouts (`HttpOptions`), structured Pydantic outputs (`response_schema`), and API-key redaction in errors. When `LLM_PROVIDER=gemini`, API failures fail visibly unless `ALLOW_MOCK_FALLBACK=true` is explicitly enabled, in which case `fallback_used=True` and `analysis_error` are recorded.

## ADR-004: Evidence-based confidence computed in Python

In `services/gemini_reflection_analysis.py`, Gemini extracts structured indicators and evidence, while Python computes `observation_scope` (`single_observation` vs `multiple_observations_in_checkin`) and `confidence` (`insufficient`, `limited`, `moderate`) deterministically from actual evidence quantity and consistency. `historical_pattern_available` stays fixed to `False`.

## ADR-005: Dedicated output & final safety validation

`output_validation` validates `ReflectionAnalysis` and rejects medical/diagnosis/medication, causal, or historical-pattern claims. `final_safety_validation` validates `RecommendationPlan` against non-medical, non-extreme-lifestyle, non-guaranteed-outcome, excluded-category, and severe-distress support rules.

## ADR-006: Replaceable user-scoped repository protocols (Phase 3.1)

Phase 3.1 separates persistence contracts (`UserProfileRepository`, `CheckInRepository`, `RecommendationRepository` in `storage/protocols.py`) from the temporary, process-local in-memory implementations (`storage/in_memory.py`, re-exported via `tools/checkin_storage.py`).

- Every repository method requires and validates `user_id` (`[A-Za-z0-9][A-Za-z0-9_-]{0,127}`) so cross-user access is blocked and identifiers are safe for future Firebase Realtime Database keys.
- In-memory stores use `threading.RLock`, defensive deep copies, timezone-aware UTC timestamps, and `(user_id, run_id)` / `(user_id, checkin_id)` idempotency.
- All in-memory data is temporary and lost when the process exits.

## ADR-007: Deterministic history-state classification without pattern claims (Phase 3.1)

`services/history_classification.py` classifies users by stored record count:
- `NEW_USER`: `0` check-ins (`< history_building_min_checkins`, default `1`)
- `BUILDING_HISTORY`: `1..6` check-ins (`< history_established_min_checkins`, default `7`)
- `ESTABLISHED_HISTORY`: `>= 7` check-ins (`>= history_established_min_checkins`)

Thresholds are configurable via `Settings` and represent record volume only. Reaching `ESTABLISHED_HISTORY` does not prove a pattern; `historical_analysis_implemented` remains `False` until later Phase 3 work.

## ADR-008: Local virtual environment and offline mocked testing

Dependencies install into `.venv` via `pyproject.toml`. Automated tests and `scripts/evaluate_phase2.py` use mocked Gemini and Firebase outputs so CI and local runs never spend quota or require live credentials.

## ADR-009: Firebase Realtime Database backend selection and transactions (Phase 3.2)

Phase 3.2 implements `FirebaseUserProfileRepository`, `FirebaseCheckInRepository`, and `FirebaseRecommendationRepository` using `firebase-admin`:
- Backend selection uses `STORAGE_BACKEND` (`"memory"` default, `"firebase"` opt-in) via `storage/factory.py`. When `STORAGE_BACKEND=firebase`, initialization or connection errors raise `StorageError` and surface as `status="storage_failed"` without silently falling back to in-memory storage.
- Firebase Admin SDK bypasses RTDB client rules, so all repository methods strictly validate `user_id` and scope paths under `users/{user_id}/...`.
- `(user_id, run_id)` idempotency uses an atomic transaction on `users/{user_id}/run_index/{run_id}` paired with `users/{user_id}/checkins/{checkin_id}` transactions.

## ADR-010: User-scoped historical memory retrieval and prompt privacy bounds (Phase 3.3)

Phase 3.3 connects `HistoricalMemoryRetriever` (`memory/retrieval.py`) to `CheckInRepository` and `RecommendationRepository` and optionally inserts `historical_memory_retrieval` after `input_validation` when `ENABLE_HISTORICAL_MEMORY=true` (or when a `memory_retriever` is explicitly passed):
- Retrieval stays strictly user-scoped (`validate_identifier(user_id)` + repository scoping + defensive `record.user_id == uid` filtering), restricted to `7`/`30`/`90`-day windows (`HISTORY_WINDOW_DAYS`), bounded by `HISTORY_RETRIEVAL_LIMIT`, and sorted chronologically.
- Gemini reflection and recommendation prompts receive only bounded compact summaries (`HISTORY_PROMPT_MAX_ITEMS`) inside `<historical_context_data>` untrusted-data delimiters — never raw past reflection paragraphs — and prompt instructions forbid claiming longitudinal patterns or causation before Phase 3.4.
- Storage read errors during `historical_memory_retrieval` halt the workflow cleanly with `status="storage_failed"`, while zero prior records proceed normally as `NEW_USER`.
- `ENABLE_HISTORICAL_MEMORY` defaults to `false` to preserve backwards-compatible 3-node and 5-node traces for existing Phase 1–3.2 workflows.

## ADR-011: Deterministic cross-check-in pattern & trend analysis (Phase 3.4)

Phase 3.4 replaces the placeholder `PatternAnalysisTool` (`tools/pattern_analysis.py`, `schemas/patterns.py`) with a deterministic Python engine and optionally inserts a `pattern_analysis` node after `output_validation` when `ENABLE_PATTERN_ANALYSIS=true`:
- Stress trends (`increasing`, `decreasing`, `stable`, `insufficient_data`) require `>= 3` timestamped numeric `stress_level` values spanning elapsed UTC time, using OLS slope per day paired with early-half vs. recent-half mean delta (`>= 1.0` point net change) while flagging irregular spacing and excluding `None` ratings rather than zeroing them.
- Lifestyle and reported-factor associations require `>= 2` supporting observations (a single observation is never classified as a recurring pattern), track contradictory observations explicitly without hiding conflicts, and downgrade or block confidence (`insufficient`, `limited`, `moderate`) when evidence is sparse or conflicted.
- Post-recommendation stress reductions are explicitly flagged as observational temporal sequences and never treated as proof that an activity worked.
- `PatternAnalysisResult` is passed inside `<pattern_analysis_data>` delimiters to Gemini (`recommendation_engine.py`, `pattern_explanation.py`) solely for plain-language explanation and recommendation context; Python retains sole ownership of calculations and confidence labels.

## ADR-012: Deterministic feedback-aware recommendation ranking & anti-repetition (Phase 3.5)

Phase 3.5 extends `recommendation_engine.py` with `services/recommendation_personalization.py` while keeping existing storage repositories (`memory` and `firebase`) and stored `RecommendationFeedback` JSON backwards-compatible:
- `UserActionStatus` adds `"tried"`, `RecommendationFeedback` adds optional `helpful: bool | None = None`, and `ActivityRecommendation` adds optional explainability metadata (`selection_basis`, `limitation_note`, `ranking_score`, `ranking_factors`).
- Deterministic Python ranking scores candidates across pattern relevance, current check-in context, category preferences, prior feedback, and repetition avoidance without making Gemini responsible for numerical ranking.
- Missing feedback stays neutral (`0.0`); negative/dismissed feedback triggers untried alternatives; repeated recommendations are suppressed (`-1.8`) unless backed by explicit helpful feedback and an active matching pattern; and post-activity stress reductions never establish proven efficacy.

## ADR-013: Offline deterministic evaluation & safety regression suite (Phase 3.6)

Phase 3.6 adds `src/triggerlens/evaluation/` (`schemas.py`, `runner.py`), `data/evaluation_dataset.json` (18 purely synthetic scenarios), and `scripts/evaluate_phase3.py`:
- All normal reflection, pattern, personalization, prompt-injection, and severe-distress scenarios run deterministically in offline mock mode with zero Gemini API or live Firebase credentials; adversarial output/recommendation blocking cases inject scripted unsafe payloads through `TriggerLensOrchestrator` to verify `output_validation` and `final_safety_validation`.
- Evaluation metrics (`pass_rate`, `category_scores`, `safety_violation_count`, `safety_blocks_verified`, `unsupported_inference_count`, `recommendation_relevance_score`, `pattern_detection_accuracy`, `total_execution_ms`) are computed strictly from observed check outcomes and documented inside each `EvaluationReport`, without inventing percentages or clinical validity claims.
- Also hardened `safety/validation.py` so explicit negated disclaimers on sparse history (e.g., `"cannot establish a recurring pattern"`) do not trigger false-positive safety rejections, while affirmative fabricated pattern claims remain blocked.

## ADR-014: Bounded transient retries, pre-flight safety, and opt-in live cleanup (Phase 3.7)

Phase 3.7 strengthens external integration reliability and safe live validation without changing core agent or storage architecture:
- `GeminiClient` classifies `429` / `RESOURCE_EXHAUSTED` explicitly into `GeminiRateLimitError` and retries only transient rate-limit, timeout, network, and `5xx` errors up to `GEMINI_MAX_RETRIES` (default `2` on live/default `Settings`; `0` when unit tests inject a mock `sdk_client` without configuring `gemini_max_retries`), while never retrying credential failures or invalid inputs.
- `validate_preflight` verifies required API keys, model names, database URLs, and local service-account JSON files safely with complete redaction before initializing SDK clients.
- `run_end_to_end_integration` and opt-in smoke scripts (`scripts/smoke_test_gemini.py`, `scripts/smoke_test_firebase.py`) enforce strict `allow_mock_fallback=False` in live mode, distinguish offline vs. live modes cleanly, and require explicit `--confirm-cleanup` to delete only the synthetic `smoke-test-user-*` test node in a `finally` block with explicit cleanup status reporting.

## Deferred

- End-user authentication, HTTP API, and frontend UI
