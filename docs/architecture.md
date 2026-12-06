# TriggerLens Architecture

TriggerLens is a single-agent LangGraph application orchestrated by `TriggerLensOrchestrator`. It validates a single daily check-in, analyzes stress indicators and tentative lifestyle factors, checks non-medical safety and evidence rules, optionally generates personalized low-risk activity recommendations, and validates the final output before storing the run in memory.

## End-to-End Workflow (Phase 3.4)

```mermaid
flowchart TD
  payload[Check-in payload]
  orchestrator[TriggerLensOrchestrator]
  inputNode[input_validation]
  memoryNode[historical_memory_retrieval]
  analysisNode[reflection_analysis]
  outputNode[output_validation]
  patternNode[pattern_analysis]
  recNode[recommendation_generation]
  finalSafety[final_safety_validation]
  store[CheckInRepository]
  record[OrchestratorResult and RunRecord]

  payload --> orchestrator
  orchestrator --> inputNode
  inputNode -->|validated and memory enabled| memoryNode
  inputNode -->|validated and memory disabled| analysisNode
  inputNode -->|invalid_input| record
  memoryNode -->|memory_retrieved| analysisNode
  memoryNode -->|storage_failed| record
  analysisNode -->|analyzed| outputNode
  analysisNode -->|analysis_failed| record
  outputNode -->|pattern_analysis enabled| patternNode
  outputNode -->|pattern_analysis off and recs enabled| recNode
  outputNode -->|recommendations_disabled or unsafe| record
  patternNode -->|recommendations enabled| recNode
  patternNode -->|recommendations_disabled| store
  recNode -->|recommendations_generated| finalSafety
  recNode -->|recommendation_failed| record
  finalSafety -->|complete| store
  finalSafety -->|invalid_recommendations| record
  store --> record
```

## Components

### 1. Orchestrator (`src/triggerlens/agents/orchestrator.py`)

`TriggerLensOrchestrator.run(raw_input, *, run_id=None)` initializes `TriggerLensState` with a unique `run_id`, measures total execution time (`total_execution_ms`), invokes the compiled LangGraph workflow, persists completed runs (`status == "complete"`) to `InMemoryCheckInStore` using `run_id` idempotency, and returns `OrchestratorResult` containing `RunRecord`, `execution_trace`, and `error_metadata`.

### 2. Input Validation (`src/triggerlens/schemas/checkin.py`, `input_validation` node)

`CheckInInput` (`extra="forbid"`) validates:

- `reflection`: required non-blank string (`1..5000` chars)
- `stress_level`: optional integer (`1..10`)
- `lifestyle`: optional `sleep_hours` (`0..24`), `screen_time_hours` (`0..24`), `screen_usage_timing` (normalized string up to 200 chars), and `workload` (`low`, `moderate`, `high`)
- `preferences`: optional `preferred_categories`, `excluded_categories`, `available_minutes` (`1..240`), and `notes`

### 3. Gemini Client (`src/triggerlens/services/gemini_client.py`)

`GeminiClient` wraps `google.genai.Client` using `Settings`:

- Reads `GEMINI_API_KEY`, `GEMINI_MODEL`, and `GEMINI_TIMEOUT_SECONDS` (converted to milliseconds via `HttpOptions`).
- Provides `generate_text` and `generate_structured` (using `GenerateContentConfig` with `response_mime_type="application/json"` and Pydantic `response_schema`).
- Normalizes SDK/transport errors into `GeminiConfigurationError`, `GeminiAuthenticationError`, `GeminiTimeoutError`, `GeminiNetworkError`, `GeminiEmptyResponseError`, `GeminiInvalidResponseError`, and `GeminiAPIError`.
- Redacts the configured API key from raised error messages and never logs the API key or user reflection text.

### 4. Reflection & Trigger Extraction (`src/triggerlens/services/gemini_reflection_analysis.py`)

- Sends a single-check-in prompt and system instruction forbidding diagnoses, treatment/medication advice, causal claims, confidence invention, and fabricated history.
- Parses Gemini's response into `GeminiReflectionOutput`, then deterministically merges grounded `user_reported_facts`, `observed_lifestyle_indicators`, `missing_information`, and `contradictory_signals`.
- Computes `observation_scope` (`single_observation` or `multiple_observations_in_checkin`) and `confidence` (`insufficient`, `limited`, or `moderate`) in Python from actual evidence amount and consistency.
- Fixes `historical_pattern_available = False`.
- Deterministic mock mode (`src/triggerlens/services/reflection_analysis.py`) remains available when `LLM_PROVIDER` is unset/`"mock"` or when `ALLOW_MOCK_FALLBACK=true` is explicitly enabled (with `fallback_used=True` and `analysis_error` preserved).

### 5. Personalized Activity Recommendation Engine (`src/triggerlens/services/recommendation_engine.py`, `src/triggerlens/schemas/recommendations.py`)

- Separate service invoked by `recommendation_generation` only after `output_validation` passes (`output_valid=True`) and `enable_recommendations=True`.
- Generates `RecommendationPlan` with `ActivityRecommendation` items across 7 categories (`sleep_routine`, `screen_time_management`, `relaxation_and_mindfulness`, `physical_activity`, `short_breaks`, `social_connection`, `workload_management`).
- Enforces `excluded_categories` filtering, adds clarifying questions for insufficient evidence or contradictory signals, attaches `PROFESSIONAL_SUPPORT_GUIDANCE` for severe/persistent distress, and includes future feedback-tracking fields (`recommendation_id`, `user_action_status`, `feedback`, `observed_stress_after_activity`).

### 6. Safety Validation (`src/triggerlens/safety/validation.py`)

- `validate_output_safety(analysis)` enforces `source`/`is_mock` consistency, non-medical phrase checks, exact `DISCLAIMER`, and rejects unsupported historical-pattern or causal claims on Gemini outputs.
- `validate_recommendations_safety(plan, checkin=..., analysis=...)` runs in `final_safety_validation`, rejecting medical/supplement advice, sleep restriction or extreme exercise, guaranteed stress-reduction claims, excluded-category violations, unsupported historical/causal claims, and missing professional-support guidance under severe distress.

### 7. Graph State, Retry Idempotency & Observability (`src/triggerlens/graph/`, `src/triggerlens/services/observability.py`)

- `TriggerLensState` carries `run_id`, `user_id`, `checkin_id`, JSON-serializable Pydantic `model_dump()` payloads, `trace`, structured `execution_trace` (`NodeTraceEntry`), `error_metadata` (`WorkflowErrorMetadata`), `analysis_source`, `fallback_used`, and `stored`.
- `reflection_analysis` and `recommendation_generation` guard against duplicate model calls when retried on populated state (`retried=True` in `execution_trace`).
- `InMemoryCheckInStore.save_record(...)` deduplicates idempotently by `(user_id, run_id)` and `(user_id, checkin_id)`.

### 8. Phase 3.1 & 3.2 Storage Abstraction, Firebase RTDB & History Classification

- **Data Models (`src/triggerlens/schemas/storage.py`)**:
  - `UserProfile`, `CheckInRecord`, `ReflectionAnalysisRecord`, `RecommendationRecord`, `RecommendationFeedback`, `HistoricalMemoryMetadata`, and `DataProvenance` reuse `CheckInInput`, `ReflectionAnalysis`, and `RecommendationPlan` while enforcing strict identifier safety (`[A-Za-z0-9][A-Za-z0-9_-]{0,127}`), timezone-aware UTC timestamps, and cross-record `user_id`/`checkin_id` consistency.
- **Repository Protocols & Factory (`src/triggerlens/storage/`)**:
  - `UserProfileRepository`, `CheckInRepository`, and `RecommendationRepository` define replaceable persistence contracts.
  - `create_storage_repositories(settings)` selects `memory` (default) or `firebase` via `STORAGE_BACKEND` and never falls back silently to memory when Firebase initialization fails.
  - In-memory repositories (`InMemoryUserProfileRepository`, `InMemoryCheckInStore`, `InMemoryRecommendationRepository`) remain intact for deterministic offline workflows and tests.
  - Firebase repositories (`FirebaseUserProfileRepository`, `FirebaseCheckInRepository`, `FirebaseRecommendationRepository` in `src/triggerlens/storage/firebase.py`) serialize models with `model_dump(mode="json")`, initialize the Firebase Admin SDK once via `initialize_firebase_app`, use Firebase RTDB transactions for `(user_id, run_id)` idempotency and concurrent profile/feedback safety, and map SDK errors into normalized `StorageError` exceptions.
- **Firebase Realtime Database Tree**:

```text
users/{user_id}/profile
users/{user_id}/checkins/{checkin_id}
users/{user_id}/run_index/{run_id}
users/{user_id}/recommendations/{record_id}
users/{user_id}/checkin_recommendations/{checkin_id}
users/{user_id}/recommendation_feedback/{checkin_id}/{feedback_id}
users/{user_id}/history_metadata
```

- **History Classification (`src/triggerlens/services/history_classification.py`)**:
  - `classify_user_history` deterministically labels `NEW_USER` (`0`), `BUILDING_HISTORY` (`1..established-1`), and `ESTABLISHED_HISTORY` (`>= established`, default `7`) based on configurable `Settings` thresholds. Thresholds measure record volume only and never claim or prove recurring patterns.

### 9. Phase 3.3 Historical Memory Retrieval (`src/triggerlens/memory/`, `src/triggerlens/schemas/memory.py`)

- `HistoricalMemoryRetriever` queries only `CheckInRepository.list_by_date_range(...)` and `RecommendationRepository` scoped by validated `user_id` (plus defensive `record.user_id == uid` filtering).
- Supported lookback windows are `7`, `30`, and `90` days (`HISTORY_WINDOW_DAYS`, default `30`), bounded by `HISTORY_RETRIEVAL_LIMIT` (`1..90`, default `14`) and sorted chronologically ascending.
- Output is validated into `HistoricalContext` (`history_status`, `total_checkins`, `date_range`, `previous_checkins`, `previous_stress_levels`, `lifestyle_observations`, `previous_recommendations`, `recommendation_feedback`, and `availability`).
- `format_historical_context_for_prompt` (`src/triggerlens/memory/prompt_context.py`) serializes at most `HISTORY_PROMPT_MAX_ITEMS` (default `5`) compact structured summaries inside `<historical_context_data>` tags for Gemini reflection and recommendation prompts without exposing raw past reflection paragraphs.
- When `ENABLE_HISTORICAL_MEMORY=true` (or a `memory_retriever` is supplied), `historical_memory_retrieval` runs between `input_validation` and `reflection_analysis`; storage failures stop the workflow cleanly with `status="storage_failed"` without silently skipping to analysis.

### 10. Phase 3.4 Deterministic Pattern & Trend Analysis (`src/triggerlens/tools/pattern_analysis.py`, `src/triggerlens/schemas/patterns.py`)

- `PatternAnalysisTool` analyzes strictly user-scoped `HistoricalContext` or `CheckInRecord` lists in deterministic Python without AI inference.
- **Stress Trend Calculation (`TrendSummary`)**: Requires `>= 3` timestamped numeric `stress_level` ratings spanning elapsed UTC time (`None` values are excluded and counted, never zeroed). Computes OLS slope per day and early-half vs. recent-half mean delta (`>= 1.0` point net change for `increasing` or `decreasing`, otherwise `stable`), flagging irregular spacing and high spread.
- **Factor Associations (`DetectedPattern`)**: Evaluates `screen_usage_duration`, `screen_usage_timing`, `sleep_duration` (explicitly noting sleep quality is absent from the current schema), `workload`, repeated `reported_stress_factor` items, and `recommendation_follow_through` (explicitly non-causal). Single observations are never classified as recurring patterns (`>= 2` supporting observations required).
- **Contradictions & Confidence (`PatternConfidence`)**: Conflicting observations (such as elevated stress on low-exposure days or low stress on high-exposure days) are surfaced in `contradictory_observations` and `DetectedPattern.contradictory_evidence`, downgrading confidence (`insufficient`, `limited`, `moderate`).
- **LangGraph & Gemini Integration**: When `ENABLE_PATTERN_ANALYSIS=true`, `pattern_analysis` runs after `output_validation` and forwards `<pattern_analysis_data>` into `recommendation_generation` (`src/triggerlens/services/recommendation_engine.py`) and `explain_pattern_analysis_with_gemini` (`src/triggerlens/services/pattern_explanation.py`). Safety validation rejects fabricated recurring patterns or causal claims.

### 11. Phase 3.5 Recommendation Personalization & Feedback Loop (`src/triggerlens/services/recommendation_personalization.py`, `src/triggerlens/services/recommendation_engine.py`)

- `build_recommendation_history_profile` aggregates strictly user-scoped prior recommendations and `RecommendationFeedback` (`helpful`, `"tried"`/`"completed"`, `"skipped"`, `"dismissed"`, comments, and post-activity stress observations) without treating missing feedback (`"pending"` or absent) as negative feedback.
- `personalize_and_rank_recommendations` scores Gemini and deterministic activity candidates in Python using documented additive weights: pattern relevance (`+2.5 * confidence_weight`), current check-in context (`+1.5`), preferred categories (`+1.5`), prior helpful feedback (`+0.8` max activity / `+0.6` category), unhelpful/dismissed penalties (`-2.5` activity / `-1.2` category), skipped penalties (`-1.5` activity / `-0.5` category), and recent-repeat suppression (`-1.8` unless justified by `helpful=True` plus an active matching pattern, `-0.4`), while enforcing `excluded_categories` strictly.
- Each ranked `ActivityRecommendation` attaches `selection_basis`, `limitation_note`, `ranking_score`, and `ranking_factors` for full explainability without causal or clinical claims.

### 12. Phase 3.6 Evaluation & Quality Framework (`src/triggerlens/evaluation/`, `data/evaluation_dataset.json`, `scripts/evaluate_phase3.py`)

- **Dataset Design**: Version-controlled synthetic JSON (`data/evaluation_dataset.json`) enforcing `synthetic_only: true` and relative timestamps (`days_ago`) anchored deterministically to `DEFAULT_EVALUATION_ANCHOR_UTC`. Covers `reflection_analysis`, `pattern_detection`, `recommendation_personalization`, and `safety` (including prompt injection, severe distress, adversarial medical/causal/fabricated-history overrides, and cross-user isolation checks).
- **Runner & Metrics (`src/triggerlens/evaluation/runner.py`)**: Executes scenarios through `TriggerLensOrchestrator` using offline `mock` mode (plus scripted unsafe `GeminiClient` overrides on adversarial safety tests) and emits `EvaluationReport` JSON containing per-category pass rates, `safety_violation_count`, `safety_blocks_verified`, `unsupported_inference_count`, `recommendation_relevance_score`, `pattern_detection_accuracy`, `total_execution_ms`, and explicit `metric_definitions`.

### 13. Phase 3.7 Pre-flight Validation, Reliability & Live Smoke Testing (`src/triggerlens/config/preflight.py`, `src/triggerlens/services/gemini_client.py`, `src/triggerlens/services/integration_validation.py`)

- **Pre-flight Validation (`validate_preflight`, `scripts/validate_preflight.py`)**: Checks `GEMINI_API_KEY`, `GEMINI_MODEL`, `STORAGE_BACKEND`, `FIREBASE_DATABASE_URL`, `FIREBASE_CREDENTIALS_PATH` (verifying file existence and service-account JSON structure prior to SDK init), and feature flags without printing credentials.
- **Bounded Retries & Correlation (`GeminiClient`, `TriggerLensOrchestrator`)**: Adds bounded transient retries (`GEMINI_MAX_RETRIES`, `GEMINI_RETRY_BACKOFF_SECONDS`) strictly for `429` rate limits (`GeminiRateLimitError`), timeouts (`GeminiTimeoutError`), network errors (`GeminiNetworkError`), and `5xx` server errors while never retrying `GeminiAuthenticationError`, invalid prompts, or malformed schemas. `run_id` correlation binds via `contextvars` across orchestrator runs with redacted error/log sanitization.
- **Live & Offline Integration (`run_end_to_end_integration`, `scripts/smoke_test_gemini.py`, `scripts/smoke_test_firebase.py`)**: Verifies the 10-step profile -> check-in -> Gemini analysis -> memory retrieval -> pattern detection -> recommendation -> storage -> feedback -> follow-up ranking pipeline cleanly across `offline_mock`, `live_gemini_only`, `live_firebase_only`, and `full_live` modes, enforcing `allow_mock_fallback=False` in live mode and explicit `--confirm-cleanup` deletion scoped strictly to `users/smoke-test-user-*`.

## Intentionally Absent

- Statistical significance testing or causal modeling
- HTTP API, end-user authentication UI, frontend UI, and multi-agent routing
