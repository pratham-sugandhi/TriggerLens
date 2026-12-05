# TriggerLens Architecture

TriggerLens is a single-agent LangGraph application orchestrated by `TriggerLensOrchestrator`. It validates a single daily check-in, analyzes stress indicators and tentative lifestyle factors, checks non-medical safety and evidence rules, optionally generates personalized low-risk activity recommendations, and validates the final output before storing the run in memory.

## End-to-End Workflow (Phase 2.5)

```mermaid
flowchart TD
  payload[Check-in payload]
  orchestrator[TriggerLensOrchestrator]
  inputNode[input_validation]
  analysisNode[reflection_analysis]
  outputNode[output_validation]
  recNode[recommendation_generation]
  finalSafety[final_safety_validation]
  store[InMemoryCheckInStore]
  record[OrchestratorResult and RunRecord]

  payload --> orchestrator
  orchestrator --> inputNode
  inputNode -->|validated| analysisNode
  inputNode -->|invalid_input| record
  analysisNode -->|analyzed| outputNode
  analysisNode -->|analysis_failed| record
  outputNode -->|sufficient or insufficient_evidence| recNode
  outputNode -->|recommendations_disabled or unsafe| record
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

- `TriggerLensState` carries `run_id`, JSON-serializable Pydantic `model_dump()` payloads, `trace`, structured `execution_trace` (`NodeTraceEntry`), `error_metadata` (`WorkflowErrorMetadata`), `analysis_source`, `fallback_used`, and `stored`.
- `reflection_analysis` and `recommendation_generation` guard against duplicate model calls when retried on populated state (`retried=True` in `execution_trace`).
- `InMemoryCheckInStore.save(..., run_id=...)` deduplicates by `run_id`.

## Intentionally Absent

- Persistent database (Firebase Realtime Database or PostgreSQL)
- Live historical memory retrieval and cross-check-in pattern analysis (stubs in `memory/retrieval.py` and `tools/pattern_analysis.py`)
- HTTP API, authentication, frontend UI, and multi-agent routing
