# TriggerLens

TriggerLens is a single-agent stress-awareness companion built with Python, LangGraph, Pydantic, and the `google-genai` SDK. It analyzes one daily reflection check-in alongside optional self-reported stress, lifestyle context, and preferences to extract stress indicators, tentative factors, evidence-based confidence, and low-risk activity recommendations.

It is not a medical device. It does not diagnose, treat, prescribe, or provide clinical advice.

## Current Scope (Phases 1–3.7)

- **Implemented:**
  - `google-genai` client wrapper with timeout, auth, network, and structured-output validation (`src/triggerlens/services/gemini_client.py`)
  - Gemini-powered structured reflection analysis and non-causal trigger extraction with deterministic evidence-based confidence (`insufficient`, `limited`, `moderate`) (`src/triggerlens/services/gemini_reflection_analysis.py`)
  - Standalone personalized activity recommendation engine across 7 categories with deterministic preference, pattern, feedback, and anti-repetition ranking (`src/triggerlens/services/recommendation_engine.py`, `src/triggerlens/services/recommendation_personalization.py`)
  - End-to-end LangGraph workflow with conditional routing, optional `historical_memory_retrieval` (`ENABLE_HISTORICAL_MEMORY=true`) and `pattern_analysis` (`ENABLE_PATTERN_ANALYSIS=true`) nodes, final safety validation, retry idempotency, execution timing, and structured node trace (`src/triggerlens/graph/`, `src/triggerlens/agents/orchestrator.py`)
  - Deterministic mock analyzer and mock recommendation mode preserved under explicit configuration (`LLM_PROVIDER` unset or `"mock"`)
  - User-scoped Pydantic storage models and replaceable repository protocols (`UserProfileRepository`, `CheckInRepository`, `RecommendationRepository`) backed by either thread-safe in-memory storage (`STORAGE_BACKEND=memory`, default) or Firebase Realtime Database (`STORAGE_BACKEND=firebase`) (`src/triggerlens/storage/`, `src/triggerlens/schemas/storage.py`)
  - Deterministic user history-volume classification (`NEW_USER`, `BUILDING_HISTORY`, `ESTABLISHED_HISTORY`) via configurable thresholds (`src/triggerlens/services/history_classification.py`)
  - User-scoped Phase 3.3 historical memory retrieval (`HistoricalMemoryRetriever`) producing `HistoricalContext` (7/30/90-day windows, bounded chronological check-in/stress/lifestyle/recommendation/feedback summaries without raw historical reflection leakage into Gemini prompts) (`src/triggerlens/memory/retrieval.py`, `src/triggerlens/memory/prompt_context.py`, `src/triggerlens/schemas/memory.py`)
  - Deterministic Phase 3.4 cross-check-in pattern & trend engine (`PatternAnalysisTool`) computing time-aware stress trends, non-causal lifestyle co-occurrences, contradictory-evidence surfacing, missing-data tallies, and evidence-based confidence (`src/triggerlens/tools/pattern_analysis.py`, `src/triggerlens/schemas/patterns.py`, `src/triggerlens/services/pattern_explanation.py`)
  - Phase 3.6 repeatable evaluation & quality framework with a version-controlled synthetic dataset (`data/evaluation_dataset.json`, `src/triggerlens/evaluation/`, `scripts/evaluate_phase3.py`)
  - Phase 3.7 safe pre-flight validation (`src/triggerlens/config/preflight.py`, `scripts/validate_preflight.py`), bounded transient Gemini retries (`GEMINI_MAX_RETRIES`), `run_id` log correlation, and opt-in live Gemini & Firebase smoke/integration validation (`scripts/smoke_test_gemini.py`, `scripts/smoke_test_firebase.py`, `src/triggerlens/services/integration_validation.py`)
- **Not yet implemented:**
  - HTTP API, authentication UI, or frontend UI

## Project Layout

```text
src/triggerlens/
  agents/       orchestrator entry point (`TriggerLensOrchestrator`)
  config/       pydantic-settings configuration (`Settings`, `get_settings`)
  graph/        LangGraph state, nodes, conditional routing, and compiled graph
  memory/       Phase 3.3 repository-backed historical memory retrieval and prompt formatting
  safety/       non-medical, non-causal, and non-historical safety checks
  schemas/      Pydantic input, analysis, recommendation, result, and storage contracts
  services/     Gemini client, reflection analyzer, recommendation engine, history classifier, mock, observability
  storage/      repository protocols and thread-safe, user-scoped in-memory implementations
  tools/        compatibility re-export of `InMemoryCheckInStore` and Phase 3.4 deterministic `PatternAnalysisTool`
  evaluation/   Phase 3.6 dataset loader, deterministic scenario runner, and JSON evaluation report schemas
data/           version-controlled synthetic evaluation dataset (`evaluation_dataset.json`)
tests/          pytest suite (all tests use mocked Gemini responses)
scripts/        connectivity check, sample check-in runner, synthetic evaluation runner
docs/           architecture and decision records
```

## Setup

### 1. Activate the local virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, invoke Python directly via `.\.venv\Scripts\python.exe`.

### 2. Install dependencies

```powershell
python -m pip install -e ".[dev]"
```

### 3. Configure environment variables

Copy `.env.example` to `.env` (`.env` is gitignored; never commit real API keys):

```powershell
Copy-Item .env.example .env
```

Supported environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `APP_ENV` | `local` | Runtime environment label |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `LLM_PROVIDER` | unset (`None`) | Set to `gemini` for Gemini mode; leave unset or `mock` for deterministic mock mode |
| `ENABLE_RECOMMENDATIONS` | `false` | Set to `true` to run `recommendation_generation` and `final_safety_validation` after reflection validation |
| `ALLOW_MOCK_FALLBACK` | `false` | Keep `false` to fail visibly on Gemini errors; set `true` only to opt into explicit, non-silent mock fallback |
| `GEMINI_API_KEY` | unset | Google Gemini API key (required when `LLM_PROVIDER=gemini`) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model ID |
| `GEMINI_TIMEOUT_SECONDS` | `30` | Request timeout in seconds (`> 0`) |
| `GEMINI_MAX_RETRIES` | `2` | Bounded retries for transient Gemini rate-limit (`429`), timeout, network, and `5xx` errors (`0..5`; never retries auth/input errors) |
| `GEMINI_RETRY_BACKOFF_SECONDS` | `0.5` | Base linear retry backoff delay in seconds |
| `HISTORY_BUILDING_MIN_CHECKINS` | `1` | Minimum check-in count to move from `NEW_USER` to `BUILDING_HISTORY` |
| `HISTORY_ESTABLISHED_MIN_CHECKINS` | `7` | Minimum check-in count to move from `BUILDING_HISTORY` to `ESTABLISHED_HISTORY` (volume threshold only; does not prove patterns) |
| `ENABLE_HISTORICAL_MEMORY` | `false` | Set to `true` to run `historical_memory_retrieval` before `reflection_analysis` |
| `ENABLE_PATTERN_ANALYSIS` | `false` | Set to `true` to run deterministic `pattern_analysis` after `output_validation` |
| `HISTORY_WINDOW_DAYS` | `30` | Default historical lookback window in days (`7`, `30`, or `90`) |
| `HISTORY_RETRIEVAL_LIMIT` | `14` | Maximum historical check-ins retained in `HistoricalContext` (`1..90`) |
| `HISTORY_PROMPT_MAX_ITEMS` | `5` | Maximum summarized historical entries included inside `<historical_context_data>` Gemini prompt blocks (`1..20`) |
| `STORAGE_BACKEND` | `memory` | Storage backend: `memory` (default, temporary) or `firebase` (Firebase Realtime Database) |
| `FIREBASE_DATABASE_URL` | `https://triggerlens-2d0b4-default-rtdb.asia-southeast1.firebasedatabase.app/` | Firebase Realtime Database URL |
| `FIREBASE_CREDENTIALS_PATH` | unset | Path to local Firebase service-account JSON file (required when `STORAGE_BACKEND=firebase`; never commit) |
| `FIREBASE_TIMEOUT_SECONDS` | `15` | HTTP timeout in seconds for Firebase Admin requests |

### 4. Optional Firebase Realtime Database Setup (Phase 3.2)

1. In the Firebase Console, generate a **Service Account** private key JSON file for your project and store it outside the repository (or in a gitignored path such as `secrets/firebase-service-account.json`).
2. Set `STORAGE_BACKEND=firebase`, `FIREBASE_DATABASE_URL=https://triggerlens-2d0b4-default-rtdb.asia-southeast1.firebasedatabase.app/`, and `FIREBASE_CREDENTIALS_PATH=<path-to-json>` in `.env`.
3. Never commit service-account JSON files (`.gitignore` excludes `*firebase-adminsdk*.json`, `*service-account*.json`, `serviceAccountKey.json`, `secrets/`, and `.secrets/`).
4. **Security limitation**: Firebase Admin SDK bypasses Firebase RTDB client security rules. TriggerLens enforces `user_id` scoping inside repository methods, but there is no HTTP authentication layer yet to verify end-user identity.

## Useful Commands

Run the full mocked test suite (no live API calls):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Run Ruff lint checks:

```powershell
.\.venv\Scripts\python.exe -m ruff check src tests scripts
```

Verify pre-flight configuration safely (without printing API keys or credentials):

```powershell
.\.venv\Scripts\python.exe scripts\validate_preflight.py
.\.venv\Scripts\python.exe scripts\validate_preflight.py --require-gemini --require-firebase
```

Verify Gemini connectivity (uses `GEMINI_API_KEY` and `GEMINI_MODEL` from `.env`):

```powershell
.\.venv\Scripts\python.exe scripts\check_gemini_connectivity.py
```

Run the opt-in live Gemini end-to-end smoke test (requires `--confirm-live` and valid `GEMINI_API_KEY`; enforces `allow_mock_fallback=False`):

```powershell
.\.venv\Scripts\python.exe scripts\smoke_test_gemini.py --confirm-live
```

Run the interactive terminal prediction interface (reuses `TriggerLensOrchestrator`, configured storage/safety/memory/pattern/recommendation pipeline, and prompts for reflection, stress level, and optional lifestyle context in a loop):

```powershell
python scripts/interactive_predict.py
```

Optional CLI flags for `interactive_predict.py`:
- `--full`: enables historical memory, pattern analysis, and recommendations for the session without changing `.env`.
- `--live`: forces `LLM_PROVIDER=gemini` with `ALLOW_MOCK_FALLBACK=false` (never silently falls back to mock if Gemini configuration or API calls fail).
- `--user-id <id>`: scopes check-ins, memory, and patterns to a specific user ID (default: `interactive-user`).
- `--model <name>`: overrides `GEMINI_MODEL` for the interactive session (e.g., `gemini-3.5-flash`).

Note: `interactive_predict.py` uses Firebase RTDB only when `STORAGE_BACKEND=firebase` and valid Firebase configuration exists; otherwise it uses in-memory storage.

Run the sample check-in script (uses mock mode unless `LLM_PROVIDER=gemini` is set):

```powershell
.\.venv\Scripts\python.exe scripts\run_checkin.py
```

Run the reproducible synthetic Phase 2 evaluation script (offline mocked mode):

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_phase2.py
```

Run the Phase 3.6 repeatable evaluation & quality suite (offline deterministic + simulated adversarial safety mode):

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_phase3.py
```

Run the optional live Firebase RTDB smoke test (requires `--confirm-live`, valid `.env` credentials, and explicit `--confirm-cleanup` to delete the temporary `smoke-test-user-*` node afterward):

```powershell
.\.venv\Scripts\python.exe scripts\smoke_test_firebase.py --confirm-live --confirm-cleanup
```

Optional Firebase RTDB Emulator tests (when `FIREBASE_DATABASE_EMULATOR_HOST` is running):

```powershell
$env:FIREBASE_DATABASE_EMULATOR_HOST="127.0.0.1:9000"
.\.venv\Scripts\python.exe -m pytest tests\test_firebase_storage.py -v
```

## Workflow Overview

```text
START
  -> input_validation
       -> (invalid) -> END
       -> (valid, ENABLE_HISTORICAL_MEMORY=true) -> historical_memory_retrieval -> (storage_failed) -> END
       -> (valid or memory_retrieved) -> reflection_analysis
                         -> (API failure, no fallback) -> END
                         -> (analyzed) -> output_validation
                                            -> (unsafe/invalid)          -> END
                                            -> (ENABLE_PATTERN_ANALYSIS=true) -> pattern_analysis -> (recommendations off ? END : recommendation_generation)
                                            -> (recommendations off)     -> END
                                            -> (recommendations enabled) -> recommendation_generation
                                                                              -> (API failure) -> END
                                                                              -> (generated)   -> final_safety_validation -> END
```

## Known Limitations

- Default `STORAGE_BACKEND=memory` stores records only for the lifetime of the Python process.
- When `STORAGE_BACKEND=firebase` is enabled, Firebase Admin SDK operates with administrative privileges and bypasses client security rules; user identity must be supplied by a trusted caller until an authentication layer is added.
- All normal `pytest` tests and `scripts/evaluate_phase2.py` use mocked Gemini and Firebase responses; live Firebase integration requires invoking `scripts/smoke_test_firebase.py --confirm-live` with a valid service-account JSON.
- `historical_pattern_available` is fixed to `False`; single check-ins cannot establish longitudinal patterns or causation, and reaching `ESTABLISHED_HISTORY` indicates record volume only.
- Recommendation ranking uses additive heuristic weights over preferences, detected associations, and self-reported feedback (`helpful`, `"tried"`, `"completed"`, `"skipped"`, `"dismissed"`); positive feedback and post-activity stress decreases do not prove clinical efficacy, and missing feedback stays neutral (`0.0`).
- Phase 3.6 evaluation runs against synthetic scenarios and simulated adversarial payloads offline; it verifies deterministic pipeline invariants and safety blocks, not live LLM phrasing quality or clinical outcomes.
