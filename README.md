# TriggerLens

TriggerLens is a single-agent stress-awareness companion built with Python, LangGraph, Pydantic, and the `google-genai` SDK. It analyzes one daily reflection check-in alongside optional self-reported stress, lifestyle context, and preferences to extract stress indicators, tentative factors, evidence-based confidence, and low-risk activity recommendations.

It is not a medical device. It does not diagnose, treat, prescribe, or provide clinical advice.

## Current Scope (Phases 1–2.5)

- **Implemented:**
  - `google-genai` client wrapper with timeout, auth, network, and structured-output validation (`src/triggerlens/services/gemini_client.py`)
  - Gemini-powered structured reflection analysis and non-causal trigger extraction with deterministic evidence-based confidence (`insufficient`, `limited`, `moderate`) (`src/triggerlens/services/gemini_reflection_analysis.py`)
  - Standalone personalized activity recommendation engine across 7 categories with future feedback-tracking fields (`src/triggerlens/services/recommendation_engine.py`)
  - End-to-end LangGraph workflow with conditional routing, final safety validation, retry idempotency, execution timing, and structured node trace (`src/triggerlens/graph/`, `src/triggerlens/agents/orchestrator.py`)
  - Deterministic mock analyzer and mock recommendation mode preserved under explicit configuration (`LLM_PROVIDER` unset or `"mock"`)
- **Not yet implemented:**
  - Persistent database storage (Firebase Realtime Database / PostgreSQL)
  - Historical memory retrieval (`HistoricalMemoryRetriever` remains a stub returning `implemented: false`)
  - Cross-check-in pattern analysis (`PatternAnalysisTool` remains a stub returning `implemented: false`)
  - HTTP API, authentication, or frontend UI

## Project Layout

```text
src/triggerlens/
  agents/       orchestrator entry point (`TriggerLensOrchestrator`)
  config/       pydantic-settings configuration (`Settings`, `get_settings`)
  graph/        LangGraph state, nodes, conditional routing, and compiled graph
  memory/       historical retrieval stub
  safety/       non-medical, non-causal, and non-historical safety checks
  schemas/      Pydantic input, analysis, recommendation, result, and storage contracts
  services/     Gemini client, reflection analyzer, recommendation engine, mock, observability
  tools/        idempotent in-memory check-in store and pattern-analysis stub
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

## Useful Commands

Run the full mocked test suite (no live API calls):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Run Ruff lint checks:

```powershell
.\.venv\Scripts\python.exe -m ruff check src tests scripts
```

Verify Gemini connectivity (uses `GEMINI_API_KEY` and `GEMINI_MODEL` from `.env`):

```powershell
.\.venv\Scripts\python.exe scripts\check_gemini_connectivity.py
```

Run the sample check-in script (uses mock mode unless `LLM_PROVIDER=gemini` is set):

```powershell
.\.venv\Scripts\python.exe scripts\run_checkin.py
```

Run the reproducible synthetic Phase 2 evaluation script (offline mocked mode):

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_phase2.py
```

## Workflow Overview

```text
START
  -> input_validation
       -> (invalid) -> END
       -> (valid)   -> reflection_analysis
                         -> (API failure, no fallback) -> END
                         -> (analyzed) -> output_validation
                                            -> (unsafe/invalid)          -> END
                                            -> (recommendations off)     -> END
                                            -> (recommendations enabled) -> recommendation_generation
                                                                              -> (API failure) -> END
                                                                              -> (generated)   -> final_safety_validation -> END
```

## Known Limitations

- Check-ins are stored only in `InMemoryCheckInStore` for the lifetime of the process.
- All automated tests and `scripts/evaluate_phase2.py` use mocked Gemini responses; subjective output quality on live Gemini models requires human review.
- `historical_pattern_available` is fixed to `False`; single check-ins cannot establish longitudinal patterns or causation.
