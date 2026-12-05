# TriggerLens

TriggerLens is an agentic stress-awareness companion. It helps a person notice patterns in daily reflections and self-reported lifestyle context such as sleep, screen time, and workload.

It is not a medical device. It does not diagnose, treat, or give clinical advice.

Phase 1 builds the Python agent on its own. There is no frontend, API, database, or model provider yet. The analysis step is a deterministic mock so the workflow can be tested before an LLM is chosen.

## Phase 1 layout

```text
src/triggerlens/
  agents/       orchestrator entry point
  graph/        LangGraph state, nodes, and compiled workflow
  tools/        in-memory check-in store and pattern-analysis stub
  memory/       historical retrieval stub
  schemas/      Pydantic input, analysis, and result contracts
  services/     deterministic mock analysis and run records
  safety/       non-medical output checks
  config/       local settings
tests/          pytest suite
docs/           architecture and decisions
scripts/        local sample run
```

## Activate the virtual environment

From the project root. This environment is local to the repo. Do not change the system Python.

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
.venv\Scripts\activate.bat
```

macOS or Linux:

```bash
source .venv/bin/activate
```

If PowerShell blocks the activation script, run the virtual environment's Python by path instead:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Confirm the environment is the project one:

```powershell
python -c "import sys; print(sys.prefix)"
```

The printed path should end in `.venv`.

## Install dependencies

`pyproject.toml` is the dependency source of truth. Install the project and the test tools into the virtual environment:

```powershell
python -m pip install -e ".[dev]"
```

Phase 1 installs LangGraph, LangChain core, Pydantic, pydantic-settings, python-dotenv, pytest, and ruff. Provider SDKs are not installed. No API key is required.

Copy local settings when you want them:

```powershell
Copy-Item .env.example .env
```

`.env.example` contains no secrets. Leave `LLM_PROVIDER` unset.

## Run tests

```powershell
python -m pytest
```

Lint:

```powershell
python -m ruff check src tests scripts
```

## Run the sample check-in

```powershell
python scripts/run_checkin.py
```

The JSON result includes `"is_mock": true` and `"source": "deterministic_mock"`. That output is rule-based. It is not a language model.

## How the initial graph works

The orchestrator accepts one check-in dictionary and invokes this LangGraph workflow:

```text
START
  -> input_validation
       -> reflection_analysis   (only when input is valid)
            -> output_validation
                 -> END
       -> END                    (when input is invalid)
```

1. Input validation parses the payload with `CheckInInput`. A missing reflection or an out-of-range lifestyle value stops the graph.
2. Reflection analysis runs `analyze_reflection`. That function matches a fixed phrase list and lifestyle thresholds. It does not call an API.
3. Output validation parses `ReflectionAnalysis`, then runs the safety check. Suggestions must stay non-medical, and the disclaimer must state that this is not a diagnosis or treatment.
4. On success, the orchestrator stores the check-in in an in-memory list and returns a run record. The store is discarded when the process exits.

Invalid input is not stored.

## Mock implementations

| Component | Phase 1 behavior |
| --- | --- |
| Reflection analysis | Deterministic phrase and threshold rules |
| Recommendation text | Written by the same mock, not a separate model |
| Check-in storage | In-memory list |
| Historical memory | Returns `implemented: false` and no records |
| Pattern analysis | Returns `implemented: false` and no patterns |
| Evaluation | Records the node trace and mock flag. It does not score accuracy |
| LLM provider | Not selected and not called |

## What remains for Phase 2

Phase 2 should replace the mock analyzer with a real model call behind the same Pydantic contracts. Do not start it until the provider is chosen.

Suggested scope:

- Choose one LLM provider and add only that provider's SDK.
- Keep `CheckInInput` and a versioned analysis schema as the boundary.
- Add a prompt that returns structured, non-medical stress-awareness notes.
- Distinguish mock runs from model runs in `source` instead of hard-coding the mock source.
- Add a small evaluation set before making any accuracy claim.
- Keep PostgreSQL, pgvector, FastAPI, and the frontend out of that phase unless the scope is explicitly expanded.

## Useful commands

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check src tests scripts
python scripts/run_checkin.py
```
