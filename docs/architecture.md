# TriggerLens architecture

TriggerLens Phase 1 is a single LangGraph workflow behind one orchestrator. It turns a daily reflection and optional lifestyle context into a structured, non-medical stress-awareness note.

The product does not diagnose or treat. Phase 1 also does not call a language model. The analysis node is a deterministic mock so the contracts, safety checks, and tests exist before a provider is selected.

## Information flow

```text
check-in payload
    -> TriggerLens Orchestrator
        -> Input Validation
            invalid -> END
            valid   -> Reflection Analysis (deterministic mock)
                        -> Output Validation
                            schema + safety failure -> END
                            success -> in-memory Check-in Storage
    -> Run record
```

Historical memory retrieval and pattern analysis are not on this path. They exist as stubs that report themselves as unimplemented. Recommendation text is produced inside the mock analysis step. There is no second agent.

```mermaid
flowchart TD
  payload[Check-in payload]
  orchestrator[TriggerLens Orchestrator]
  inputNode[Input Validation]
  analysisNode[Reflection Analysis mock]
  outputNode[Output Validation and Safety]
  store[In-memory Check-in Storage]
  record[Run record]
  memoryStub[Historical Memory stub]
  patternStub[Pattern Analysis stub]

  payload --> orchestrator
  orchestrator --> inputNode
  inputNode -->|valid| analysisNode
  inputNode -->|invalid| record
  analysisNode --> outputNode
  outputNode -->|complete| store
  outputNode --> record
  memoryStub -.->|not called in Phase 1| orchestrator
  patternStub -.->|not called in Phase 1| orchestrator
```

## Components

### 1. TriggerLens Orchestrator

`src/triggerlens/agents/orchestrator.py`

The orchestrator is the only entry point. It builds the typed graph state, invokes the compiled graph, stores a successful result, and returns `OrchestratorResult`. It does not route between multiple agents.

### 2. Reflection Analysis

`src/triggerlens/services/reflection_analysis.py`

`analyze_reflection` reads the validated text and lifestyle fields. It looks for a fixed set of phrases such as "overwhelm", "deadline", and "tired", and it applies thresholds for short sleep, high screen time, and high workload. The same function writes themes, an explanation, and practical suggestions.

This is not an AI model. Every result sets `is_mock` to true and `source` to `deterministic_mock`.

### 3. Data Validation

`src/triggerlens/schemas/checkin.py` and the `input_validation` node.

`CheckInInput` requires a non-blank reflection of at most 5000 characters. Lifestyle fields are optional:

| Field | Rule |
| --- | --- |
| `sleep_hours` | number from 0 through 24, or omitted |
| `screen_time_hours` | number from 0 through 24, or omitted |
| `workload` | `low`, `moderate`, `high`, or omitted |

Unknown fields are rejected. The graph stops on the first invalid payload and does not analyze or store it.

### 4. Check-in Storage Tool

`src/triggerlens/tools/checkin_storage.py`

`InMemoryCheckInStore` appends a validated check-in and its analysis to a list on the orchestrator. Data lives only for that process. PostgreSQL is not connected.

### 5. Historical Memory Retrieval

`src/triggerlens/memory/retrieval.py`

`HistoricalMemoryRetriever.retrieve` accepts the future query arguments and returns `implemented: false` with an empty record list. It does not open a database or a vector index.

### 6. Pattern Analysis Tool

`src/triggerlens/tools/pattern_analysis.py`

`PatternAnalysisTool.analyze` returns `implemented: false`. Phase 1 does not compare the current check-in with earlier ones, so it cannot describe a personal trend.

### 7. Recommendation Generation

Suggestions are a field on `ReflectionAnalysis`, filled by the mock analyzer. Examples are a longer sleep window, a screen break, or naming the most pressing task. They are lifestyle reflections, not treatment plans.

A later phase can replace the writer of this field without adding another agent. The output schema and safety check stay in front of the caller.

### 8. Safety Validation

`src/triggerlens/safety/validation.py`, called by the `output_validation` node.

The node first parses `ReflectionAnalysis`. It then rejects explanations or suggestions that contain medical-advice language such as diagnosis, prescription, medication, or a treatment plan. The disclaimer must be exactly:

`This is a stress-awareness reflection, not a medical diagnosis or treatment.`

Phase 1 also rejects any analysis whose source is not the deterministic mock.

### 9. Evaluation and Observability

`src/triggerlens/services/observability.py`

Each run produces a `RunRecord` with the final status, whether output passed validation, the node trace, whether the mock analyzer was used, and an error count. That is a trace of the workflow. It is not an accuracy evaluation. No quality claim is made for the mock or for a future model.

Logging level can be set with `LOG_LEVEL`. The sample script configures logging from that setting.

## Graph state

`TriggerLensState` is a `TypedDict`. Nodes return partial updates. Pydantic models are stored as plain dictionaries:

- `raw_input`
- `validated_input`
- `analysis`
- `validation_errors`
- `output_errors`
- `output_valid`
- `status`
- `trace`

`status` moves through `received`, `validated` or `invalid_input`, `analyzed`, then `complete` or `invalid_output`.

## What is intentionally absent

- React or any other frontend
- FastAPI or other HTTP endpoints
- Authentication and user accounts
- PostgreSQL and pgvector
- Model-provider SDKs and API keys
- Trained or fine-tuned models
- A multi-agent topology
