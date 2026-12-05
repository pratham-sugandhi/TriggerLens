# Decision records

## ADR-001: One LangGraph workflow

Phase 1 uses LangGraph as the workflow runtime and keeps a single graph:

`START -> input validation -> reflection analysis -> output validation -> END`

Invalid input branches to `END` before analysis. A multi-agent design is not justified while one check-in has one analysis step.

The orchestrator in `agents/` is the application entry point. Graph nodes stay free of storage so they can be tested without the orchestrator.

## ADR-002: Typed state, Pydantic boundaries

Graph state is a `TypedDict` because LangGraph nodes return partial updates. Check-in input, analysis, stored records, safety reports, and orchestrator results are Pydantic models.

Analysis is stored in state with `model_dump()` so the state stays JSON-compatible for a future checkpointer. Nodes re-validate those dictionaries before use.

`ReflectionAnalysis.source` is the literal `deterministic_mock` in this phase. A model result cannot satisfy the schema until that contract is deliberately widened.

## ADR-003: No provider SDK yet

The LLM provider is not selected. Dependencies stop at `langgraph` and `langchain-core`. No OpenAI, Anthropic, Google, or other provider package is installed, and the repo does not contain an API key.

Settings leave `llm_provider` empty. `.env.example` documents that choice.

## ADR-004: Deterministic mock analysis

`services/reflection_analysis.py` is a rule table, not a model. Phrase matches and lifestyle thresholds produce the same structured note every time. The explanation text says it is a deterministic reading, and the payload sets `is_mock` to true.

Recommendations are generated in that same function. A separate recommendation agent would add a second model call that Phase 1 cannot make.

## ADR-005: Safety sits on the output node

Schema validation and the non-medical safety check both run in `output_validation`. A payload can be structurally valid and still be rejected when suggestions contain diagnosis or medication language. The graph then ends with `invalid_output` and the orchestrator does not store it.

The safety list is a guardrail for this product boundary. It is not a clinical review.

## ADR-006: In-memory storage and explicit stubs

PostgreSQL and pgvector are planned, not connected. Completed check-ins go to `InMemoryCheckInStore`, which is lost when the process exits.

Historical retrieval and pattern analysis return `implemented: false`. An empty insight list without that flag could be mistaken for "no pattern was found".

## ADR-007: Local virtual environment only

Dependencies install into `.venv` in the project. Global and conda Python installations are left unchanged. `pyproject.toml` is the source of truth; pytest and ruff are optional `dev` dependencies.

## ADR-008: Observability without an accuracy score

`RunRecord` stores status, validation, the node trace, the mock flag, and an error count. Phase 1 has no labeled evaluation set, so the project does not report precision, recall, or model quality.

## Deferred

- LLM provider and prompt
- Widening `ReflectionAnalysis.source` for real model output
- An evaluation set and any accuracy claim
- PostgreSQL persistence and pgvector retrieval
- HTTP API, authentication, and frontend
