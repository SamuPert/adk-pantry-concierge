# adk-pantry-concierge

A stateful, multi-agent **Meal & Pantry Concierge** built with [ADK-Python](https://github.com/google/adk-python).

## Problem & Solution

**Problem:** Busy households waste food and overspend on groceries because meal planning rarely balances dietary preferences, allergens, prep-time limits, current pantry stock, and weekly budget at the same time.

**Solution:** `adk-pantry-concierge` is a synthetic, offline-testable ADK-Python concierge with a production FastAPI + A2A serving surface, durable SQLite/Vertex persistence, closed-loop budget refinement, OpenTelemetry tracing & metrics, and Terraform + CI/CD automation:
1. Remembers dietary tags, canonicalized allergens (including sesame, tree nuts, shellfish, dairy, gluten, eggs, fish, and soy), prep-time limits, weekly budgets, and pantry stock across sessions (`user:` state + ADK `MemoryService` + `EventsCompactionConfig`).
2. Delegates recipe discovery and meal plan CRUD (with HITL confirmation on `clear_meal_plan`) to `meal_planner`, pantry inventory/shopping/artifact export to `grocery_shopper`, and iterative over-budget meal swapping to a deterministic `LoopAgent` (`budget_refiner`).
3. Enforces input guardrails (medical advice, prompt injection, length), tool-level allergen guardrails, and an `after_model_callback` output allergen safety guardrail across all agents.
4. Emits OpenTelemetry traces (with OTLP HTTP export), operational metrics, and trace-correlated privacy-safe JSON logs via an ADK `BasePlugin`.

## Architecture

```mermaid
flowchart TD
    U[User / HTTP / A2A / CLI] --> SRV[FastAPI + A2A Server<br/>/healthz, /metrics, /run_sse, /a2a]
    SRV --> APP[ADK App<br/>EventsCompactionConfig + ResumabilityConfig<br/>ConciergeObservabilityPlugin + ConciergeGuardrailPlugin]
    APP --> ROOT[pantry_concierge<br/>Root LlmAgent Coordinator]
    ROOT -->|meal discovery & CRUD| MP[meal_planner<br/>LlmAgent Sub-Agent]
    ROOT -->|pantry diff, budget & artifact| GS[grocery_shopper<br/>LlmAgent Sub-Agent]
    ROOT -->|over-budget swap loop| BR[budget_refiner<br/>LoopAgent max=3]
    BR --> BA[budget_auditor]
    BR --> BO[budget_optimizer]
    ROOT & MP & GS --> STATE[(ADK Session State + SQLite/Vertex)]
    APP -.->|root-turn non-refusal| MEM[(ADK MemoryService)]
    APP -.->|OTLP Spans + Metrics + Correlated JSON Logs| OTEL[(OpenTelemetry / Jaeger)]
```

## Rubric Mapping

| Criterion | Implementation | Key Files |
|---|---|---|
| **Tool & Interface Design** | Typed ADK tools (full meal-plan & pantry CRUD with `set`/`delta` modes, HITL `clear_meal_plan` confirmation, dietary-tag intersection, unit-weighted pantry match, unit-safe shopping aggregation, Markdown artifact export) + FastAPI/A2A HTTP server (`/healthz`, `/metrics`). | `pantry_concierge/catalog.py`, `pantry_concierge/tools.py`, `pantry_concierge/server.py` |
| **Context & Memory** | Durable SQLite-backed `DatabaseSessionService` & `SqliteMemoryService` (env-configurable), 3-tier ADK state (`user:*`, session, `temp:*`), `EventsCompactionConfig`, `ResumabilityConfig`, deduplicated root-turn memory writes, and `SafePreloadMemoryTool` across coordinator and sub-agents. | `pantry_concierge/agent.py`, `pantry_concierge/cli.py`, `pantry_concierge/server.py` |
| **Orchestration & Logic** | Root `pantry_concierge` delegating to `meal_planner`, `grocery_shopper`, and deterministic `budget_refiner` (`LoopAgent`), strategic role-based model routing (`PANTRY_FAST_MODEL` for routing/execution vs. `PANTRY_PLANNING_MODEL` for multi-constraint meal planning & budget optimization), explicit sub-agent handback instructions, input/tool/output guardrails, and an `adk eval` evaluation suite. | `pantry_concierge/agent.py`, `evals/concierge.evalset.json` |
| **Observability & Tracing** | `ConciergeObservabilityPlugin` emitting async-safe OTel spans (`gen_ai.*`, guardrail annotations), `MeterProvider` counters/histograms, `trace_id`/`span_id`-correlated JSON logs, OTLP HTTP export with clean shutdown flush, and local Jaeger `docker-compose.yml`. | `pantry_concierge/telemetry.py`, `docker-compose.yml` |
| **Infrastructure & CI/CD** | Multi-stage non-root `Dockerfile` with `HEALTHCHECK`, parameterized Terraform Cloud Run v2 + Secret Manager + least-privilege IAM stack, hardened `ci.yml` (`ruff`, `mypy`, `pip-audit`, coverage, Docker, `terraform validate`), and WIF-authenticated `cd.yml`. | `Dockerfile`, `infra/terraform/`, `.github/workflows/ci.yml`, `.github/workflows/cd.yml` |

## Quickstart

### 1. Install dependencies
```bash
uv sync --frozen --dev
```

### 2. Run the deterministic offline demo (no API key required)
```bash
uv run python -m pantry_concierge.cli --demo
```

### 3. Run tests, lint, type-check, and format checks
```bash
uv run pytest --cov=pantry_concierge --cov-fail-under=80
uv run ruff check .
uv run ruff format --check .
uv run mypy pantry_concierge
```

### 4. Run the production HTTP + A2A server (or local Jaeger observability stack)
```bash
cp .env.example .env
# Set GEMINI_API_KEY in .env (or GOOGLE_GENAI_USE_VERTEXAI=TRUE)
set -a && source .env && set +a
uv run uvicorn pantry_concierge.server:app --host 0.0.0.0 --port 8080

# Or start the server + local Jaeger OTLP collector:
docker compose up --build
# Jaeger UI: http://localhost:16686 | Health: http://localhost:8080/healthz
```

### 5. Run live CLI or ADK evaluation suite
```bash
set -a && source .env && set +a
uv run python -m pantry_concierge.cli --prompt "Plan a quick vegan dinner under $40"
uv run adk eval pantry_concierge evals/concierge.evalset.json --config_file_path evals/test_config.json
```
