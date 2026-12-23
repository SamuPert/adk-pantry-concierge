# adk-pantry-concierge

A stateful, multi-agent **Meal & Pantry Concierge** built with [ADK-Python](https://github.com/google/adk-python).

## Problem & Solution

**Problem:** Busy households waste food and overspend on groceries because meal planning rarely balances dietary preferences, allergens, prep-time limits, current pantry stock, and weekly budget at the same time.

**Solution:** `adk-pantry-concierge` is a synthetic, offline-testable ADK-Python concierge that:
1. Remembers dietary tags, canonicalized allergens, prep-time ceilings, weekly budgets, and pantry stock across sessions (`user:` state + ADK `MemoryService`).
2. Delegates recipe discovery and meal scheduling to a specialized `meal_planner` sub-agent while deterministically blocking allergen conflicts at both the `App` guardrail and tool boundaries.
3. Delegates pantry diffing and budget validation to a specialized `grocery_shopper` sub-agent, warning explicitly on unit mismatches.
4. Emits OpenTelemetry spans and privacy-safe structured JSON logs via an ADK `BasePlugin`.

## Architecture

```mermaid
flowchart TD
    U[User / CLI / ADK Web] --> APP[ADK App<br/>ConciergeObservabilityPlugin + ConciergeGuardrailPlugin]
    APP --> ROOT[pantry_concierge<br/>Root LlmAgent Coordinator<br/>+ PreloadMemoryTool]
    ROOT -->|delegates meal discovery & planning| MP[meal_planner<br/>LlmAgent Sub-Agent]
    ROOT -->|delegates pantry diff & budgeting| GS[grocery_shopper<br/>LlmAgent Sub-Agent]
    ROOT --> T1[get_user_preferences<br/>update_user_preferences]
    MP --> T2[search_recipes, get_pantry_items<br/>save_meal_plan]
    GS --> T3[build_shopping_list, update_pantry_item<br/>get_pantry_items]
    T1 & T2 & T3 --> STATE[(ADK Session State<br/>user:* / session / temp:*)]
    APP -.->|after_agent_callback| MEM[(ADK MemoryService)]
    APP -.->|OTel Spans + JSON Logs| OTEL[(OpenTelemetry Exporter<br/>InMemory / Console / OTLP)]
```

## Rubric Mapping

| Criterion | Implementation | Key Files |
|---|---|---|
| **Tool & Interface Design** | Typed ADK function tools with Pydantic boundary validation, canonicalized allergen aliases, structured error dicts (no unhandled domain exceptions), relevance floor (`NO_RECIPES_FOUND`), and unit-mismatch warnings. | `pantry_concierge/catalog.py`, `pantry_concierge/tools.py` |
| **Context & Memory** | Scoped ADK state (`user:preferences`, `user:pantry`, session `active_meal_plan`, `temp:last_guardrail_event`), automatic session-to-memory persistence via `after_agent_callback`, and null-safe `PreloadMemoryTool`. | `pantry_concierge/tools.py`, `pantry_concierge/agent.py` |
| **Orchestration & Logic** | Root `pantry_concierge` coordinator delegating to `meal_planner` and `grocery_shopper` sub-agents, `static_instruction` + dynamic state `instruction`, and `App`-level `ConciergeGuardrailPlugin` (allergen, medical-advice, input-length, and tool-error guardrails). | `pantry_concierge/agent.py`, `pantry_concierge/cli.py` |
| **Observability & Tracing** | `ConciergeObservabilityPlugin` emitting async-safe, parallel-tool-safe OpenTelemetry spans (`concierge.agent.*`, `concierge.tool.*`, `concierge.model.call`) with `gen_ai.*` attributes plus privacy-safe JSON logs. | `pantry_concierge/telemetry.py` |
| **Infrastructure & CI/CD** | Locked `uv` environment (`pyproject.toml`, `uv.lock`), Ruff linting/formatting, offline `pytest` suite, non-root `Dockerfile`, and GitHub Actions CI with container smoke test. | `pyproject.toml`, `Dockerfile`, `.github/workflows/ci.yml` |

## Quickstart

### 1. Install dependencies
```bash
uv sync --frozen --dev
```

### 2. Run the deterministic offline demo (no API key required)
```bash
uv run python -m pantry_concierge.cli --demo
```

### 3. Run tests, lint, and format checks
```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

### 4. Run live with Gemini or ADK Web
```bash
cp .env.example .env
# Set GEMINI_API_KEY in .env
set -a && source .env && set +a
uv run python -m pantry_concierge.cli --prompt "Plan a quick vegan dinner under $40"
uv run adk web .
```

### 5. Run with Docker
```bash
docker build -t adk-pantry-concierge .
docker run --rm adk-pantry-concierge
```
