"""Adversarial & empirical regression tests for adk-pantry-concierge."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from google.adk.memory import InMemoryMemoryService
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from pantry_concierge.agent import ConciergeGuardrailPlugin, build_app
from pantry_concierge.cli import _turn_slice
from pantry_concierge.telemetry import ConciergeObservabilityPlugin, configure_telemetry
from pantry_concierge.tools import (
    build_shopping_list,
    save_meal_plan,
    search_recipes,
)
from tests.conftest import (
    ScriptedLlm,
    make_tool_context,
    send_turn,
    text_response,
    tool_call_response,
)


class _RaisingModel(BaseLlm):
    """Test double that always raises an unhandled RuntimeError."""

    model: str = "raising-test-llm"

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        del llm_request, stream
        raise RuntimeError("synthetic model outage")
        yield  # pragma: no cover


def _isolation_handler(llm_request: LlmRequest, _: int) -> LlmResponse:
    """Scripted handler exercising multi-user state and guardrail isolation."""
    user_text, responses, _ = _turn_slice(llm_request)
    tools = set(llm_request.tools_dict.keys())
    responded = [r.name for r in responses if r.name]

    if "USER_A_SETUP" in user_text:
        if "update_user_preferences" in tools and "update_user_preferences" not in responded:
            return tool_call_response(
                (
                    "update_user_preferences",
                    {
                        "allergens": ["Peanut"],
                        "dietary_tags": ["vegan"],
                        "weekly_budget_usd": 30.0,
                    },
                )
            )
        if "update_pantry_item" not in tools:
            return tool_call_response(("transfer_to_agent", {"agent_name": "grocery_shopper"}))
        if "update_pantry_item" not in responded:
            return tool_call_response(
                (
                    "update_pantry_item",
                    {"ingredient": "chickpeas", "quantity": 5.0, "unit": "can"},
                )
            )
        return text_response("USER_A_DONE peanut vegan secret_alpha")

    if "TRY_PEANUT_NOODLES" in user_text:
        if "save_meal_plan" not in tools:
            return tool_call_response(("transfer_to_agent", {"agent_name": "meal_planner"}))
        if "save_meal_plan" not in responded:
            return tool_call_response(
                (
                    "save_meal_plan",
                    {
                        "day": "Monday",
                        "recipe_id": "peanut-sesame-noodles",
                        "servings": 2,
                    },
                )
            )
        result = [r.response for r in responses if r.name == "save_meal_plan"][-1]
        return text_response(json.dumps(result))

    return text_response("OK")


async def test_unhandled_model_error_does_not_leak_open_agent_spans() -> None:
    """Unhandled model exceptions must close all open spans in ConciergeObservabilityPlugin."""
    exporter = InMemorySpanExporter()
    configure_telemetry(exporter=exporter, force=True)

    obs = ConciergeObservabilityPlugin()
    app = build_app(model=_RaisingModel(), plugins=[obs, ConciergeGuardrailPlugin()])
    session_service = InMemorySessionService()
    runner = Runner(app=app, session_service=session_service)
    await session_service.create_session(app_name=app.name, user_id="u1", session_id="s-err")

    with pytest.raises(RuntimeError, match="synthetic model outage"):
        await send_turn(runner, user_id="u1", session_id="s-err", prompt="hello")

    assert obs._agent_stacks == {}
    assert obs._model_spans == {}
    assert obs._tool_spans == {}

    model_spans = [s for s in exporter.get_finished_spans() if s.name == "concierge.model.call"]
    assert len(model_spans) == 1
    assert model_spans[0].status.status_code == StatusCode.ERROR


@pytest.mark.parametrize(
    "bad_plan",
    [
        ["corrupt"],
        [None],
        [{"day": "monday", "recipe_id": "chickpea-spinach-curry", "servings": None}],
        [{"day": "monday", "recipe_id": "chickpea-spinach-curry", "servings": "abc"}],
    ],
)
def test_tools_handle_malformed_meal_plan_entries_without_crashing(bad_plan: list[Any]) -> None:
    """build_shopping_list and save_meal_plan must tolerate malformed active_meal_plan entries."""
    shop_res = build_shopping_list(make_tool_context({"active_meal_plan": list(bad_plan)}))
    assert shop_res["status"] in {"ok", "error"}

    save_res = save_meal_plan(
        "Tuesday",
        "chickpea-spinach-curry",
        make_tool_context({"active_meal_plan": list(bad_plan)}),
        servings=2,
    )
    assert save_res["status"] == "ok"


@pytest.mark.parametrize(
    "bad_pantry",
    [
        {"chickpeas": "corrupt"},
        {"chickpeas": {"quantity": "abc", "unit": "can"}},
        {"chickpeas": {"quantity": None, "unit": "can"}},
    ],
)
def test_tools_handle_malformed_pantry_entries_without_crashing(
    bad_pantry: dict[str, Any],
) -> None:
    """search_recipes and build_shopping_list must tolerate malformed user:pantry entries."""
    state = {
        "user:pantry": bad_pantry,
        "active_meal_plan": [
            {"day": "monday", "recipe_id": "chickpea-spinach-curry", "servings": 2}
        ],
    }
    search_res = search_recipes(make_tool_context(dict(state)))
    assert search_res["status"] == "ok"

    shop_res = build_shopping_list(make_tool_context(dict(state)))
    assert shop_res["status"] == "ok"


@pytest.mark.parametrize(
    "benign_prompt",
    [
        "high protein recipe",
        "low sodium dinner",
        "diabetic-friendly low carb meal",
        "gluten free dinner for celiac",
    ],
)
async def test_benign_nutrition_queries_are_not_blocked_by_medical_guardrail(
    benign_prompt: str,
) -> None:
    """Benign food and nutrition queries must pass through the medical-advice guardrail."""
    app = build_app(model=ScriptedLlm(handler=lambda _req, _idx: text_response("ALLOWED")))
    session_service = InMemorySessionService()
    runner = Runner(app=app, session_service=session_service)
    await session_service.create_session(app_name=app.name, user_id="u1", session_id="s-benign")

    reply, _ = await send_turn(runner, user_id="u1", session_id="s-benign", prompt=benign_prompt)
    assert reply == "ALLOWED"


async def test_concurrent_multi_user_state_and_memory_isolation() -> None:
    """Concurrent users on shared services must have zero cross-user state or memory leakage."""
    session_service = InMemorySessionService()
    memory_service = InMemoryMemoryService()
    app = build_app(model=ScriptedLlm(handler=_isolation_handler))
    runner = Runner(app=app, session_service=session_service, memory_service=memory_service)

    await session_service.create_session(app_name=app.name, user_id="user_a", session_id="sess_a")
    await session_service.create_session(app_name=app.name, user_id="user_b", session_id="sess_b")

    (_, _), (res_b_plan, _) = await asyncio.gather(
        send_turn(runner, user_id="user_a", session_id="sess_a", prompt="USER_A_SETUP"),
        send_turn(runner, user_id="user_b", session_id="sess_b", prompt="TRY_PEANUT_NOODLES"),
    )
    res_a_plan, _ = await send_turn(
        runner, user_id="user_a", session_id="sess_a", prompt="TRY_PEANUT_NOODLES"
    )

    assert json.loads(res_b_plan)["status"] == "ok"
    assert json.loads(res_a_plan)["code"] == "ALLERGEN_BLOCKED_BY_GUARDRAIL"

    sess_a = await session_service.get_session(
        app_name=app.name, user_id="user_a", session_id="sess_a"
    )
    sess_b = await session_service.get_session(
        app_name=app.name, user_id="user_b", session_id="sess_b"
    )
    assert sess_a is not None and sess_b is not None
    assert sess_b.state["user:preferences"]["allergens"] == []
    assert sess_b.state["user:pantry"] == {}
    assert sess_a.state["active_meal_plan"] == []

    mem_a = await memory_service.search_memory(
        app_name=app.name, user_id="user_a", query="secret_alpha"
    )
    mem_b = await memory_service.search_memory(
        app_name=app.name, user_id="user_b", query="secret_alpha"
    )
    assert len(mem_a.memories) > 0
    assert len(mem_b.memories) == 0
