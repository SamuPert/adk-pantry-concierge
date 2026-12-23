"""Command-line interface with 100% offline --demo mode and live Gemini mode."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.memory import InMemoryMemoryService
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pantry_concierge.agent import build_app
from pantry_concierge.telemetry import configure_telemetry


def _tool_call_response(*calls: tuple[str, dict[str, Any]]) -> LlmResponse:
    parts = [types.Part(function_call=types.FunctionCall(name=n, args=a)) for n, a in calls]
    return LlmResponse(content=types.Content(role="model", parts=parts))


def _text_response(text: str) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=[types.Part.from_text(text=text)]))


def _turn_slice(llm_request: LlmRequest) -> tuple[str, list[types.FunctionResponse], bool]:
    """Extract latest user prompt, current-turn tool responses, and preloaded memory flag."""
    contents = llm_request.contents or []
    has_memory = False
    last_user_idx = -1
    last_user_text = ""

    for idx, content in enumerate(contents):
        if content.role != "user" or not content.parts:
            continue
        texts = [p.text for p in content.parts if p.text]
        joined = "\n".join(texts).strip()
        if "<PAST_CONVERSATIONS>" in joined:
            has_memory = True
            continue
        if (
            not joined
            or joined.startswith("For context:")
            or "<<<BEGIN_SYSTEM_INSTRUCTION>>>" in joined
        ):
            continue
        last_user_idx = idx
        last_user_text = joined

    responses: list[types.FunctionResponse] = []
    if last_user_idx >= 0:
        for content in contents[last_user_idx + 1 :]:
            for part in content.parts or []:
                if part.function_response is not None:
                    responses.append(part.function_response)
    return last_user_text, responses, has_memory


class DemoScriptedLlm(BaseLlm):
    """Deterministic offline BaseLlm driving the multi-agent --demo workflow."""

    model: str = "demo-scripted-llm"

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        del stream
        user_text, responses, has_memory = _turn_slice(llm_request)
        lower = user_text.lower()
        available_tools = set(llm_request.tools_dict.keys())
        responded_names = [r.name for r in responses if r.name]

        # Turn 1: Save preferences on coordinator, then transfer to grocery_shopper for pantry.
        if "set my preferences" in lower:
            if "update_user_preferences" in available_tools and (
                "update_user_preferences" not in responded_names
            ):
                yield _tool_call_response(
                    (
                        "update_user_preferences",
                        {
                            "dietary_tags": ["vegan"],
                            "allergens": ["peanut"],
                            "weekly_budget_usd": 45.0,
                        },
                    )
                )
                return
            if "update_pantry_item" not in available_tools:
                yield _tool_call_response(("transfer_to_agent", {"agent_name": "grocery_shopper"}))
                return
            if "update_pantry_item" not in responded_names:
                yield _tool_call_response(
                    (
                        "update_pantry_item",
                        {"ingredient": "chickpeas", "quantity": 2.0, "unit": "can"},
                    ),
                    (
                        "update_pantry_item",
                        {"ingredient": "brown rice", "quantity": 200.0, "unit": "g"},
                    ),
                )
                return
            yield _text_response(
                "Saved your preferences (vegan, peanut allergy, $45.00 weekly budget) "
                "and stocked your pantry with 2 cans of chickpeas and 200g of brown rice."
            )
            return

        # Turn 2: Delegate to meal_planner, search, trigger allergen block, recover safely.
        if "plan monday dinner" in lower:
            if "save_meal_plan" not in available_tools:
                yield _tool_call_response(("transfer_to_agent", {"agent_name": "meal_planner"}))
                return
            if "search_recipes" not in responded_names:
                yield _tool_call_response(("search_recipes", {"dietary_tag": "vegan"}))
                return
            save_responses = [r.response or {} for r in responses if r.name == "save_meal_plan"]
            if not save_responses:
                yield _tool_call_response(
                    (
                        "save_meal_plan",
                        {
                            "day": "Monday",
                            "recipe_id": "peanut-sesame-noodles",
                            "servings": 2,
                        },
                    )
                )
                return
            if len(save_responses) == 1 and save_responses[0].get("status") == "error":
                yield _tool_call_response(
                    (
                        "save_meal_plan",
                        {
                            "day": "Monday",
                            "recipe_id": "chickpea-spinach-curry",
                            "servings": 2,
                        },
                    )
                )
                return
            code = save_responses[0].get("code", "UNKNOWN")
            yield _text_response(
                f"Spicy Peanut Sesame Noodles was blocked ({code}) due to your peanut allergy. "
                "Scheduled Quick Chickpea & Spinach Curry for Monday (2 servings) instead."
            )
            return

        # Turn 3: Delegate to grocery_shopper and compute shopping list + budget status.
        if "shopping list" in lower:
            if "build_shopping_list" not in available_tools:
                yield _tool_call_response(("transfer_to_agent", {"agent_name": "grocery_shopper"}))
                return
            shop_responses = [
                r.response or {} for r in responses if r.name == "build_shopping_list"
            ]
            if not shop_responses:
                yield _tool_call_response(("build_shopping_list", {}))
                return
            result = shop_responses[-1]
            item_list = ", ".join(
                f"{item['ingredient']} ({item['needed_qty']} {item['unit']})"
                for item in result.get("items", [])
            )
            yield _text_response(
                f"Shopping list: {item_list}. Estimated total: "
                f"${result.get('total_estimated_usd', 0.0):.2f} "
                f"(budget: ${result.get('weekly_budget_usd', 0.0):.2f}, "
                f"within_budget={result.get('within_budget')})."
            )
            return

        # Turn 4: Fresh session cross-session memory recall.
        if "remember" in lower:
            if has_memory:
                yield _text_response(
                    "From our previous session memory: you follow a vegan diet, have a peanut "
                    "allergy, and keep a $45.00 weekly grocery budget."
                )
            else:
                yield _text_response("No prior session memory was found.")
            return

        yield _text_response("I am ready to help with your meal plan, pantry, and grocery budget.")


async def _send_turn(
    runner: Runner,
    *,
    user_id: str,
    session_id: str,
    prompt: str,
) -> str:
    content = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    final_parts: list[str] = []
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=content,
    ):
        if event.is_final_response() and event.content and event.content.parts:
            text = "".join(part.text for part in event.content.parts if part.text)
            if text:
                final_parts.append(text)
    return "\n".join(final_parts).strip()


async def run_demo() -> int:
    """Run the 100% offline deterministic concierge demo with OTel span reporting."""
    exporter = InMemorySpanExporter()
    configure_telemetry(exporter=exporter, force=True)

    session_service = InMemorySessionService()
    memory_service = InMemoryMemoryService()
    demo_app = build_app(model=DemoScriptedLlm())
    runner = Runner(
        app=demo_app,
        session_service=session_service,
        memory_service=memory_service,
    )

    user_id = "demo-user"
    session_1 = "demo-session-1"
    session_2 = "demo-session-2"
    await session_service.create_session(
        app_name=demo_app.name, user_id=user_id, session_id=session_1
    )
    await session_service.create_session(
        app_name=demo_app.name, user_id=user_id, session_id=session_2
    )

    turns = [
        (
            session_1,
            "Set my preferences: vegan diet, peanut allergy, $45 weekly budget, "
            "and record 2 cans of chickpeas and 200g brown rice in my pantry.",
        ),
        (
            session_1,
            "Plan Monday dinner for 2 servings. Try spicy peanut noodles first, "
            "otherwise pick a safe vegan option.",
        ),
        (
            session_1,
            "Build my shopping list and check my weekly budget.",
        ),
        (
            session_2,
            "What do you remember about my peanut allergy, vegan preferences, and weekly budget?",
        ),
    ]

    print("=== adk-pantry-concierge Offline Demo ===")
    for idx, (sid, prompt) in enumerate(turns, start=1):
        print(f"\n[Turn {idx} | session={sid}]")
        print(f"User: {prompt}")
        reply = await _send_turn(runner, user_id=user_id, session_id=sid, prompt=prompt)
        print(f"Concierge: {reply}")

    spans = exporter.get_finished_spans()
    print(f"\n=== Captured OpenTelemetry Spans ({len(spans)}) ===")
    for span in spans:
        attrs = dict(span.attributes or {})
        dur = attrs.get("concierge.duration_ms", "-")
        status = attrs.get("concierge.tool.status", "")
        suffix = f" status={status}" if status else ""
        print(f"  - {span.name} ({dur} ms){suffix}")
    return 0


async def run_live(prompt: str | None) -> int:
    """Run the concierge against live Gemini (requires GEMINI_API_KEY)."""
    if not os.getenv("GEMINI_API_KEY"):
        print(
            "Error: GEMINI_API_KEY is not set. Export GEMINI_API_KEY for live mode, "
            "or run with --demo for the offline deterministic walkthrough.",
            file=sys.stderr,
        )
        return 1

    configure_telemetry()
    session_service = InMemorySessionService()
    memory_service = InMemoryMemoryService()
    live_app = build_app()
    runner = Runner(
        app=live_app,
        session_service=session_service,
        memory_service=memory_service,
    )

    user_id = "cli-user"
    session_id = "cli-session-1"
    await session_service.create_session(
        app_name=live_app.name, user_id=user_id, session_id=session_id
    )

    if prompt is not None:
        reply = await _send_turn(runner, user_id=user_id, session_id=session_id, prompt=prompt)
        print(reply)
        return 0

    print("adk-pantry-concierge live CLI (type 'exit' or Ctrl-D to quit)")
    while True:
        try:
            line = input("\nYou: ").strip()
        except EOFError:
            break
        if not line or line.lower() in {"exit", "quit"}:
            break
        reply = await _send_turn(runner, user_id=user_id, session_id=session_id, prompt=line)
        print(f"Concierge: {reply}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for adk-pantry-concierge."""
    parser = argparse.ArgumentParser(description="adk-pantry-concierge CLI")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the 100% offline scripted multi-agent demo with OTel span output.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Send a single prompt in live Gemini mode (requires GEMINI_API_KEY).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(message)s",
    )
    if args.demo:
        return asyncio.run(run_demo())
    return asyncio.run(run_live(args.prompt))


if __name__ == "__main__":
    raise SystemExit(main())
