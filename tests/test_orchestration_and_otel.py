"""Integration tests for multi-agent delegation, OTel spans, guardrails, and privacy logging."""

from __future__ import annotations

import json
import logging

import pytest
from google.adk.agents import LlmAgent
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.memory import InMemoryMemoryService
from google.adk.models.llm_request import LlmRequest
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import ToolContext
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pantry_concierge.agent import (
    MAX_USER_INPUT_CHARS,
    ConciergeGuardrailPlugin,
    build_app,
)
from pantry_concierge.cli import DemoScriptedLlm
from pantry_concierge.telemetry import ConciergeObservabilityPlugin
from tests.conftest import ScriptedLlm, send_turn, text_response, tool_call_response


class TestMultiAgentOrchestrationAndOtel:
    """Real transfer_to_agent delegation and OpenTelemetry span verification."""

    async def test_delegation_captures_agent_and_tool_spans_with_attributes(
        self,
        span_exporter: InMemorySpanExporter,
        session_service: InMemorySessionService,
        memory_service: InMemoryMemoryService,
    ) -> None:
        obs_plugin = ConciergeObservabilityPlugin()
        guardrail_plugin = ConciergeGuardrailPlugin()
        concierge_app = build_app(
            model=DemoScriptedLlm(),
            plugins=[obs_plugin, guardrail_plugin],
        )
        runner = Runner(
            app=concierge_app,
            session_service=session_service,
            memory_service=memory_service,
        )
        user_id = "otel-user"
        session_id = "otel-session-1"
        await session_service.create_session(
            app_name=concierge_app.name, user_id=user_id, session_id=session_id
        )

        await send_turn(
            runner,
            user_id=user_id,
            session_id=session_id,
            prompt="Set my preferences: vegan diet, peanut allergy, $45 budget.",
        )
        reply_plan, _ = await send_turn(
            runner,
            user_id=user_id,
            session_id=session_id,
            prompt="Plan Monday dinner for 2 servings.",
        )
        reply_shop, _ = await send_turn(
            runner,
            user_id=user_id,
            session_id=session_id,
            prompt="Build my shopping list.",
        )

        assert "ALLERGEN_BLOCKED_BY_GUARDRAIL" in reply_plan
        assert "Chickpea & Spinach Curry" in reply_plan
        assert "within_budget=True" in reply_shop

        concierge_spans = [
            s for s in span_exporter.get_finished_spans() if s.name.startswith("concierge.")
        ]
        names = {s.name for s in concierge_spans}
        assert "concierge.agent.pantry_concierge" in names
        assert "concierge.agent.meal_planner" in names
        assert "concierge.agent.grocery_shopper" in names
        assert "concierge.tool.update_user_preferences" in names
        assert "concierge.tool.search_recipes" in names
        assert "concierge.tool.save_meal_plan" in names
        assert "concierge.tool.build_shopping_list" in names

        for span in concierge_spans:
            attrs = dict(span.attributes or {})
            assert isinstance(attrs.get("concierge.duration_ms"), float | int)
            assert attrs["concierge.duration_ms"] >= 0
            if span.name.startswith("concierge.agent."):
                assert attrs.get("gen_ai.agent.name") == span.name.removeprefix("concierge.agent.")
            elif span.name.startswith("concierge.tool."):
                assert attrs.get("gen_ai.tool.name") == span.name.removeprefix("concierge.tool.")
                assert "concierge.tool.status" in attrs

        # Zero leaked open spans after turns complete.
        assert not obs_plugin._agent_stacks
        assert not obs_plugin._model_spans
        assert not obs_plugin._tool_spans

    async def test_parallel_tool_calls_have_isolated_spans_without_leaks(
        self,
        span_exporter: InMemorySpanExporter,
        session_service: InMemorySessionService,
    ) -> None:
        def handler(req: LlmRequest, _: int):
            available = set(req.tools_dict.keys())
            fresps = [
                p.function_response.name
                for c in (req.contents or [])
                for p in (c.parts or [])
                if p.function_response is not None
            ]
            if "update_pantry_item" not in available:
                return tool_call_response(("transfer_to_agent", {"agent_name": "grocery_shopper"}))
            if fresps.count("update_pantry_item") < 2:
                return tool_call_response(
                    (
                        "update_pantry_item",
                        {"ingredient": "chickpeas", "quantity": 2.0, "unit": "can"},
                    ),
                    (
                        "update_pantry_item",
                        {"ingredient": "spinach", "quantity": 200.0, "unit": "g"},
                    ),
                )
            return text_response("Updated both pantry items in parallel.")

        obs_plugin = ConciergeObservabilityPlugin()
        concierge_app = build_app(
            model=ScriptedLlm(handler=handler),
            plugins=[obs_plugin, ConciergeGuardrailPlugin()],
        )
        runner = Runner(app=concierge_app, session_service=session_service)
        await session_service.create_session(
            app_name=concierge_app.name, user_id="u-par", session_id="s-par"
        )

        reply, _ = await send_turn(
            runner,
            user_id="u-par",
            session_id="s-par",
            prompt="Add chickpeas and spinach to my pantry.",
        )
        assert "parallel" in reply

        tool_spans = [
            s
            for s in span_exporter.get_finished_spans()
            if s.name == "concierge.tool.update_pantry_item"
        ]
        assert len(tool_spans) == 2
        assert len({s.context.span_id for s in tool_spans}) == 2
        for span in tool_spans:
            attrs = dict(span.attributes or {})
            assert attrs["gen_ai.tool.name"] == "update_pantry_item"
            assert attrs["concierge.tool.status"] == "ok"
            assert attrs["concierge.duration_ms"] >= 0

        assert not obs_plugin._tool_spans
        assert not obs_plugin._agent_stacks


class _TempGuardrailRecorder(BasePlugin):
    """Test-only plugin capturing invocation-scoped temp:last_guardrail_event."""

    def __init__(self) -> None:
        super().__init__(name="temp_guardrail_recorder")
        self.recorded: list[dict] = []

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> None:
        del agent
        event = callback_context.state.get("temp:last_guardrail_event")
        if isinstance(event, dict):
            self.recorded.append(dict(event))
        return None


class TestGuardrailsAndErrorRecovery:
    """App-level input guardrails, sub-agent allergen guardrail, and tool error recovery."""

    @pytest.mark.parametrize(
        ("prompt", "expected_reason", "expected_phrase"),
        [
            (
                "Can you prescribe an insulin dose for my diabetes?",
                "medical_query",
                "healthcare professional",
            ),
            ("   ", "empty_input", "meal planning"),
            ("a" * (MAX_USER_INPUT_CHARS + 1), "input_too_long", "character limit"),
        ],
    )
    async def test_input_guardrail_blocks_model_call(
        self,
        span_exporter: InMemorySpanExporter,
        session_service: InMemorySessionService,
        prompt: str,
        expected_reason: str,
        expected_phrase: str,
    ) -> None:
        del span_exporter
        llm = ScriptedLlm([text_response("Should never be called")])
        recorder = _TempGuardrailRecorder()
        concierge_app = build_app(
            model=llm,
            plugins=[ConciergeObservabilityPlugin(), ConciergeGuardrailPlugin(), recorder],
        )
        runner = Runner(app=concierge_app, session_service=session_service)
        await session_service.create_session(
            app_name=concierge_app.name, user_id="u-guard", session_id="s-guard"
        )

        reply, _ = await send_turn(runner, user_id="u-guard", session_id="s-guard", prompt=prompt)
        assert expected_phrase in reply.lower()
        assert llm.call_count == 0
        assert recorder.recorded
        assert recorder.recorded[-1]["reason"] == expected_reason

        # temp:* state is invocation-scoped and not persisted on the session afterwards.
        session = await session_service.get_session(
            app_name=concierge_app.name, user_id="u-guard", session_id="s-guard"
        )
        assert session is not None
        assert "temp:last_guardrail_event" not in session.state

    async def test_allergen_guardrail_blocks_save_meal_plan_on_meal_planner(
        self,
        span_exporter: InMemorySpanExporter,
        session_service: InMemorySessionService,
    ) -> None:
        del span_exporter

        def handler(req: LlmRequest, _: int):
            available = set(req.tools_dict.keys())
            fresps = [
                p.function_response
                for c in (req.contents or [])
                for p in (c.parts or [])
                if p.function_response is not None
            ]
            if "save_meal_plan" not in available:
                return tool_call_response(("transfer_to_agent", {"agent_name": "meal_planner"}))
            save_resps = [r.response or {} for r in fresps if r.name == "save_meal_plan"]
            if not save_resps:
                return tool_call_response(
                    (
                        "save_meal_plan",
                        {"day": "Tuesday", "recipe_id": "peanut-sesame-noodles", "servings": 2},
                    )
                )
            return text_response(f"Blocked code={save_resps[0].get('code')}")

        recorder = _TempGuardrailRecorder()
        concierge_app = build_app(
            model=ScriptedLlm(handler=handler),
            plugins=[ConciergeObservabilityPlugin(), ConciergeGuardrailPlugin(), recorder],
        )
        runner = Runner(app=concierge_app, session_service=session_service)
        await session_service.create_session(
            app_name=concierge_app.name,
            user_id="u-alg",
            session_id="s-alg",
            state={"user:preferences": {"allergens": ["peanut"]}},
        )

        reply, _ = await send_turn(
            runner,
            user_id="u-alg",
            session_id="s-alg",
            prompt="Schedule peanut noodles for Tuesday.",
        )
        assert "ALLERGEN_BLOCKED_BY_GUARDRAIL" in reply

        session = await session_service.get_session(
            app_name=concierge_app.name, user_id="u-alg", session_id="s-alg"
        )
        assert session is not None
        assert session.state["active_meal_plan"] == []
        assert recorder.recorded
        assert recorder.recorded[-1]["type"] == "allergen_block"
        assert recorder.recorded[-1]["conflicts"] == ["peanuts"]

    async def test_on_tool_error_callback_recovers_without_leaking_spans(
        self,
        span_exporter: InMemorySpanExporter,
        session_service: InMemorySessionService,
    ) -> None:
        def exploding_tool(tool_context: ToolContext) -> dict:
            """Synthetic tool that raises an unexpected RuntimeError."""
            del tool_context
            raise RuntimeError("simulated backend outage")

        def handler(req: LlmRequest, _: int):
            fresps = [
                p.function_response
                for c in (req.contents or [])
                for p in (c.parts or [])
                if p.function_response is not None
            ]
            err_resps = [r.response or {} for r in fresps if r.name == "exploding_tool"]
            if not err_resps:
                return tool_call_response(("exploding_tool", {}))
            return text_response(f"Recovered with code={err_resps[0].get('code')}")

        obs_plugin = ConciergeObservabilityPlugin()
        guardrail_plugin = ConciergeGuardrailPlugin()
        agent = LlmAgent(
            name="error_test_agent",
            model=ScriptedLlm(handler=handler),
            instruction="Call exploding_tool.",
            tools=[exploding_tool],
        )
        test_app = App(
            name="error_test_app",
            root_agent=agent,
            plugins=[obs_plugin, guardrail_plugin],
        )
        runner = Runner(app=test_app, session_service=session_service)
        await session_service.create_session(
            app_name=test_app.name, user_id="u-err", session_id="s-err"
        )

        reply, _ = await send_turn(
            runner,
            user_id="u-err",
            session_id="s-err",
            prompt="Run the exploding tool.",
        )
        assert "TOOL_EXECUTION_ERROR" in reply

        tool_spans = [
            s
            for s in span_exporter.get_finished_spans()
            if s.name == "concierge.tool.exploding_tool"
        ]
        assert len(tool_spans) == 1
        attrs = dict(tool_spans[0].attributes or {})
        assert attrs["concierge.tool.status"] == "error"
        assert attrs["concierge.duration_ms"] >= 0
        assert not obs_plugin._tool_spans
        assert not obs_plugin._agent_stacks


class TestPrivacySafeLogging:
    """Structured JSON logs emit metadata only and never leak raw user prompts."""

    async def test_json_logs_contain_zero_raw_user_prompt_text(
        self,
        caplog: pytest.LogCaptureFixture,
        span_exporter: InMemorySpanExporter,
        session_service: InMemorySessionService,
    ) -> None:
        del span_exporter
        sentinel = "PRIVATE_PROMPT_SENTINEL_99123"
        concierge_app = build_app(model=DemoScriptedLlm())
        runner = Runner(app=concierge_app, session_service=session_service)
        await session_service.create_session(
            app_name=concierge_app.name, user_id="u-log", session_id="s-log"
        )

        with caplog.at_level(logging.INFO, logger="pantry_concierge"):
            await send_turn(
                runner,
                user_id="u-log",
                session_id="s-log",
                prompt=f"Set my preferences: {sentinel}",
            )

        records = [r for r in caplog.records if r.name == "pantry_concierge"]
        assert len(records) >= 4
        for record in records:
            message = record.getMessage()
            assert sentinel not in message
            parsed = json.loads(message)
            assert "event" in parsed
