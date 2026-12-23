"""OpenTelemetry tracing and privacy-safe structured JSON logging for ADK."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.trace import Span, Status, StatusCode, set_span_in_context

logger = logging.getLogger("pantry_concierge")


def _log_event(event: str, **fields: Any) -> None:
    """Emit a privacy-safe structured JSON log line (metadata only, never raw prompts)."""
    payload = {"event": event, **{k: v for k, v in fields.items() if v is not None}}
    logger.info(json.dumps(payload, sort_keys=True))


def configure_telemetry(
    service_name: str | None = None,
    exporter: SpanExporter | None = None,
    *,
    force: bool = False,
) -> TracerProvider:
    """Configure OpenTelemetry tracing with explicit, OTLP, console, or no-op exporter."""
    existing = trace.get_tracer_provider()
    if isinstance(existing, TracerProvider) and exporter is None and not force:
        return existing

    name = service_name or os.getenv("OTEL_SERVICE_NAME", "adk-pantry-concierge")
    provider = TracerProvider(resource=Resource.create({"service.name": name}))

    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    elif os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        except ImportError:
            logger.warning(
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT is set, but "
                "opentelemetry-exporter-otlp-proto-http is not installed."
            )
    elif os.getenv("PANTRY_CONSOLE_TRACES") == "1":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    # ponytail: OTel blocks overriding an existing global TracerProvider;
    # set_tracer_provider covers first init, and _TRACER_PROVIDER reset handles forced test setup.
    if force or exporter is not None:
        trace._TRACER_PROVIDER = provider  # type: ignore[attr-defined]  # noqa: SLF001
    else:
        trace.set_tracer_provider(provider)
    return provider


class ConciergeObservabilityPlugin(BasePlugin):
    """ADK plugin emitting async-safe OpenTelemetry spans and structured JSON logs."""

    def __init__(self, name: str = "concierge_observability") -> None:
        super().__init__(name=name)
        # Keyed per invocation so concurrent async turns and parallel tool calls never collide.
        self._agent_stacks: dict[str, list[tuple[str, Span, float]]] = {}
        self._model_spans: dict[tuple[str, str], tuple[Span, float]] = {}
        self._tool_spans: dict[tuple[str, str], tuple[Span, float]] = {}

    @staticmethod
    def _tracer() -> trace.Tracer:
        return trace.get_tracer("pantry_concierge")

    def _parent_context(self, invocation_id: str) -> Any | None:
        stack = self._agent_stacks.get(invocation_id)
        return set_span_in_context(stack[-1][1]) if stack else None

    @staticmethod
    def _tool_key(tool: BaseTool, tool_context: ToolContext) -> tuple[str, str]:
        call_id = tool_context.function_call_id or f"{tool.name}:{id(tool_context)}"
        return (tool_context.invocation_id, call_id)

    async def before_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> None:
        inv_id = callback_context.invocation_id
        span = self._tracer().start_span(
            f"concierge.agent.{agent.name}",
            context=self._parent_context(inv_id),
            attributes={
                "gen_ai.agent.name": agent.name,
                "concierge.invocation_id": inv_id,
            },
        )
        self._agent_stacks.setdefault(inv_id, []).append((agent.name, span, time.perf_counter()))
        _log_event("agent.start", agent=agent.name, status="started")
        return None

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> None:
        inv_id = callback_context.invocation_id
        stack = self._agent_stacks.get(inv_id)
        if not stack:
            return None

        # Pop the matching agent span from the top of the stack (or nearest match if unwound).
        pop_idx = next(
            (idx for idx in range(len(stack) - 1, -1, -1) if stack[idx][0] == agent.name),
            len(stack) - 1,
        )
        _, span, started = stack.pop(pop_idx)
        if not stack:
            self._agent_stacks.pop(inv_id, None)

        # Close any model span short-circuited by a downstream before_model_callback.
        dangling_model = self._model_spans.pop((inv_id, agent.name), None)
        if dangling_model is not None:
            m_span, m_started = dangling_model
            m_span.set_attribute(
                "concierge.duration_ms", round((time.perf_counter() - m_started) * 1000, 2)
            )
            m_span.end()

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        span.set_attribute("concierge.duration_ms", duration_ms)
        span.end()
        _log_event("agent.end", agent=agent.name, status="ok", duration_ms=duration_ms)
        return None

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> None:
        inv_id = callback_context.invocation_id
        agent_name = callback_context.agent_name
        attrs: dict[str, Any] = {"gen_ai.agent.name": agent_name}
        if getattr(llm_request, "model", None):
            attrs["gen_ai.request.model"] = str(llm_request.model)
        span = self._tracer().start_span(
            "concierge.model.call",
            context=self._parent_context(inv_id),
            attributes=attrs,
        )
        self._model_spans[(inv_id, agent_name)] = (span, time.perf_counter())
        _log_event("model.start", agent=agent_name, status="started")
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> None:
        key = (callback_context.invocation_id, callback_context.agent_name)
        entry = self._model_spans.pop(key, None)
        if entry is None:
            return None

        span, started = entry
        usage = getattr(llm_response, "usage_metadata", None)
        if usage is not None:
            if getattr(usage, "prompt_token_count", None) is not None:
                span.set_attribute("gen_ai.usage.input_tokens", int(usage.prompt_token_count))
            if getattr(usage, "candidates_token_count", None) is not None:
                span.set_attribute("gen_ai.usage.output_tokens", int(usage.candidates_token_count))
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        span.set_attribute("concierge.duration_ms", duration_ms)
        span.end()
        _log_event(
            "model.end",
            agent=callback_context.agent_name,
            status="ok",
            duration_ms=duration_ms,
        )
        return None

    async def on_model_error_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
        error: Exception,
    ) -> None:
        inv_id = callback_context.invocation_id
        entry = self._model_spans.pop((inv_id, callback_context.agent_name), None)
        if entry is not None:
            span, started = entry
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            span.set_attribute("concierge.duration_ms", duration_ms)
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, type(error).__name__))
            span.end()
            _log_event(
                "model.error",
                agent=callback_context.agent_name,
                status="error",
                duration_ms=duration_ms,
            )
        # ADK aborts without after_agent/after_run on unhandled model errors; unwind open spans.
        self._close_invocation_spans(inv_id, error=error)
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> None:
        inv_id = tool_context.invocation_id
        span = self._tracer().start_span(
            f"concierge.tool.{tool.name}",
            context=self._parent_context(inv_id),
            attributes={"gen_ai.tool.name": tool.name},
        )
        self._tool_spans[self._tool_key(tool, tool_context)] = (span, time.perf_counter())
        _log_event("tool.start", agent=tool_context.agent_name, tool=tool.name, status="started")
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> None:
        entry = self._tool_spans.pop(self._tool_key(tool, tool_context), None)
        if entry is None:
            return None

        span, started = entry
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        status = str(result.get("status", "ok")) if isinstance(result, dict) else "ok"
        span.set_attribute("concierge.tool.status", status)
        span.set_attribute("concierge.duration_ms", duration_ms)
        span.end()
        _log_event(
            "tool.end",
            agent=tool_context.agent_name,
            tool=tool.name,
            status=status,
            duration_ms=duration_ms,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> None:
        entry = self._tool_spans.pop(self._tool_key(tool, tool_context), None)
        if entry is None:
            return None

        span, started = entry
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        span.set_attribute("concierge.tool.status", "error")
        span.set_attribute("concierge.duration_ms", duration_ms)
        span.record_exception(error)
        span.set_status(Status(StatusCode.ERROR, type(error).__name__))
        span.end()
        _log_event(
            "tool.error",
            agent=tool_context.agent_name,
            tool=tool.name,
            status="error",
            duration_ms=duration_ms,
        )
        return None

    def _close_invocation_spans(self, inv_id: str, *, error: Exception | None = None) -> None:
        """Close any remaining open spans for an invocation (idempotent)."""
        status_label = "error" if error is not None else "ok"
        for store in (self._tool_spans, self._model_spans):
            for key in [k for k in store if k[0] == inv_id]:
                span, started = store.pop(key)
                span.set_attribute(
                    "concierge.duration_ms", round((time.perf_counter() - started) * 1000, 2)
                )
                if error is not None:
                    span.record_exception(error)
                    span.set_status(Status(StatusCode.ERROR, type(error).__name__))
                span.end()
        for agent_name, span, started in reversed(self._agent_stacks.pop(inv_id, [])):
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            span.set_attribute("concierge.duration_ms", duration_ms)
            if error is not None:
                span.record_exception(error)
                span.set_status(Status(StatusCode.ERROR, type(error).__name__))
            span.end()
            _log_event("agent.end", agent=agent_name, status=status_label, duration_ms=duration_ms)

    async def after_run_callback(
        self,
        *,
        invocation_context: InvocationContext,
    ) -> None:
        """Flush any spans left open when an agent transfers or ends early."""
        self._close_invocation_spans(invocation_context.invocation_id)
        return None
