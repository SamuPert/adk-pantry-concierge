"""OpenTelemetry tracing, metrics, and trace-correlated structured JSON logging for ADK."""

from __future__ import annotations

import json
import logging
import os
import time
from collections import Counter
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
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

_active_tracer_provider: TracerProvider | None = None
_active_meter_provider: MeterProvider | None = None
_global_provider_set: bool = False
_metrics_snapshot: Counter[str] = Counter()


def _span_ids(span: Span | None) -> tuple[str | None, str | None]:
    if span is None:
        return None, None
    ctx = span.get_span_context()
    if not ctx or not ctx.is_valid:
        return None, None
    return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")


def _log_event(
    event: str,
    *,
    span: Span | None = None,
    invocation_id: str | None = None,
    **fields: Any,
) -> None:
    """Emit a privacy-safe, trace-correlated structured JSON log line (never raw prompts)."""
    trace_id, span_id = _span_ids(span)
    payload: dict[str, Any] = {
        "event": event,
        "invocation_id": invocation_id,
        "trace_id": trace_id,
        "span_id": span_id,
        **fields,
    }
    clean = {k: v for k, v in payload.items() if v is not None}
    logger.info(json.dumps(clean, sort_keys=True))


def get_metrics_snapshot() -> dict[str, int]:
    """Return a copy of in-process operational metric counters for /metrics and tests."""
    return dict(_metrics_snapshot)


def reset_metrics_snapshot() -> None:
    """Clear in-process metric counters (used by tests)."""
    _metrics_snapshot.clear()


def _get_active_tracer() -> trace.Tracer:
    if _active_tracer_provider is not None:
        return _active_tracer_provider.get_tracer("pantry_concierge")
    return trace.get_tracer("pantry_concierge")


def _get_active_meter() -> metrics.Meter:
    if _active_meter_provider is not None:
        return _active_meter_provider.get_meter("pantry_concierge")
    return metrics.get_meter("pantry_concierge")


def configure_telemetry(
    service_name: str | None = None,
    exporter: SpanExporter | None = None,
    *,
    force: bool = False,
) -> TracerProvider:
    """Configure OpenTelemetry tracing and metrics with explicit, OTLP, console, or no-op export."""
    global _active_tracer_provider, _active_meter_provider, _global_provider_set

    if _active_tracer_provider is not None and exporter is None and not force:
        return _active_tracer_provider

    name = service_name or os.getenv("OTEL_SERVICE_NAME", "adk-pantry-concierge")
    resource = Resource.create({"service.name": name})
    provider = TracerProvider(resource=resource)

    otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or os.getenv(
        "OTEL_EXPORTER_OTLP_ENDPOINT"
    )
    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    elif otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        endpoint = (
            otlp_endpoint
            if otlp_endpoint.rstrip("/").endswith("/v1/traces")
            else f"{otlp_endpoint.rstrip('/')}/v1/traces"
        )
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    elif os.getenv("PANTRY_CONSOLE_TRACES") == "1":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    metric_readers = []
    otlp_metrics_endpoint = os.getenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT") or os.getenv(
        "OTEL_EXPORTER_OTLP_ENDPOINT"
    )
    if exporter is None and otlp_metrics_endpoint:
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

        m_endpoint = (
            otlp_metrics_endpoint
            if otlp_metrics_endpoint.rstrip("/").endswith("/v1/metrics")
            else f"{otlp_metrics_endpoint.rstrip('/')}/v1/metrics"
        )
        metric_readers.append(
            PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=m_endpoint))
        )

    _active_tracer_provider = provider
    _active_meter_provider = MeterProvider(resource=resource, metric_readers=metric_readers)
    if not _global_provider_set:
        trace.set_tracer_provider(provider)
        metrics.set_meter_provider(_active_meter_provider)
        _global_provider_set = True
    return provider


def shutdown_telemetry() -> None:
    """Flush and shut down the active OpenTelemetry TracerProvider and MeterProvider."""
    global _active_tracer_provider, _active_meter_provider
    if _active_tracer_provider is not None:
        _active_tracer_provider.force_flush()
        _active_tracer_provider.shutdown()
        _active_tracer_provider = None
    if _active_meter_provider is not None:
        _active_meter_provider.shutdown()
        _active_meter_provider = None


class ConciergeObservabilityPlugin(BasePlugin):
    """ADK plugin emitting async-safe OpenTelemetry spans, metrics, and correlated JSON logs."""

    def __init__(self, name: str = "concierge_observability") -> None:
        super().__init__(name=name)
        self._agent_stacks: dict[str, list[tuple[str, Span, float]]] = {}
        self._model_spans: dict[tuple[str, str], list[tuple[Span, float]]] = {}
        self._tool_spans: dict[tuple[str, str], tuple[Span, float]] = {}
        self._bound_meter_provider: MeterProvider | None = None
        self._tool_counter: Any = None
        self._guardrail_counter: Any = None
        self._model_latency: Any = None
        self._token_counter: Any = None

    def _ensure_instruments(self) -> None:
        """Bind OTel metric instruments lazily to the active MeterProvider."""
        if self._tool_counter is not None and self._bound_meter_provider is _active_meter_provider:
            return
        meter = _get_active_meter()
        self._bound_meter_provider = _active_meter_provider
        self._tool_counter = meter.create_counter(
            "concierge.tool.calls", description="Total tool invocations"
        )
        self._guardrail_counter = meter.create_counter(
            "concierge.guardrail.blocks", description="Total guardrail blocks and warnings"
        )
        self._model_latency = meter.create_histogram(
            "concierge.model.latency_ms", unit="ms", description="LLM call latency in ms"
        )
        self._token_counter = meter.create_counter(
            "concierge.model.tokens", description="Total LLM input and output tokens"
        )

    @staticmethod
    def _tracer() -> trace.Tracer:
        return _get_active_tracer()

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
        _log_event(
            "agent.start", span=span, invocation_id=inv_id, agent=agent.name, status="started"
        )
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

        pop_idx = next(
            (idx for idx in range(len(stack) - 1, -1, -1) if stack[idx][0] == agent.name),
            len(stack) - 1,
        )
        _, span, started = stack.pop(pop_idx)
        if not stack:
            self._agent_stacks.pop(inv_id, None)

        guardrail_event = callback_context.state.get("temp:last_guardrail_event")
        self._ensure_instruments()
        # Close any model span short-circuited by a downstream before_model_callback.
        model_stack = self._model_spans.get((inv_id, agent.name))
        while model_stack:
            m_span, m_started = model_stack.pop()
            m_duration = round((time.perf_counter() - m_started) * 1000, 2)
            m_span.set_attribute("concierge.duration_ms", m_duration)
            status_label = "ok"
            if isinstance(guardrail_event, dict) and guardrail_event.get("type"):
                g_type = str(guardrail_event["type"])
                g_reason = str(guardrail_event.get("reason", "guardrail"))
                m_span.set_attribute("concierge.guardrail.blocked", True)
                m_span.set_attribute("concierge.guardrail.type", g_type)
                m_span.add_event("guardrail.blocked", {"type": g_type, "reason": g_reason})
                self._guardrail_counter.add(1, {"type": g_type})
                _metrics_snapshot["guardrail_blocks"] += 1
                status_label = "blocked"
            m_span.end()
            _log_event(
                "model.end",
                span=m_span,
                invocation_id=inv_id,
                agent=agent.name,
                status=status_label,
                duration_ms=m_duration,
            )
        if model_stack is not None and not model_stack:
            self._model_spans.pop((inv_id, agent.name), None)

        if (
            isinstance(guardrail_event, dict)
            and guardrail_event.get("type") == "output_allergen_warning"
        ):
            allergens = ",".join(str(a) for a in guardrail_event.get("allergens", []))
            span.set_attribute("concierge.guardrail.blocked", True)
            span.set_attribute("concierge.guardrail.type", "output_allergen_warning")
            span.add_event("guardrail.output_warning", {"allergens": allergens})
            self._guardrail_counter.add(1, {"type": "output_allergen_warning"})
            _metrics_snapshot["guardrail_blocks"] += 1

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        span.set_attribute("concierge.duration_ms", duration_ms)
        span.end()
        _log_event(
            "agent.end",
            span=span,
            invocation_id=inv_id,
            agent=agent.name,
            status="ok",
            duration_ms=duration_ms,
        )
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
        self._model_spans.setdefault((inv_id, agent_name), []).append((span, time.perf_counter()))
        _log_event(
            "model.start", span=span, invocation_id=inv_id, agent=agent_name, status="started"
        )
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> None:
        inv_id = callback_context.invocation_id
        key = (inv_id, callback_context.agent_name)
        model_stack = self._model_spans.get(key)
        if not model_stack:
            return None

        span, started = model_stack.pop()
        if not model_stack:
            self._model_spans.pop(key, None)

        self._ensure_instruments()
        usage = getattr(llm_response, "usage_metadata", None)
        if usage is not None:
            if getattr(usage, "prompt_token_count", None) is not None:
                in_tokens = int(usage.prompt_token_count)
                span.set_attribute("gen_ai.usage.input_tokens", in_tokens)
                self._token_counter.add(in_tokens, {"direction": "input"})
                _metrics_snapshot["input_tokens"] += in_tokens
            if getattr(usage, "candidates_token_count", None) is not None:
                out_tokens = int(usage.candidates_token_count)
                span.set_attribute("gen_ai.usage.output_tokens", out_tokens)
                self._token_counter.add(out_tokens, {"direction": "output"})
                _metrics_snapshot["output_tokens"] += out_tokens

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        span.set_attribute("concierge.duration_ms", duration_ms)
        self._model_latency.record(duration_ms, {"agent": callback_context.agent_name})
        _metrics_snapshot["model_calls"] += 1
        span.end()
        _log_event(
            "model.end",
            span=span,
            invocation_id=inv_id,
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
        key = (inv_id, callback_context.agent_name)
        model_stack = self._model_spans.get(key)
        if model_stack:
            span, started = model_stack.pop()
            if not model_stack:
                self._model_spans.pop(key, None)
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            span.set_attribute("concierge.duration_ms", duration_ms)
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, type(error).__name__))
            span.end()
            _metrics_snapshot["model_errors"] += 1
            _log_event(
                "model.error",
                span=span,
                invocation_id=inv_id,
                agent=callback_context.agent_name,
                status="error",
                duration_ms=duration_ms,
            )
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
        _log_event(
            "tool.start",
            span=span,
            invocation_id=inv_id,
            agent=tool_context.agent_name,
            tool=tool.name,
            status="started",
        )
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
        self._ensure_instruments()
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        status = str(result.get("status", "ok")) if isinstance(result, dict) else "ok"
        error_code = str(result.get("code", "")) if isinstance(result, dict) else ""

        span.set_attribute("concierge.tool.status", status)
        span.set_attribute("concierge.duration_ms", duration_ms)
        if status == "error" and error_code:
            span.set_attribute("concierge.tool.error_code", error_code)
            span.set_status(Status(StatusCode.ERROR, error_code))
            if "GUARDRAIL" in error_code:
                span.set_attribute("concierge.guardrail.blocked", True)
                span.add_event("guardrail.blocked", {"tool": tool.name, "code": error_code})
                self._guardrail_counter.add(1, {"type": error_code})
                _metrics_snapshot["guardrail_blocks"] += 1

        self._tool_counter.add(1, {"tool": tool.name, "status": status})
        _metrics_snapshot["tool_calls"] += 1
        span.end()
        _log_event(
            "tool.end",
            span=span,
            invocation_id=tool_context.invocation_id,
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
        self._ensure_instruments()
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        span.set_attribute("concierge.tool.status", "error")
        span.set_attribute("concierge.duration_ms", duration_ms)
        span.record_exception(error)
        span.set_status(Status(StatusCode.ERROR, type(error).__name__))
        self._tool_counter.add(1, {"tool": tool.name, "status": "error"})
        _metrics_snapshot["tool_errors"] += 1
        span.end()
        _log_event(
            "tool.error",
            span=span,
            invocation_id=tool_context.invocation_id,
            agent=tool_context.agent_name,
            tool=tool.name,
            status="error",
            duration_ms=duration_ms,
        )
        return None

    def _close_invocation_spans(self, inv_id: str, *, error: Exception | None = None) -> None:
        """Close any remaining open spans for an invocation (idempotent)."""
        status_label = "error" if error is not None else "ok"
        for key in [k for k in self._tool_spans if k[0] == inv_id]:
            span, started = self._tool_spans.pop(key)
            span.set_attribute(
                "concierge.duration_ms", round((time.perf_counter() - started) * 1000, 2)
            )
            if error is not None:
                span.record_exception(error)
                span.set_status(Status(StatusCode.ERROR, type(error).__name__))
            span.end()
        for key in [k for k in self._model_spans if k[0] == inv_id]:
            for span, started in reversed(self._model_spans.pop(key)):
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
            _log_event(
                "agent.end",
                span=span,
                invocation_id=inv_id,
                agent=agent_name,
                status=status_label,
                duration_ms=duration_ms,
            )

    async def after_run_callback(
        self,
        *,
        invocation_context: InvocationContext,
    ) -> None:
        """Flush any spans left open when an agent transfers or ends early."""
        self._close_invocation_spans(invocation_context.invocation_id)
        return None
