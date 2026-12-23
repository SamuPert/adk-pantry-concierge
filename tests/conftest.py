"""Shared pytest fixtures and lightweight offline helpers for adk-pantry-concierge."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from types import SimpleNamespace
from typing import Any

import pytest
from google.adk.memory import InMemoryMemoryService
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import PrivateAttr

from pantry_concierge.cli import _text_response as text_response
from pantry_concierge.cli import _tool_call_response as tool_call_response
from pantry_concierge.telemetry import configure_telemetry

__all__ = [
    "ScriptedLlm",
    "make_tool_context",
    "send_turn",
    "text_response",
    "tool_call_response",
]


def make_tool_context(state: dict[str, Any] | None = None) -> Any:
    """Create a minimal ToolContext-like object backed by a plain state dict."""
    return SimpleNamespace(state={} if state is None else state)


class ScriptedLlm(BaseLlm):
    """Deterministic offline BaseLlm driven by a response queue or handler callable."""

    model: str = "test-scripted-llm"
    _handler: Callable[[LlmRequest, int], LlmResponse] | None = PrivateAttr(default=None)
    _queue: list[LlmResponse] = PrivateAttr(default_factory=list)
    _calls: list[LlmRequest] = PrivateAttr(default_factory=list)

    def __init__(
        self,
        responses: list[LlmResponse] | None = None,
        *,
        handler: Callable[[LlmRequest, int], LlmResponse] | None = None,
    ) -> None:
        super().__init__()
        self._queue = list(responses or [])
        self._handler = handler
        self._calls = []

    @property
    def call_count(self) -> int:
        return len(self._calls)

    @property
    def requests(self) -> list[LlmRequest]:
        return list(self._calls)

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        del stream
        idx = len(self._calls)
        self._calls.append(llm_request)
        if self._handler is not None:
            yield self._handler(llm_request, idx)
            return
        if idx < len(self._queue):
            yield self._queue[idx]
            return
        yield text_response("done")


async def send_turn(
    runner: Runner,
    *,
    user_id: str,
    session_id: str,
    prompt: str,
) -> tuple[str, list[Any]]:
    """Run one user turn and return (final_text, all_events)."""
    content = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    events: list[Any] = []
    final_parts: list[str] = []
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=content,
    ):
        events.append(event)
        if event.is_final_response() and event.content and event.content.parts:
            text = "".join(part.text for part in event.content.parts if part.text)
            if text:
                final_parts.append(text)
    return "\n".join(final_parts).strip(), events


@pytest.fixture
def span_exporter() -> InMemorySpanExporter:
    """Provide a fresh InMemorySpanExporter wired into OpenTelemetry."""
    exporter = InMemorySpanExporter()
    configure_telemetry(exporter=exporter, force=True)
    return exporter


@pytest.fixture
def session_service() -> InMemorySessionService:
    """Provide a fresh ADK InMemorySessionService."""
    return InMemorySessionService()


@pytest.fixture
def memory_service() -> InMemoryMemoryService:
    """Provide a fresh ADK InMemoryMemoryService."""
    return InMemoryMemoryService()
