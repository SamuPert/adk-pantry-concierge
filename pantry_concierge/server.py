"""Production FastAPI + A2A HTTP server for adk-pantry-concierge."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from google.adk.cli.fast_api import get_fast_api_app

from pantry_concierge.telemetry import (
    configure_telemetry,
    get_metrics_snapshot,
    shutdown_telemetry,
)


def _default_sqlite_uris() -> tuple[str, str]:
    data_dir = Path(os.getenv("PANTRY_DATA_DIR", "/tmp/pantry_concierge_data"))  # noqa: S108
    data_dir.mkdir(parents=True, exist_ok=True)
    return (
        f"sqlite+aiosqlite:///{data_dir / 'sessions.db'}",
        f"sqlite:///{data_dir / 'memory.db'}",
    )


def create_server(
    *,
    session_service_uri: str | None = None,
    memory_service_uri: str | None = None,
    artifact_service_uri: str | None = None,
    enable_web_ui: bool | None = None,
    enable_a2a: bool | None = None,
    otel_to_cloud: bool | None = None,
) -> FastAPI:
    """Build the FastAPI server wrapping the ADK App with health, metrics, and A2A routes."""
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(message)s",
    )
    configure_telemetry()

    default_session_uri, default_memory_uri = _default_sqlite_uris()
    resolved_session = session_service_uri or os.getenv("SESSION_SERVICE_URI", default_session_uri)
    resolved_memory = memory_service_uri or os.getenv("MEMORY_SERVICE_URI", default_memory_uri)
    resolved_artifact = artifact_service_uri or os.getenv("ARTIFACT_SERVICE_URI", "memory://")
    resolved_web = (
        enable_web_ui
        if enable_web_ui is not None
        else os.getenv("PANTRY_ENABLE_WEB_UI", "false").lower() == "true"
    )
    resolved_a2a = (
        enable_a2a
        if enable_a2a is not None
        else os.getenv("PANTRY_ENABLE_A2A", "true").lower() == "true"
    )
    resolved_otel_to_cloud = (
        otel_to_cloud
        if otel_to_cloud is not None
        else os.getenv("PANTRY_OTEL_TO_CLOUD", "false").lower() == "true"
    )

    agents_dir = str(Path(__file__).resolve().parent.parent)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        shutdown_telemetry()

    server = get_fast_api_app(
        agents_dir=agents_dir,
        session_service_uri=resolved_session,
        memory_service_uri=resolved_memory,
        artifact_service_uri=resolved_artifact,
        use_local_storage=False,
        web=resolved_web,
        a2a=resolved_a2a,
        otel_to_cloud=resolved_otel_to_cloud,
        lifespan=lifespan,
    )

    @server.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "app": "pantry_concierge",
            "version": "0.2.0",
        }

    @server.get("/metrics")
    async def metrics_endpoint() -> dict[str, Any]:
        return {
            "service": os.getenv("OTEL_SERVICE_NAME", "adk-pantry-concierge"),
            "counters": get_metrics_snapshot(),
        }

    return server


app = create_server()
