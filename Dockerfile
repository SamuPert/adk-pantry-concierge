# Stage 1: Resolve and install locked dependencies into /app/.venv
FROM python:3.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.10.6 /uv /usr/local/bin/uv

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Install third-party dependencies first for optimal Docker layer caching.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy application source and install the project non-editably into .venv.
COPY pantry_concierge ./pantry_concierge
RUN uv sync --frozen --no-dev --no-editable

# Stage 2: Minimal non-root runtime image (no uv binary, no build tooling)
FROM python:3.11-slim AS runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    PORT=8080

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/pantry_concierge /app/pantry_concierge

RUN useradd --create-home --shell /bin/sh appuser \
    && mkdir -p /tmp/pantry_concierge_data \
    && chown -R appuser:appuser /app /tmp/pantry_concierge_data

USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)" || exit 1

CMD ["uvicorn", "pantry_concierge.server:app", "--host", "0.0.0.0", "--port", "8080"]
