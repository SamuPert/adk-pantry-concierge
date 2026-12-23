FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.10.6 /uv /uvx /usr/local/bin/

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_CACHE_DIR=/tmp/uv-cache

COPY pyproject.toml uv.lock ./
COPY pantry_concierge ./pantry_concierge

RUN uv sync --frozen --no-dev \
    && useradd --create-home --shell /bin/sh appuser \
    && chown -R appuser:appuser /app

USER appuser

CMD [".venv/bin/python", "-m", "pantry_concierge.cli", "--demo"]
