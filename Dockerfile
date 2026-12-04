# CogNyx gateway. Non-root, locked dependencies, no network needed at startup in replay mode.
# Build from the repo root:  docker build -t cognyx-gateway:local .
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.13 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app/backend
COPY backend/pyproject.toml backend/uv.lock ./
# --frozen: install exactly what uv.lock pins, never re-resolve. --no-dev: no test tooling.
RUN uv sync --frozen --no-dev --no-install-project

FROM python:3.12-slim
RUN useradd --system --uid 10001 --home-dir /nonexistent --no-create-home --shell /usr/sbin/nologin cognyx \
    && mkdir -p /data && chown 10001:10001 /data
WORKDIR /app/backend
COPY --from=build /app/backend/.venv /app/backend/.venv
COPY backend/app ./app
COPY data /app/data
COPY frontend /app/frontend
ENV PATH="/app/backend/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    COGNYX_EXECUTION_MODE=replay \
    COGNYX_LEDGER_PATH=/data/ledger.sqlite
USER 10001:10001
EXPOSE 8800
VOLUME ["/data"]
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8800/health/live', timeout=2)"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8800"]
