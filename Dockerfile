# Serves the API and the exported site on one port. Secrets are passed at run time only.

# Stage 1: export the Next.js site
FROM node:22-alpine AS site
WORKDIR /src/web
ENV NEXT_TELEMETRY_DISABLED=1

COPY web/package.json web/package-lock.json ./
RUN npm ci

# The site reads the benchmark results from ../data at build time
COPY data/benchmark/results/ /src/data/benchmark/results/
COPY web/ ./
RUN npm run build

# Stage 2: API and site
FROM python:3.12-slim-trixie AS runtime
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

RUN useradd --create-home --uid 10001 app
WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MALLOC_ARENA_MAX=2 \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    EMBEDDING_BACKEND=tfidf \
    CORPUS_PATH=/app/data/sample_corpus/corpus.jsonl \
    MODELS_DIR=/app/data/models \
    VECTOR_INDEX_DIR=/app/data/index \
    COST_LOG_PATH=/app/logs/cost_log.jsonl \
    RAG_ROUTER_STATIC_DIR=/app/web/out

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

COPY README.md LICENSE ./
COPY src/ ./src/
RUN uv sync --frozen --no-dev --no-editable --no-cache

COPY data/sample_corpus/ ./data/sample_corpus/
COPY data/models/ ./data/models/
# The app rewrites a stale index and appends to the cost log, so the runtime user owns both
RUN install -d -o app -g app data/index logs

USER app
RUN rag-router ingest --backend tfidf

COPY --from=site /src/web/out ./web/out

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + (os.environ.get('PORT') or '8000') + '/api/health', timeout=8)"]

CMD ["sh", "-c", "exec uvicorn rag_router.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
