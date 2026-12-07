FROM python:3.13-slim AS app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    POETRY_VIRTUALENVS_CREATE=false \
    HF_HOME=/cache/hf \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    TOKENIZERS_PARALLELISM=false \
    RAG_DATA_DIR=/data

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir poetry==2.3.2
COPY pyproject.toml poetry.lock ./
RUN --mount=type=cache,target=/root/.cache/pypoetry \
    poetry install --only main --no-root --no-interaction
COPY README.md ./
COPY hybrid_rag ./hybrid_rag
RUN poetry install --only-root --no-interaction \
    && useradd --create-home --uid 1000 app \
    && mkdir -p /data /cache \
    && chown -R app:app /data /cache
USER app
EXPOSE 8000 8501
CMD ["rag-api", "--host=0.0.0.0"]

FROM app AS inference
USER root
RUN --mount=type=cache,target=/root/.cache/pypoetry \
    poetry install --only main,inference --no-root --no-interaction
USER app
EXPOSE 8001
CMD ["e5-serve", "--host=0.0.0.0"]
