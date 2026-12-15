# Policy Query API image. Embedding and reranker models are baked in at build time so
# containers start without downloading anything and can run with no internet egress
# except the LLM endpoint.
FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MODEL_CACHE_DIR=/opt/models
WORKDIR /app

FROM base AS build
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --prefix=/install .

FROM base AS runtime
COPY --from=build /install /usr/local
RUN useradd --system --uid 10001 --home /app rag \
    && mkdir -p /opt/models /app/data/uploads && chown -R rag /opt/models /app
USER rag
# Download models once into the image.
RUN python -c "from rag.config import Settings; from rag.services import Services; \
s = Services(Settings(_env_file=None)); s.embedder; s.reranker"
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "rag.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
