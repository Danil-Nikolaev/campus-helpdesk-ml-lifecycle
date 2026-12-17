FROM python:3.12-slim

ARG RELEASE_DIR=runtime_models/release_v2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=docker \
    SERVICE_VERSION=0.2.0 \
    MODEL_PATH=/app/model/model.joblib \
    RELEASE_MANIFEST_PATH=/app/model/release_manifest.json \
    CONFIDENCE_THRESHOLD=0.55 \
    MAX_TEXT_LENGTH=1000

WORKDIR /app

COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt

COPY app/ ./app/
COPY ${RELEASE_DIR}/model.joblib /app/model/model.joblib
COPY ${RELEASE_DIR}/release_manifest.json /app/model/release_manifest.json

RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
