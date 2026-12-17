"""FastAPI service for campus helpdesk ticket routing."""

from __future__ import annotations

from contextlib import asynccontextmanager
from time import perf_counter
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.config import ServiceConfig, load_config
from app.model_loader import LoadedModel, load_model_bundle
from app.monitoring import ServiceMonitor
from app.validation import validate_ticket_text


class PredictRequest(BaseModel):
    text: str = Field(..., description="Текст обращения в сервисдеск вуза")


class PredictResponse(BaseModel):
    category: str
    confidence: float
    needs_human_review: bool
    probabilities: dict[str, float]
    model_version: str
    release_id: str
    git_commit: str
    request_id: str
    processing_ms: float


def create_app(
    config: ServiceConfig | None = None,
    loaded_model: LoadedModel | None = None,
) -> FastAPI:
    cfg = config or load_config()
    monitor = ServiceMonitor(log_file_path=cfg.log_file_path)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if loaded_model is not None:
            application.state.model = loaded_model
        else:
            try:
                application.state.model = load_model_bundle(
                    model_path=cfg.model_path,
                    manifest_path=cfg.release_manifest_path,
                )
            except FileNotFoundError:
                application.state.model = None
        yield

    application = FastAPI(
        title="Campus Helpdesk Ticket Router",
        version=cfg.service_version,
        lifespan=lifespan,
    )
    application.state.config = cfg
    application.state.monitor = monitor
    application.state.model = loaded_model

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        request_id = uuid4().hex[:12]
        manifest = application.state.model.manifest if application.state.model else None
        monitor.record_request(
            request_id=request_id,
            endpoint=request.url.path,
            status_code=422,
            latency_ms=0.0,
            manifest=manifest,
            error_code="schema_validation_error",
        )
        return JSONResponse(
            status_code=422,
            content={
                "error_code": "schema_validation_error",
                "detail": "Некорректная схема запроса: ожидается JSON со строковым полем text",
                "request_id": request_id,
            },
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        request_id = uuid4().hex[:12]
        manifest = application.state.model.manifest if application.state.model else None
        monitor.record_request(
            request_id=request_id,
            endpoint=request.url.path,
            status_code=500,
            latency_ms=0.0,
            manifest=manifest,
            error_code="internal_error",
        )
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "internal_error",
                "detail": "Внутренняя ошибка сервиса",
                "request_id": request_id,
            },
        )

    @application.get("/health")
    def health() -> JSONResponse:
        model: LoadedModel | None = application.state.model
        if model is None:
            return JSONResponse(
                status_code=503,
                content={"status": "unavailable", "model_loaded": False, "release_id": None},
            )
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "model_loaded": True,
                "release_id": model.manifest.get("release_id"),
                "model_version": model.manifest.get("model_version"),
            },
        )

    @application.get("/version")
    def version() -> JSONResponse:
        model: LoadedModel | None = application.state.model
        manifest = model.manifest if model else {}
        return JSONResponse(
            status_code=200,
            content={
                "service_version": cfg.service_version,
                "app_env": cfg.app_env,
                "release_id": manifest.get("release_id", "unloaded"),
                "profile": manifest.get("profile", "unloaded"),
                "model_version": manifest.get("model_version", "unloaded"),
                "feature_version": manifest.get("feature_version", "unloaded"),
                "registry_model_name": manifest.get("registry_model_name", "unloaded"),
                "registry_version": manifest.get("registry_version", "unloaded"),
                "registry_alias": manifest.get("registry_alias", "unloaded"),
                "mlflow_run_id": manifest.get("mlflow_run_id", "unloaded"),
                "git_commit": manifest.get("git_commit", "unloaded"),
                "data_version": manifest.get("data_version", "unloaded"),
                "eval_version": manifest.get("eval_version", "unloaded"),
                "confidence_threshold": cfg.confidence_threshold,
            },
        )

    @application.get("/metrics")
    def metrics() -> dict[str, Any]:
        return monitor.summary()

    @application.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest):
        started = perf_counter()
        request_id = uuid4().hex[:12]
        model: LoadedModel | None = application.state.model
        manifest = model.manifest if model else None

        validation = validate_ticket_text(payload.text, max_length=cfg.max_text_length)
        if not validation.is_valid:
            latency_ms = round((perf_counter() - started) * 1000, 3)
            monitor.record_request(
                request_id=request_id,
                endpoint="/predict",
                status_code=422,
                latency_ms=latency_ms,
                manifest=manifest,
                input_chars=len(payload.text),
                error_code=validation.error_code,
            )
            return JSONResponse(
                status_code=422,
                content={
                    "error_code": validation.error_code,
                    "detail": validation.error_message,
                    "request_id": request_id,
                },
            )

        if model is None:
            latency_ms = round((perf_counter() - started) * 1000, 3)
            monitor.record_request(
                request_id=request_id,
                endpoint="/predict",
                status_code=503,
                latency_ms=latency_ms,
                manifest=None,
                input_chars=len(validation.cleaned_text),
                error_code="model_not_loaded",
            )
            return JSONResponse(
                status_code=503,
                content={
                    "error_code": "model_not_loaded",
                    "detail": "Модель не загружена",
                    "request_id": request_id,
                },
            )

        result = model.predict(
            cleaned_text=validation.cleaned_text,
            confidence_threshold=cfg.confidence_threshold,
        )
        latency_ms = round((perf_counter() - started) * 1000, 3)

        monitor.record_request(
            request_id=request_id,
            endpoint="/predict",
            status_code=200,
            latency_ms=latency_ms,
            manifest=model.manifest,
            input_chars=len(validation.cleaned_text),
            predicted_category=result["category"],
            confidence=result["confidence"],
            needs_human_review=result["needs_human_review"],
        )

        return PredictResponse(
            category=result["category"],
            confidence=result["confidence"],
            needs_human_review=result["needs_human_review"],
            probabilities=result["probabilities"],
            model_version=str(model.manifest.get("model_version", "unknown")),
            release_id=str(model.manifest.get("release_id", "unknown")),
            git_commit=str(model.manifest.get("git_commit", "unknown")),
            request_id=request_id,
            processing_ms=latency_ms,
        )

    return application


app = create_app()
