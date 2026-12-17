"""Environment-driven configuration for the FastAPI service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class ServiceConfig:
    app_env: str
    service_version: str
    model_path: Path
    release_manifest_path: Path
    confidence_threshold: float
    max_text_length: int
    log_file_path: Path | None


def load_config() -> ServiceConfig:
    log_path_raw = os.getenv("LOG_FILE_PATH", "").strip()
    return ServiceConfig(
        app_env=os.getenv("APP_ENV", "local"),
        service_version=os.getenv("SERVICE_VERSION", "0.2.0"),
        model_path=Path(os.getenv("MODEL_PATH", "runtime_models/release_v2/model.joblib")),
        release_manifest_path=Path(
            os.getenv("RELEASE_MANIFEST_PATH", "runtime_models/release_v2/release_manifest.json")
        ),
        confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.55")),
        max_text_length=int(os.getenv("MAX_TEXT_LENGTH", "1000")),
        log_file_path=Path(log_path_raw) if log_path_raw else None,
    )
