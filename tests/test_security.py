"""Security, input-limit and privacy (no PII/raw text in logs) tests."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import ServiceConfig
from app.main import create_app
from tests.test_api import _sample_bundle


def test_oversized_payload_rejected_before_inference(tmp_path: Path) -> None:
    bundle, pipe = _sample_bundle()
    log_path = tmp_path / "sec.jsonl"
    cfg = ServiceConfig(
        app_env="test",
        service_version="0.2.0",
        model_path=tmp_path / "unused.joblib",
        release_manifest_path=tmp_path / "unused.json",
        confidence_threshold=0.55,
        max_text_length=1000,
        log_file_path=log_path,
    )
    app = create_app(config=cfg, loaded_model=bundle)

    with TestClient(app) as client:
        huge_text = "проблема с доступом " * 120
        resp = client.post("/predict", json={"text": huge_text})
        assert resp.status_code == 422
        assert resp.json()["error_code"] == "text_too_long"
        assert pipe.predict_proba.call_count == 0


def test_injection_and_control_chars_rejected(tmp_path: Path) -> None:
    bundle, pipe = _sample_bundle()
    cfg = ServiceConfig(
        app_env="test",
        service_version="0.2.0",
        model_path=tmp_path / "unused.joblib",
        release_manifest_path=tmp_path / "unused.json",
        confidence_threshold=0.55,
        max_text_length=1000,
        log_file_path=tmp_path / "sec.jsonl",
    )
    app = create_app(config=cfg, loaded_model=bundle)

    malicious_inputs = [
        "'; DROP TABLE tickets; -- !!!",
        "<script>alert('xss')</script> заявка",
        "Нормальный текст с null байтом \x00 внутри",
    ]
    with TestClient(app) as client:
        for payload in malicious_inputs:
            resp = client.post("/predict", json={"text": payload})
            assert resp.status_code == 422
            assert resp.json()["error_code"] in {"suspicious_input", "control_characters"}
        assert pipe.predict_proba.call_count == 0


def test_logs_never_contain_raw_text_or_pii(tmp_path: Path) -> None:
    bundle, _ = _sample_bundle()
    log_path = tmp_path / "privacy.jsonl"
    cfg = ServiceConfig(
        app_env="test",
        service_version="0.2.0",
        model_path=tmp_path / "unused.joblib",
        release_manifest_path=tmp_path / "unused.json",
        confidence_threshold=0.55,
        max_text_length=1000,
        log_file_path=log_path,
    )
    app = create_app(config=cfg, loaded_model=bundle)

    secret_email = "student.ivanov@example.org"
    secret_phone = "+79995551122"
    raw_text = f"Не работает вход в LMS, свяжитесь по {secret_email} или {secret_phone}"

    with TestClient(app) as client:
        resp = client.post("/predict", json={"text": raw_text})
        assert resp.status_code == 200

    log_raw = log_path.read_text(encoding="utf-8")
    assert secret_email not in log_raw
    assert secret_phone not in log_raw
    assert "Не работает вход" not in log_raw

    entry = json.loads(log_raw.splitlines()[-1])
    assert entry["request_id"] == resp.json()["request_id"]
    assert entry["model_version"] == "2.0.0-candidate"
    assert entry["status_code"] == 200
    assert entry["input_chars"] == len(raw_text)
