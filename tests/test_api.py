"""API contract tests: /health, /version, /predict (valid, invalid, error handling)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import ServiceConfig
from app.main import create_app
from app.model_loader import LoadedModel


class _FakePipeline:
    classes_ = np.array(["academic_docs", "billing_grants", "campus_facility", "it_access"])

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.predict_proba = MagicMock(side_effect=self._predict_proba)

    def _predict_proba(self, texts: list[str]) -> np.ndarray:
        if self.fail:
            raise RuntimeError("Simulated inference failure")
        return np.array([[0.05, 0.05, 0.05, 0.85]])


def _make_client(tmp_path: Path, loaded_model: LoadedModel | None) -> TestClient:
    cfg = ServiceConfig(
        app_env="test",
        service_version="0.2.0",
        model_path=tmp_path / "unused.joblib",
        release_manifest_path=tmp_path / "unused.json",
        confidence_threshold=0.55,
        max_text_length=1000,
        log_file_path=tmp_path / "requests.jsonl",
    )
    app = create_app(config=cfg, loaded_model=loaded_model)
    return TestClient(app, raise_server_exceptions=False)


def _sample_bundle(fail: bool = False) -> tuple[LoadedModel, _FakePipeline]:
    pipe = _FakePipeline(fail=fail)
    manifest = {
        "release_id": "release_v2",
        "profile": "candidate",
        "model_version": "2.0.0-candidate",
        "feature_version": "tfidf_word_char_wb_v2",
        "registry_model_name": "helpdesk_ticket_router",
        "registry_version": "2",
        "registry_alias": "production",
        "mlflow_run_id": "test_run_123",
        "git_commit": "abc1234",
        "data_version": "v1.0.0",
        "eval_version": "v1.0.0",
    }
    return LoadedModel(pipeline=pipe, classes=list(pipe.classes_), manifest=manifest), pipe


def test_health_and_version_ok(tmp_path: Path) -> None:
    bundle, _ = _sample_bundle()
    with _make_client(tmp_path, bundle) as client:
        resp_h = client.get("/health")
        assert resp_h.status_code == 200
        assert resp_h.json()["status"] == "ok"
        assert resp_h.json()["model_loaded"] is True

        resp_v = client.get("/version")
        assert resp_v.status_code == 200
        body = resp_v.json()
        assert body["release_id"] == "release_v2"
        assert body["model_version"] == "2.0.0-candidate"
        assert body["mlflow_run_id"] == "test_run_123"
        assert body["git_commit"] == "abc1234"


def test_health_unavailable_without_model(tmp_path: Path) -> None:
    with _make_client(tmp_path, None) as client:
        resp = client.get("/health")
        assert resp.status_code == 503
        assert resp.json()["model_loaded"] is False


def test_predict_valid_request(tmp_path: Path) -> None:
    bundle, pipe = _sample_bundle()
    with _make_client(tmp_path, bundle) as client:
        resp = client.post(
            "/predict",
            json={"text": "Не могу войти в LMS после смены пароля"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["category"] == "it_access"
        assert body["confidence"] == pytest.approx(0.85, abs=1e-4)
        assert body["needs_human_review"] is False
        assert body["model_version"] == "2.0.0-candidate"
        assert body["release_id"] == "release_v2"
        assert body["request_id"]
        assert body["processing_ms"] >= 0.0
        assert pipe.predict_proba.call_count == 1


@pytest.mark.parametrize(
    "bad_text,expected_code",
    [
        ("", "empty_text"),
        ("   \n\t  ", "empty_text"),
        ("ок", "text_too_short"),
        ("1234567890 !!! ???", "non_text_input"),
    ],
)
def test_predict_invalid_input_does_not_call_model(
    tmp_path: Path, bad_text: str, expected_code: str
) -> None:
    bundle, pipe = _sample_bundle()
    with _make_client(tmp_path, bundle) as client:
        resp = client.post("/predict", json={"text": bad_text})
        assert resp.status_code == 422
        body = resp.json()
        assert body["error_code"] == expected_code
        assert body["request_id"]
        # Model must never be called for invalid inputs.
        assert pipe.predict_proba.call_count == 0


def test_predict_missing_field_returns_422(tmp_path: Path) -> None:
    bundle, pipe = _sample_bundle()
    with _make_client(tmp_path, bundle) as client:
        resp = client.post("/predict", json={"wrong_field": "привет мир"})
        assert resp.status_code == 422
        assert resp.json()["error_code"] == "schema_validation_error"
        assert pipe.predict_proba.call_count == 0


def test_predict_internal_error_hides_traceback(tmp_path: Path) -> None:
    bundle, _ = _sample_bundle(fail=True)
    with _make_client(tmp_path, bundle) as client:
        resp = client.post("/predict", json={"text": "Не работает вайфай в третьем корпусе"})
        assert resp.status_code == 500
        body = resp.json()
        assert body["error_code"] == "internal_error"
        assert "Traceback" not in resp.text
        assert body["request_id"]
