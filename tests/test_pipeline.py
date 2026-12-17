"""Pipeline and quality gate tests (baseline block, candidate pass, idempotency)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.evaluate import run_evaluate
from pipeline.prepare import run_prepare
from pipeline.publish import run_publish
from pipeline.train import run_train
from pipeline.validate import QualityGateError, run_validate


def test_baseline_is_blocked_by_quality_gate(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_baseline"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow_test.db'}"

    run_prepare(run_dir=run_dir)
    run_train(run_dir=run_dir, profile="baseline")
    run_evaluate(run_dir=run_dir, tracking_uri=tracking_uri)

    with pytest.raises(QualityGateError):
        run_validate(run_dir=run_dir)

    gate_report = json.loads((run_dir / "gate_report.json").read_text(encoding="utf-8"))
    assert gate_report["status"] == "FAIL"
    assert "macro_f1" in gate_report["failed_rules"]

    # Publish must refuse to run after a failed quality gate.
    with pytest.raises(RuntimeError):
        run_publish(
            run_dir=run_dir,
            releases_dir=tmp_path / "releases",
            runtime_models_dir=tmp_path / "runtime",
        )


def test_candidate_passes_gate_and_is_idempotent(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_candidate"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow_test.db'}"
    releases_dir = tmp_path / "releases"
    runtime_dir = tmp_path / "runtime"

    def _run_once() -> dict:
        run_prepare(run_dir=run_dir)
        run_train(run_dir=run_dir, profile="candidate")
        run_evaluate(run_dir=run_dir, tracking_uri=tracking_uri)
        run_validate(run_dir=run_dir)
        manifest_path = run_publish(
            run_dir=run_dir,
            alias="production",
            releases_dir=releases_dir,
            runtime_models_dir=runtime_dir,
        )
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    first = _run_once()
    second = _run_once()

    assert first["quality_gate_status"] == "PASS"
    assert first["metrics"]["macro_f1"] >= 0.80
    assert first["metrics"]["invalid_rejection_rate"] == 1.0
    # Re-running with the same inputs produces identical metrics and model hash.
    assert second["metrics"]["macro_f1"] == first["metrics"]["macro_f1"]
    assert second["model_sha256"] == first["model_sha256"]
    assert (runtime_dir / "release_v2" / "model.joblib").exists()
