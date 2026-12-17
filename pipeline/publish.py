"""Step 5: register validated model in MLflow Model Registry and publish release bundle."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from pipeline.common import (
    DEFAULT_REGISTRY_MODEL_NAME,
    PROJECT_ROOT,
    atomic_write_json,
    load_json,
    utc_now_iso,
)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=".tmp_", suffix=dst.suffix)
    os.close(fd)
    try:
        shutil.copy2(src, tmp_name)
        os.replace(tmp_name, dst)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def run_publish(
    run_dir: Path,
    registry_model_name: str | None = None,
    alias: str = "production",
    releases_dir: Path | None = None,
    runtime_models_dir: Path | None = None,
    update_committed_manifest: bool = False,
) -> Path:
    gate_path = run_dir / "gate_report.json"
    if not gate_path.exists():
        raise RuntimeError("Cannot publish: gate_report.json is missing")

    gate_report = load_json(gate_path)
    if gate_report.get("status") != "PASS":
        raise RuntimeError(
            f"Cannot publish model '{gate_report.get('profile')}': quality gate status is {gate_report.get('status')}"
        )

    eval_report = load_json(run_dir / "eval_report.json")
    train_meta = load_json(run_dir / "train_meta.json")
    release_id = eval_report["release_id"]

    # Register in MLflow Model Registry linked to the MLflow run ID
    model_name = registry_model_name or os.getenv("MLFLOW_REGISTRY_MODEL_NAME") or DEFAULT_REGISTRY_MODEL_NAME
    tracking_uri = eval_report["mlflow_tracking_uri"]
    run_id = eval_report["mlflow_run_id"]
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    model_uri = f"runs:/{run_id}/model"
    reg = mlflow.register_model(model_uri=model_uri, name=model_name)
    registry_version = str(reg.version)
    client.set_model_version_tag(model_name, registry_version, "release_id", release_id)
    client.set_model_version_tag(model_name, registry_version, "git_commit", eval_report["git_commit"])
    client.set_model_version_tag(model_name, registry_version, "profile", eval_report["profile"])
    client.set_registered_model_alias(model_name, alias, registry_version)

    # Atomic copy of model artifact into local runtime directory (gitignored)
    rt_root = runtime_models_dir or (PROJECT_ROOT / "runtime_models")
    target_model = rt_root / release_id / "model.joblib"
    _atomic_copy(Path(train_meta["model_path"]), target_model)

    manifest: dict[str, Any] = {
        "published_at": utc_now_iso(),
        "release_id": release_id,
        "registry_model_name": model_name,
        "registry_version": registry_version,
        "registry_alias": alias,
        "profile": eval_report["profile"],
        "model_version": eval_report["model_version"],
        "feature_version": eval_report["feature_version"],
        "git_commit": eval_report["git_commit"],
        "data_version": eval_report["data_version"],
        "data_sha256": eval_report["data_sha256"],
        "eval_version": eval_report["eval_version"],
        "eval_sha256": eval_report["eval_sha256"],
        "model_sha256": eval_report["model_sha256"],
        "seed": eval_report["seed"],
        "confidence_threshold": train_meta["confidence_threshold"],
        "mlflow_experiment_name": eval_report["mlflow_experiment_name"],
        "mlflow_experiment_id": eval_report["mlflow_experiment_id"],
        "mlflow_run_id": run_id,
        "quality_gate_status": gate_report["status"],
        "metrics": eval_report["metrics"],
        "per_class_f1": eval_report["per_class_f1"],
        "runtime_model_path": str(target_model.relative_to(PROJECT_ROOT))
        if target_model.is_relative_to(PROJECT_ROOT)
        else str(target_model),
    }

    runtime_manifest_path = rt_root / release_id / "release_manifest.json"
    atomic_write_json(runtime_manifest_path, manifest)

    if releases_dir is not None:
        manifest_path = releases_dir / f"{release_id}_manifest.json"
        atomic_write_json(manifest_path, manifest)
        return manifest_path

    if update_committed_manifest:
        committed_path = PROJECT_ROOT / "artifacts" / "releases" / f"{release_id}_manifest.json"
        atomic_write_json(committed_path, manifest)
        return committed_path

    return runtime_manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Register and publish validated model")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--registry-model-name", type=str, default=None)
    parser.add_argument("--alias", type=str, default="production")
    parser.add_argument("--update-committed-manifest", action="store_true")
    args = parser.parse_args()

    out = run_publish(
        run_dir=args.run_dir,
        registry_model_name=args.registry_model_name,
        alias=args.alias,
        update_committed_manifest=args.update_committed_manifest,
    )
    print(f"Published release manifest to {out}")


if __name__ == "__main__":
    main()
