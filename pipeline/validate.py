"""Step 4: quality gate validation against pre-declared thresholds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import mlflow

from pipeline.common import (
    DEFAULT_GATE_CONFIG,
    atomic_write_json,
    load_json,
    load_yaml,
    utc_now_iso,
)


class QualityGateError(RuntimeError):
    """Raised when a model fails one or more release quality gate rules."""


def run_validate(
    run_dir: Path,
    gate_config_path: Path = DEFAULT_GATE_CONFIG,
) -> Path:
    eval_report = load_json(run_dir / "eval_report.json")
    gate_cfg = load_yaml(gate_config_path)["quality_gate"]
    metrics = eval_report["metrics"]

    checks: list[dict[str, Any]] = [
        {
            "rule": "macro_f1",
            "actual": metrics["macro_f1"],
            "threshold": float(gate_cfg["min_macro_f1"]),
            "passed": metrics["macro_f1"] >= float(gate_cfg["min_macro_f1"]),
        },
        {
            "rule": "min_class_f1",
            "actual": metrics["min_class_f1"],
            "threshold": float(gate_cfg["min_class_f1"]),
            "passed": metrics["min_class_f1"] >= float(gate_cfg["min_class_f1"]),
        },
        {
            "rule": "invalid_rejection_rate",
            "actual": metrics["invalid_rejection_rate"],
            "threshold": float(gate_cfg["min_invalid_rejection_rate"]),
            "passed": metrics["invalid_rejection_rate"] >= float(gate_cfg["min_invalid_rejection_rate"]),
        },
        {
            "rule": "valid_cases",
            "actual": metrics["valid_cases"],
            "threshold": int(gate_cfg["min_valid_cases"]),
            "passed": metrics["valid_cases"] >= int(gate_cfg["min_valid_cases"]),
        },
    ]

    failed_rules = [c for c in checks if not c["passed"]]
    status = "PASS" if not failed_rules else "FAIL"

    gate_report = {
        "validated_at": utc_now_iso(),
        "status": status,
        "profile": eval_report["profile"],
        "model_version": eval_report["model_version"],
        "release_id": eval_report["release_id"],
        "mlflow_run_id": eval_report.get("mlflow_run_id"),
        "checks": checks,
        "failed_rules": [c["rule"] for c in failed_rules],
    }

    gate_path = run_dir / "gate_report.json"
    atomic_write_json(gate_path, gate_report)

    # Record gate decision back to the MLflow run for complete lineage
    run_id = eval_report.get("mlflow_run_id")
    tracking_uri = eval_report.get("mlflow_tracking_uri")
    if run_id and tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        client = mlflow.tracking.MlflowClient()
        client.set_tag(run_id, "quality_gate_status", status)
        client.log_artifact(run_id, str(gate_path), artifact_path="evaluation")

    if status != "PASS":
        summary = ", ".join(
            f"{c['rule']}={c['actual']} (< {c['threshold']})" for c in failed_rules
        )
        raise QualityGateError(
            f"Quality gate FAILED for profile '{eval_report['profile']}': {summary}"
        )

    return gate_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate evaluation report against quality gate")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--gate-config", type=Path, default=DEFAULT_GATE_CONFIG)
    args = parser.parse_args()

    try:
        out = run_validate(run_dir=args.run_dir, gate_config_path=args.gate_config)
        print(f"Quality gate PASSED: {out}")
    except QualityGateError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
