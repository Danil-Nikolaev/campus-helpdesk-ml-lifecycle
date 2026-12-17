"""CLI entrypoint to run the full pipeline: prepare -> train -> evaluate -> validate -> publish."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pipeline.common import PROJECT_ROOT
from pipeline.evaluate import run_evaluate
from pipeline.prepare import run_prepare
from pipeline.publish import run_publish
from pipeline.train import run_train
from pipeline.validate import QualityGateError, run_validate


def run_full_pipeline(
    profile: str,
    run_id: str | None = None,
    alias: str = "production",
    tracking_uri: str | None = None,
    airflow_dag_run_id: str | None = None,
) -> Path:
    effective_run_id = run_id or f"cli_{profile}"
    run_dir = PROJECT_ROOT / "runs" / effective_run_id

    run_prepare(run_dir=run_dir)
    run_train(run_dir=run_dir, profile=profile)
    run_evaluate(
        run_dir=run_dir,
        tracking_uri=tracking_uri,
        airflow_dag_run_id=airflow_dag_run_id,
    )
    run_validate(run_dir=run_dir)
    manifest_path = run_publish(run_dir=run_dir, alias=alias)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full ML lifecycle pipeline")
    parser.add_argument("--profile", type=str, required=True, choices=["baseline", "stable_v1", "candidate"])
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--alias", type=str, default="production")
    parser.add_argument("--tracking-uri", type=str, default=None)
    args = parser.parse_args()

    try:
        manifest_path = run_full_pipeline(
            profile=args.profile,
            run_id=args.run_id,
            alias=args.alias,
            tracking_uri=args.tracking_uri,
        )
        print(f"Pipeline SUCCEEDED for profile '{args.profile}'. Manifest: {manifest_path}")
    except QualityGateError as exc:
        print(f"Pipeline BLOCKED by quality gate: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
