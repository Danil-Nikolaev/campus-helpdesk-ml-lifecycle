"""Airflow DAG orchestrating prepare -> train -> evaluate -> validate -> publish."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.python import PythonOperator

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _ensure_project_path() -> None:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))


def _resolve_run_dir(dag_run_id: str, run_tag: str) -> Path:
    safe_id = (run_tag or dag_run_id).replace(":", "_").replace("+", "_").replace(" ", "_")
    return PROJECT_ROOT / "runs" / f"airflow_{safe_id}"


def task_prepare(**context) -> str:
    _ensure_project_path()
    from pipeline.prepare import run_prepare

    params = context["params"]
    run_dir = _resolve_run_dir(context["run_id"], params.get("run_tag", ""))
    out = run_prepare(run_dir=run_dir)
    return str(out)


def task_train(**context) -> str:
    _ensure_project_path()
    from pipeline.train import run_train

    params = context["params"]
    run_dir = _resolve_run_dir(context["run_id"], params.get("run_tag", ""))
    out = run_train(run_dir=run_dir, profile=params["profile"])
    return str(out)


def task_evaluate(**context) -> str:
    _ensure_project_path()
    from pipeline.evaluate import run_evaluate

    params = context["params"]
    run_dir = _resolve_run_dir(context["run_id"], params.get("run_tag", ""))
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    out = run_evaluate(
        run_dir=run_dir,
        tracking_uri=tracking_uri,
        airflow_dag_run_id=context["run_id"],
    )
    return str(out)


def task_validate(**context) -> str:
    _ensure_project_path()
    from pipeline.validate import run_validate

    params = context["params"]
    run_dir = _resolve_run_dir(context["run_id"], params.get("run_tag", ""))
    out = run_validate(run_dir=run_dir)
    return str(out)


def task_publish(**context) -> str:
    _ensure_project_path()
    from pipeline.publish import run_publish

    params = context["params"]
    run_dir = _resolve_run_dir(context["run_id"], params.get("run_tag", ""))
    out = run_publish(run_dir=run_dir, alias=params.get("alias", "production"))
    return str(out)


with DAG(
    dag_id="helpdesk_ml_lifecycle",
    description="End-to-end training, evaluation, quality gate and publication for helpdesk ticket router",
    start_date=datetime(2026, 12, 1),
    schedule=None,
    catchup=False,
    tags=["ml_lifecycle", "helpdesk", "hse"],
    params={
        "profile": Param("candidate", type="string", enum=["baseline", "stable_v1", "candidate"]),
        "alias": Param("production", type="string"),
        "run_tag": Param("", type="string"),
    },
) as dag:
    prepare = PythonOperator(
        task_id="prepare",
        python_callable=task_prepare,
        retries=1,
        retry_delay=timedelta(seconds=5),
    )
    train = PythonOperator(
        task_id="train",
        python_callable=task_train,
        retries=1,
        retry_delay=timedelta(seconds=5),
    )
    evaluate = PythonOperator(
        task_id="evaluate",
        python_callable=task_evaluate,
        retries=1,
        retry_delay=timedelta(seconds=5),
    )
    # Quality gate failure is deterministic, so retries=0.
    validate = PythonOperator(
        task_id="validate",
        python_callable=task_validate,
        retries=0,
    )
    publish = PythonOperator(
        task_id="publish",
        python_callable=task_publish,
        retries=1,
        retry_delay=timedelta(seconds=5),
    )

    prepare >> train >> evaluate >> validate >> publish
