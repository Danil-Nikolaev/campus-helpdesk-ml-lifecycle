"""Tests validating Airflow DAG syntax, task list and dependencies."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

DAG_PATH = Path(__file__).resolve().parent.parent / "dags" / "helpdesk_lifecycle_dag.py"


def test_dag_file_parses_and_contains_required_chain() -> None:
    source = DAG_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert tree is not None
    assert "helpdesk_ml_lifecycle" in source
    assert "prepare >> train >> evaluate >> validate >> publish" in source
    assert "schedule=None" in source
    assert "catchup=False" in source
    assert "retries=0" in source


def test_dag_loads_if_airflow_installed() -> None:
    try:
        from airflow.models import DagBag
    except ImportError:
        pytest.skip("apache-airflow is not installed in this environment")

    dag_bag = DagBag(dag_folder=str(DAG_PATH.parent), include_examples=False)
    assert not dag_bag.import_errors, f"DAG import errors: {dag_bag.import_errors}"
    assert "helpdesk_ml_lifecycle" in dag_bag.dags

    dag = dag_bag.dags["helpdesk_ml_lifecycle"]
    assert set(dag.task_ids) == {"prepare", "train", "evaluate", "validate", "publish"}
    assert dag.get_task("prepare").downstream_task_ids == {"train"}
    assert dag.get_task("train").downstream_task_ids == {"evaluate"}
    assert dag.get_task("evaluate").downstream_task_ids == {"validate"}
    assert dag.get_task("validate").downstream_task_ids == {"publish"}
    assert dag.get_task("validate").retries == 0
