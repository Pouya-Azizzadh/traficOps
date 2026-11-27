"""Live DAG structure tests (require Airflow; skipped if not installed)."""

import importlib.util
from pathlib import Path

import pytest

try:  # a bare/namespace 'airflow' may exist without the real package
    from airflow import DAG  # noqa: F401

    HAS_AIRFLOW = True
except Exception:  # ImportError or attribute error
    HAS_AIRFLOW = False

pytestmark = pytest.mark.skipif(not HAS_AIRFLOW, reason="apache-airflow not installed")

DAG_PATH = Path(__file__).resolve().parents[2] / "dags" / "traficops_dag.py"
EXPECTED_TASKS = {"ingest", "validate", "preprocess", "train", "evaluate", "log_mlflow"}
CHAIN = ["ingest", "validate", "preprocess", "train", "evaluate", "log_mlflow"]


def _load_dag_module():
    spec = importlib.util.spec_from_file_location("traficops_dag_under_test", DAG_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_import_is_safe_and_dag_built():
    module = _load_dag_module()  # must not raise / train / load data
    assert module.dag.dag_id == "traficops_pipeline"
    assert module.dag.catchup is False


def test_task_set():
    module = _load_dag_module()
    assert {t.task_id for t in module.dag.tasks} == EXPECTED_TASKS


def test_linear_dependencies():
    module = _load_dag_module()
    by_id = {t.task_id: t for t in module.dag.tasks}
    for upstream, downstream in zip(CHAIN, CHAIN[1:]):
        assert upstream in by_id[downstream].upstream_task_ids


def test_retries_and_timeout_configured():
    module = _load_dag_module()
    assert module.default_args["retries"] >= 1
    assert module.default_args["execution_timeout"] is not None
    by_id = {t.task_id: t for t in module.dag.tasks}
    assert by_id["train"].execution_timeout is not None