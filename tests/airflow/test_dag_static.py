"""Static DAG checks (no Airflow import required).

Verifies import safety (no expensive calls at module import) and that the DAG
orchestrates DVC stages + env-based config rather than reimplementing logic.
"""

import ast
from pathlib import Path

DAG_PATH = Path(__file__).resolve().parents[2] / "dags" / "traficops_dag.py"
FORBIDDEN_TOPLEVEL = {"run_preprocessing", "load_tsf", "loaders_from_result", "Trainer", "fit"}
EXPECTED_TASKS = {"ingest", "validate", "preprocess", "train", "evaluate", "log_mlflow"}


def _module():
    return ast.parse(DAG_PATH.read_text(encoding="utf-8"))


def _toplevel_call_names(tree):
    """Call names invoked at module top level (excluding function/class bodies)."""
    names = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name):
                    names.add(func.id)
                elif isinstance(func, ast.Attribute):
                    names.add(func.attr)
    return names


def test_no_expensive_calls_at_import():
    names = _toplevel_call_names(_module())
    assert names.isdisjoint(FORBIDDEN_TOPLEVEL), names & FORBIDDEN_TOPLEVEL


def test_orchestrates_dvc_stages():
    src = DAG_PATH.read_text(encoding="utf-8")
    assert "dvc repro" in src
    for stage in ("ingest", "validate", "preprocess", "train", "evaluate"):
        assert f'"{stage}"' in src or f"'{stage}'" in src


def test_env_based_config_no_hardcoded_paths():
    src = DAG_PATH.read_text(encoding="utf-8")
    assert "os.environ" in src
    assert "TRAFFICOPS_REPO_ROOT" in src


def test_all_tasks_present():
    src = DAG_PATH.read_text(encoding="utf-8")
    for task in EXPECTED_TASKS:
        assert task in src


def test_reuses_tracking_service_not_reimplemented():
    src = DAG_PATH.read_text(encoding="utf-8")
    assert "TrackingService" in src
    # Must not reimplement training/eval inline.
    assert "mse_loss" not in src and "optimizer" not in src.lower()