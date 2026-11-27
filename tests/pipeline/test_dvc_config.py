"""Validation checks for the DVC pipeline configuration (no DVC install needed)."""

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
EXPECTED_STAGES = {"ingest", "validate", "preprocess", "train", "evaluate"}


def _dvc_yaml():
    with (REPO / "dvc.yaml").open() as fh:
        return yaml.safe_load(fh)


def test_dvc_yaml_has_all_stages():
    stages = _dvc_yaml()["stages"]
    assert set(stages) == EXPECTED_STAGES


def test_each_stage_calls_pipeline_module():
    stages = _dvc_yaml()["stages"]
    for name, spec in stages.items():
        assert "traficops.pipeline" in spec["cmd"], name
        assert spec.get("deps"), f"{name} has no deps"
        assert spec.get("outs"), f"{name} has no outs"


def test_outputs_are_under_artifacts_not_data():
    stages = _dvc_yaml()["stages"]
    for name, spec in stages.items():
        for out in spec["outs"]:
            assert out.startswith("artifacts/"), f"{name} out not under artifacts: {out}"
            assert not out.startswith("data/"), f"{name} must not output to data/"


def test_ingest_depends_on_raw_dataset():
    ingest = _dvc_yaml()["stages"]["ingest"]
    assert "data/traffic_hourly_dataset.tsf" in ingest["deps"]
    assert "configs/data.yaml" in ingest["deps"]


def test_train_and_evaluate_depend_on_model_artifact():
    stages = _dvc_yaml()["stages"]
    assert "artifacts/models/model.pt" in stages["train"]["outs"]
    assert "artifacts/models/model.pt" in stages["evaluate"]["deps"]


def test_pipeline_stage_functions_match_dvc_stages():
    from traficops.pipeline import STAGES

    assert set(STAGES) == EXPECTED_STAGES


def test_gitignore_excludes_data_artifacts_and_models():
    patterns = (REPO / ".gitignore").read_text()
    assert "/data/*" in patterns
    assert "/artifacts/" in patterns
    assert "*.pt" in patterns


def test_dvc_dir_initialized():
    assert (REPO / ".dvc" / "config").exists()
    assert (REPO / ".dvcignore").exists()