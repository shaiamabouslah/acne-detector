import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import mlflow

from mlops import registry


def _unique_name(prefix):
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _log_dummy_run(tmp_path, content=b"dummy-model-bytes"):
    mlflow.set_experiment("test-registry")
    model_path = tmp_path / "model.bin"
    model_path.write_bytes(content)
    with mlflow.start_run() as run:
        mlflow.log_artifact(str(model_path))
    return run.info.run_id


def test_register_version_and_download_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(registry.mlflow, "set_tracking_uri", lambda uri: None)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'reg.db'}")
    name = _unique_name("test-model-roundtrip")

    run_id = _log_dummy_run(tmp_path)
    version = registry.register_version(name, run_id, "model.bin", description="unit test version")
    registry.set_alias(name, "champion", version)

    local_path = registry.download_version_by_alias(name, "champion")
    assert Path(local_path).read_bytes() == b"dummy-model-bytes"


def test_promote_if_better_promotes_when_no_current_champion(tmp_path, monkeypatch):
    monkeypatch.setattr(registry.mlflow, "set_tracking_uri", lambda uri: None)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'reg2.db'}")
    name = _unique_name("test-model-promote")
    run_id = _log_dummy_run(tmp_path)
    v1 = registry.register_version(name, run_id, "model.bin", description="candidate")

    decision = registry.promote_if_better(name, v1, current_metric=None, candidate_metric=0.5)
    assert decision == "promoted"
    client = mlflow.MlflowClient()
    assert int(client.get_model_version_by_alias(name, "champion").version) == v1


def test_promote_if_better_rejects_worse_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(registry.mlflow, "set_tracking_uri", lambda uri: None)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'reg3.db'}")
    name = _unique_name("test-model-reject")
    run_id = _log_dummy_run(tmp_path)
    v1 = registry.register_version(name, run_id, "model.bin", description="champion")
    registry.set_alias(name, "champion", v1)

    v2 = registry.register_version(name, run_id, "model.bin", description="worse candidate")
    decision = registry.promote_if_better(name, v2, current_metric=0.8, candidate_metric=0.5)
    assert decision == "rejected"
    client = mlflow.MlflowClient()
    assert int(client.get_model_version_by_alias(name, "champion").version) == v1
    assert int(client.get_model_version_by_alias(name, "rejected").version) == v2
