import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import mlflow

from mlops import tracking


def test_log_experiment_records_params_and_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking.mlflow, "set_tracking_uri", lambda uri: None)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'test_mlflow.db'}")

    run_id = tracking.log_experiment(
        "test-experiment",
        "test-run",
        params={"a": 1},
        metrics={"acc": 0.5, "skip_me": None},
    )
    assert run_id is not None
    run = mlflow.get_run(run_id)
    assert run.data.params["a"] == "1"
    assert run.data.metrics["acc"] == 0.5
    assert "skip_me" not in run.data.metrics


def test_log_experiment_failure_does_not_raise(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("tracking server down")

    monkeypatch.setattr(tracking.mlflow, "set_experiment", boom)
    run_id = tracking.log_experiment("test-experiment", "test-run")
    assert run_id is None
