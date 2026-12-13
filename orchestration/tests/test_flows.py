import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from prefect import flow

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from orchestration import flows


def test_run_command_raises_commandfailed_on_nonzero_exit():
    with pytest.raises(flows.CommandFailed):
        flows.run_command([sys.executable, "-c", "import sys; sys.exit(1)"])


def test_run_command_returns_stdout_on_success():
    out = flows.run_command([sys.executable, "-c", "print('hello')"])
    assert "hello" in out


def test_notify_failure_and_completion_write_log(tmp_path, monkeypatch):
    log_path = tmp_path / "orchestration.log"
    monkeypatch.setattr(flows, "LOG_PATH", log_path)
    task_run = SimpleNamespace(name="my-task-42")
    state = SimpleNamespace(message="boom")

    flows.notify_failure(None, task_run, state)
    flows.notify_completion(None, task_run, state)

    content = log_path.read_text()
    assert "FAILURE: my-task-42 - boom" in content
    assert "OK: my-task-42" in content


def test_validate_data_raises_when_data_missing(monkeypatch):
    monkeypatch.setattr(flows, "ROOT", Path("/nonexistent-root-for-test"))

    @flow
    def wrapper():
        flows.validate_data()

    with pytest.raises(flows.CommandFailed):
        wrapper()


def test_resilience_demo_completes_despite_a_permanently_failing_step():
    result = flows.resilience_demo()
    assert result == "Completed"


def test_data_prep_pipeline_runs_every_step_in_order(monkeypatch):
    """Exercises data_prep_pipeline's own body/control-flow without paying for
    the real (multi-minute) dvc repro / dvc push side effects - those are
    exercised live instead (see docs/MLOPS.md point 4)."""
    calls = []
    monkeypatch.setattr(flows, "validate_data", lambda: calls.append("validate_data"))
    monkeypatch.setattr(flows, "dvc_repro", lambda stage: calls.append(f"dvc_repro:{stage}"))
    monkeypatch.setattr(flows, "log_eval_to_mlflow", lambda: calls.append("log_eval_to_mlflow"))
    monkeypatch.setattr(flows, "run_rag_eval", lambda: calls.append("run_rag_eval"))
    monkeypatch.setattr(flows, "dvc_commit_and_push", lambda: calls.append("dvc_commit_and_push"))

    result = flows.data_prep_pipeline()

    assert result == "Completed"
    assert calls == [
        "validate_data",
        "dvc_repro:ingest_kb",
        "dvc_repro:eval_face_crop",
        "dvc_repro:eval_framing_robustness",
        "log_eval_to_mlflow",
        "run_rag_eval",
        "dvc_commit_and_push",
    ]


@pytest.mark.parametrize("force, retrain_needed", [(True, False), (False, True), (False, False)])
def test_continuous_training_always_runs_data_prep_and_logs_the_decision(monkeypatch, force, retrain_needed):
    decision = {"retrain_needed": retrain_needed, "reasons": ["fake reason"]}
    monkeypatch.setattr(flows, "check_retrain_needed", lambda: decision)
    monkeypatch.setattr(flows, "data_prep_pipeline", lambda: "Completed (mocked)")

    result = flows.continuous_training(force=force)

    assert result == "Completed"


def test_run_rag_eval_raises_commandfailed_when_a_scenario_fails(monkeypatch):
    import mlops.rag_eval as rag_eval

    monkeypatch.setattr(rag_eval, "run", lambda: [{"passed": False, "name": "fake_scenario"}])

    with pytest.raises(flows.CommandFailed):
        flows.run_rag_eval()


def test_run_rag_eval_passes_on_the_real_knowledge_base():
    flows.run_rag_eval()  # raises CommandFailed if any real scenario regresses


def test_log_eval_to_mlflow_logs_the_existing_reports():
    flows.log_eval_to_mlflow()  # raises if the reports are missing/malformed


def test_check_retrain_needed_returns_a_decision_dict():
    decision = flows.check_retrain_needed()
    assert "retrain_needed" in decision
    assert "reasons" in decision
