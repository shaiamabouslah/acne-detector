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
