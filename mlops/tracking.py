"""MLflow experiment-tracking helper, used by eval scripts, the backfill
script and (later) orchestration flows. A tracking failure never breaks the
caller - MLflow is for visibility, not a dependency the rest of the pipeline
should fail on.

Tracking server: local sqlite by default (offline, no setup needed), or a
shared DagsHub-hosted MLflow server when MLFLOW_TRACKING_URI is set (in .env
or CI), e.g.:

  MLFLOW_TRACKING_URI=https://dagshub.com/<user>/<repo>.mlflow
  MLFLOW_TRACKING_USERNAME=<dagshub user>
  MLFLOW_TRACKING_PASSWORD=<dagshub token>
"""
import os
import subprocess
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parent.parent
mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "").strip() or f"sqlite:///{ROOT / 'mlflow.db'}")


def _run(cmd):
    try:
        return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _git_tags():
    commit = _run(["git", "rev-parse", "HEAD"])
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    dirty = _run(["git", "status", "--porcelain"])
    tags = {}
    if commit:
        tags["git_commit"] = commit
        tags["git_commit_short"] = commit[:8]
    if branch:
        tags["git_branch"] = branch
    if dirty is not None:
        tags["git_dirty"] = str(bool(dirty))
    return tags


def log_experiment(experiment, run_name, params=None, metrics=None, artifacts=None, tags=None):
    """Logs one MLflow run. Returns the run_id, or None if MLflow logging
    itself failed (caller should proceed either way)."""
    try:
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags(_git_tags())
            if tags:
                mlflow.set_tags(tags)
            if params:
                mlflow.log_params(params)
            if metrics:
                mlflow.log_metrics({k: v for k, v in metrics.items() if v is not None})
            if artifacts:
                for path in artifacts:
                    path = Path(path)
                    if path.exists():
                        mlflow.log_artifact(str(path))
            return run.info.run_id
    except Exception as exc:
        print(f"[tracking] MLflow logging failed, continuing without it: {exc}")
        return None
