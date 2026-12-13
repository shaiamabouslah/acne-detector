"""MLflow Model Registry helpers: register a run's artifact as a model
version, and set/move the alias that says which version is actually served.

Same tracking-server selection as mlops/tracking.py: local sqlite unless
MLFLOW_TRACKING_URI points at a shared (e.g. DagsHub-hosted) server.
"""
import os
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException

ROOT = Path(__file__).resolve().parent.parent
mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "").strip() or f"sqlite:///{ROOT / 'mlflow.db'}")


def register_version(name, run_id, artifact_path, description, tags=None):
    client = mlflow.MlflowClient()
    try:
        client.create_registered_model(name)
    except MlflowException:
        pass
    mv = client.create_model_version(
        name=name,
        source=f"runs:/{run_id}/{artifact_path}",
        run_id=run_id,
        description=description,
        tags=tags or {},
    )
    return mv.version


def set_alias(name, alias, version):
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(name, alias, str(version))


def download_version_by_alias(name, alias):
    """Downloads the artifact for a model version alias and returns the local
    path. Uses the version's own runs:/ source URI, not models:/name@alias -
    the latter resolves to an empty directory for versions registered from a
    bare file artifact (not an mlflow.*.log_model directory), confirmed when
    this registry was first built."""
    client = mlflow.MlflowClient()
    mv = client.get_model_version_by_alias(name, alias)
    return mlflow.artifacts.download_artifacts(artifact_uri=mv.source)


def promote_if_better(name, candidate_version, current_metric, candidate_metric, higher_is_better=True,
                       champion_alias="champion", previous_alias="previous", rejected_alias="rejected"):
    """Promotes candidate_version to champion if it beats the metric of the
    current champion (or there is no current champion yet); otherwise tags it
    rejected. Returns the decision taken."""
    client = mlflow.MlflowClient()
    try:
        current = client.get_model_version_by_alias(name, champion_alias)
    except MlflowException:
        current = None

    better = current is None or (
        candidate_metric > current_metric if higher_is_better else candidate_metric < current_metric
    )
    if better:
        if current is not None:
            set_alias(name, previous_alias, current.version)
        set_alias(name, champion_alias, candidate_version)
        return "promoted"
    set_alias(name, rejected_alias, candidate_version)
    return "rejected"
