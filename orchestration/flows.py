"""Prefect orchestration for the steps that actually run on this machine:
data prep, local CV/RAG evaluation, DVC versioning, and the decision logic
for whether a retrain is warranted. Detector training itself runs on Kaggle
(GPU, no local equivalent) - continuous_training below documents that
boundary honestly rather than pretending to retrain locally.

Run directly: python orchestration/flows.py [data-prep|continuous|resilience]
"""
import subprocess
import sys
import time
from pathlib import Path

from prefect import flow, get_run_logger, task

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LOG_PATH = ROOT / "reports" / "orchestration.log"


class CommandFailed(Exception):
    pass


def _log_line(text):
    LOG_PATH.parent.mkdir(exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")


def notify_failure(task_, task_run, state):
    _log_line(f"FAILURE: {task_run.name} - {state.message}")


def notify_completion(task_, task_run, state):
    _log_line(f"OK: {task_run.name}")


def run_command(cmd, cwd=ROOT):
    """A failing command raises CommandFailed with its stderr tail - the
    failure is always visible, never swallowed."""
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise CommandFailed((result.stderr or result.stdout)[-2000:])
    return result.stdout


@task(on_failure=[notify_failure], on_completion=[notify_completion])
def validate_data():
    logger = get_run_logger()
    data_dir = ROOT / "data_yolo"
    if not data_dir.exists() or not any(data_dir.glob("images/*/*")):
        raise CommandFailed("data_yolo is empty or missing - run `dvc pull` first")
    logger.info("data_yolo present, validation passed")


@task(retries=2, retry_delay_seconds=[10, 60], timeout_seconds=600,
      on_failure=[notify_failure], on_completion=[notify_completion])
def dvc_repro(stage):
    return run_command(["dvc", "repro", stage])


@task(on_failure=[notify_failure], on_completion=[notify_completion])
def log_eval_to_mlflow():
    from mlops.log_eval_runs import log_face_crop_impact, log_framing_robustness
    log_face_crop_impact()
    log_framing_robustness()


@task(on_failure=[notify_failure], on_completion=[notify_completion])
def run_rag_eval():
    from mlops.rag_eval import run as rag_eval_run
    results = rag_eval_run()
    if not all(r["passed"] for r in results):
        raise CommandFailed("rag_eval has failing scenarios")


@task(retries=1, retry_delay_seconds=30, on_failure=[notify_failure], on_completion=[notify_completion])
def dvc_commit_and_push():
    run_command(["dvc", "commit", "-f"])
    run_command(["dvc", "push"])


@flow(name="training-pipeline")
def data_prep_pipeline():
    """Everything locally reproducible: data validation, KB ingestion,
    CV evaluation, RAG non-regression, then DVC versioning of the results."""
    validate_data()
    dvc_repro("ingest_kb")
    dvc_repro("eval_face_crop")
    dvc_repro("eval_framing_robustness")
    log_eval_to_mlflow()
    run_rag_eval()
    dvc_commit_and_push()
    return "Completed"


@task(on_failure=[notify_failure])
def check_retrain_needed():
    from mlops.monitoring import retrain_decision
    return retrain_decision()


@flow(name="continuous-training")
def continuous_training(force=False):
    """Reads the monitoring decision; if nothing suggests a retrain and the
    caller didn't force one, this flow re-runs the local evaluation/
    versioning pipeline and stops - a normal, successful outcome, same as a
    promotion gate rejecting a candidate. Detector retraining itself is a
    human kicking off the Kaggle notebook and dropping the export under
    results_runN/ for mlops/backfill_mlflow.py + register_models.py."""
    logger = get_run_logger()
    decision = check_retrain_needed()
    if not force and not decision["retrain_needed"]:
        logger.info(f"No retrain needed. Reasons checked, none triggered: {decision['reasons']}")
    else:
        logger.warning(
            f"Retrain recommended (reasons: {decision['reasons']}), but detector "
            "training needs a GPU this machine doesn't have - a human must run "
            "the Kaggle notebook and drop the export for backfill/registration."
        )
    data_prep_pipeline()
    return "Completed"


@task
def flaky_step(_state={"n": 0}):
    _state["n"] += 1
    if _state["n"] < 3:
        raise CommandFailed(f"simulated transient failure, attempt {_state['n']}")
    return f"succeeded on attempt {_state['n']}"


@task
def always_failing_step():
    raise CommandFailed("this step always fails, on purpose - demonstrates handled failure")


@flow(name="resilience-demo")
def resilience_demo():
    """Demonstrates the error-handling mechanics live: a step that fails
    twice then succeeds (visible retries), and a step that always fails,
    caught and logged rather than crashing the flow."""
    logger = get_run_logger()
    flaky_with_retries = flaky_step.with_options(retries=3, retry_delay_seconds=1)
    result = flaky_with_retries()
    logger.info(result)
    try:
        always_failing_step()
    except CommandFailed as exc:
        logger.error(f"expected failure, handled without crashing the flow: {exc}")
    return "Completed"


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "data-prep"
    if name == "data-prep":
        data_prep_pipeline()
    elif name == "continuous":
        continuous_training(force="--force" in sys.argv)
    elif name == "resilience":
        resilience_demo()
    else:
        print(f"unknown flow: {name}")
        sys.exit(1)
