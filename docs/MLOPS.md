# MLOps: the 7 points, from proof to demo

For each point: what exists, where the code is, what to show in a UI, and
what was actually run versus only written. Paths are relative to the repo
root. This mirrors the structure of a sibling course project
(cv-quality-mlops/"AquaSat") but is scoped to what this project's setup
actually allows: the detector/classifier are trained on Kaggle (GPU, two
real runs so far), not locally, and the DVC remote here is a local folder,
not a shared one - both limits are called out below rather than hidden.

## Setting up the demo (once)

```bash
pip install -r app/backend/requirements.txt -r requirements-mlops.txt

# terminal 1: the app
uvicorn main:app --app-dir app/backend --port 8000
# terminal 2: MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
# terminal 3: Prefect
prefect server start
```

Interfaces: app http://127.0.0.1:8000, monitoring dashboard
http://127.0.0.1:8000/static/monitoring.html, MLflow http://127.0.0.1:5000,
Prefect http://127.0.0.1:4200.

---

## 1. Code and data versioning

| | |
|---|---|
| Code | Git. |
| Data and models | **DVC**: `data_yolo` (training images/labels), `results_run1`/`results_run2` (the two Kaggle training runs' full outputs, model cards included), `app/backend/kb_sources` (RAG source documents), and the four served model files under `app/backend/models/*.onnx` + `.tflite` are tracked by `.dvc` files (small, in git); their content lives in the DVC cache and the local remote. These four model files were previously committed directly to git - migrated to DVC with `git rm --cached` + `dvc add` so model weights are versioned the same way as the training data, not as raw git blobs. |
| Pipeline | `dvc.yaml`: 3 stages (`ingest_kb`, `eval_face_crop`, `eval_framing_robustness`) - the subset of the project that is actually reproducible on this machine. Training itself runs on Kaggle (GPU); its outputs are DVC-tracked as data (`results_run1`/`results_run2`), not as a pipeline stage, since there is no local step that produces them. `dvc.lock` pins dependency/output hashes. |
| Link code/data/result | `dvc status` detects when a dependency changed (confirmed live: editing `models.py` during a lint pass made `eval_face_crop`/`eval_framing_robustness` show as stale until `dvc commit -f`); `dvc repro <stage>` reruns only what's stale; `dvc metrics show` compares metrics across commits. |

Demo:

```bash
dvc dag                                              # pipeline graph
dvc status                                           # "Data and pipelines are up to date."
dvc metrics show app/backend/reports/*.json
```

Verified: `dvc repro` ran all 3 stages for real this session (ingest_kb
re-embedded 51 KB chunks; the two eval stages reran CV inference and wrote
real metrics JSON); `dvc push` sent 2,271+ files to the remote and reports
up to date afterwards.
**Limit**: the remote is a local folder (`C:/Users/HP/dvc-remote/skin-detector`),
so neither CI nor another machine can `dvc pull` it - CI's test job runs
without the real weights for this reason (see point 5), and CD's `dvc pull`
step is a documented no-op until `DVC_REMOTE_URL` points at real shared
storage.

## 2. MLflow experiments: params and metrics

Code: `mlops/tracking.py` (`log_experiment` - tags every run with the git
commit/branch/dirty flag; a logging failure is caught and never breaks the
caller, tested in `mlops/tests/test_tracking.py`).

Experiments:
- `skin-detector-detection` - the two Kaggle runs, **backfilled** by
  `mlops/backfill_mlflow.py` from their own `summary.json`/`test_metrics.csv`
  (tagged `source=backfill`; every metric is read from those files, nothing
  recomputed or invented). Includes the actual exported ONNX files as run
  artifacts.
- `skin-detector-cv-eval` - **live** runs from this session's own evaluation
  scripts (`mlops/log_eval_runs.py`), logging the real face-crop-impact and
  framing-robustness numbers produced by `dvc repro`.
- `rag-evaluation` - a live, deterministic non-regression check
  (`mlops/rag_eval.py`) of the retrieval layer that grounds every chat
  answer: 10 fixed scenarios, 10/10 passing, logged as `pass_rate`.

To show: Experiments tab, `skin-detector-detection`, select both runs,
Compare - same test sets, run2 (two-stage, +rfacne data) trades a slightly
lower acne AP50 (fsp 0.261 vs 0.293) for blackhead/whitehead/dark_spot
moving from weak to fair. In `skin-detector-cv-eval`, sort the
`framing-robustness-face-fraction-*` runs by `face_fraction` to see
`recall_crop_on` stay flat (~0.31) while `recall_crop_off` collapses
(0.317 -> 0.154) as the simulated photo zooms out.
**Limit**: `rag-evaluation` only exercises the deterministic keyword-retrieval
layer, not Groq's free-form generation - there is no fixed expected output to
score generation against, and running it would burn API quota every CI run.

## 3. Model Registry

Code: `mlops/registry.py` (`register_version`, `set_alias`,
`promote_if_better`). Three models registered by `mlops/register_models.py`:

| Model | Versions and aliases |
|---|---|
| `skin-lesion-detector-stage1` | v1 `previous` (run1, single-stage yolov8s), v2 `champion` (run2, stage 1 of the two-stage pipeline - promoted for broader class coverage, **not** because acne AP50 improved; it didn't) |
| `skin-lesion-classifier-stage2` | v1 `champion` (run2's ResNet-18 crop classifier; only version so far) |
| `skin-lesion-subtype` | v1 `champion`, tagged `status=experimental` (not validated on full face photos) |

Each version's description states the real metrics it was judged on and why
it was (or wasn't) promoted - not just "better".

To show: Models tab, `skin-lesion-detector-stage1`, both versions with their
aliases and descriptions; a version's Artifacts tab links back to its
source run.
**Found and fixed while building this**: `mlflow.artifacts.download_artifacts`
on a `models:/name@alias` URI returns an *empty directory* for a version
registered from a bare file artifact (not an `mlflow.*.log_model` directory) -
confirmed with a byte-for-byte roundtrip test. `registry.download_version_by_alias`
instead resolves the version's own `runs:/...` source URI, which works
(verified: downloaded the real 44,965,902-byte `skin_stage1.onnx` this way).

## 4. Orchestration, interface, error handling

Code: `orchestration/flows.py` (Prefect).

Flows:
- `training-pipeline` (`data_prep_pipeline`): validates `data_yolo` exists,
  `dvc repro`s all 3 pipeline stages, logs the fresh eval runs to MLflow,
  runs the RAG non-regression check, then `dvc commit -f && dvc push`.
- `continuous-training`: reads `mlops.monitoring.retrain_decision()`; if
  nothing triggers (or `--force` isn't passed) it still runs the
  training-pipeline's local steps and logs why no retrain was needed. If a
  retrain *is* warranted, it logs that explicitly and stops short of
  retraining - this repo's detector training needs a GPU this machine
  doesn't have. A real retrain is a human running the Kaggle notebook and
  dropping the export under `results_runN/` for
  `backfill_mlflow.py`/`register_models.py` to pick up. This boundary is
  stated in the flow's own log output, not hidden.
- `resilience-demo`: one task that fails twice then succeeds (visible
  retries), one that always fails, caught without crashing the flow.

Error handling:

| Mechanism | Where |
|---|---|
| A failing shell command raises `CommandFailed` with its stderr tail - never swallowed | `run_command` |
| Retries with backoff for the DVC repro steps (10s, 60s) and the DVC push step | `dvc_repro`, `dvc_commit_and_push` |
| `on_failure`/`on_completion` hooks write a durable trace to `reports/orchestration.log` | `notify_failure`, `notify_completion` |
| `validate_data` stops the flow before anything else runs if `data_yolo` is missing | `validate_data` |
| A step that always fails is caught and logged, not left to crash the flow | `resilience_demo` |

Demo:

```bash
python orchestration/flows.py data-prep
python orchestration/flows.py continuous
python orchestration/flows.py resilience
```

Verified live this session: `data-prep` completed all 6 tasks (validate,
3x dvc_repro, mlflow logging, rag eval, dvc push) end to end, twice; `resilience`
showed the flaky task retry twice then succeed, and the always-failing task
caught and logged, flow finishing `Completed`; `reports/orchestration.log`
contains real `OK`/`FAILURE` lines from these runs (and from the test
suite's own failure-path test).
`orchestration/deploy.py` registers weekly/daily cron deployments via
`prefect.serve()` - defined and demonstrable, not an always-on scheduler in
this environment.

## 5. CI: tests run in the pipeline

`.github/workflows/ci.yml`, three jobs: `lint` (ruff over
`app/backend mlops orchestration` - the actively maintained code; the older
notebook-generation scripts under `training/` like `build_twostage.py`
are deliberately excluded, not cleaned up), `test` (pytest with coverage,
JUnit + coverage XML as artifacts), `pipeline` (`dvc dag` validates
`dvc.yaml` parses and the graph is well-formed).

Verified locally (the exact commands CI runs): `ruff check app/backend mlops
orchestration` - all checks passed; `pytest app/backend/tests mlops/tests
orchestration/tests --cov=... ` - **65 passed**, 62% line coverage; `dvc dag`
and `dvc dag --outs` both work from a clean metadata checkout, no cache
needed.
**Limit**: the workflow hasn't run on GitHub itself yet. The `test` job
also cannot load the real ONNX weights (point 1's limit) - checked that no
existing test actually does; if that changes, this job needs a reachable
DVC remote first.

## 6. CD and CT

**CD** (`.github/workflows/cd.yml`): after CI succeeds on `main`, or on a
`v*` tag, builds the `Dockerfile` image, starts it, curls `/health` and
`/metrics`, then pushes to `ghcr.io` (tags: short SHA, `main`, and on a tag
also the version + `latest`). A `dvc pull` step runs only if `DVC_REMOTE_URL`
is set as a secret - it isn't yet, so today's image serves without the real
detector weights (health check still passes; a `/scan` call would fail -
`models.py` has no fallback for missing detector/classifier weights, unlike
the face-crop step which degrades gracefully if its `.tflite` is missing).
Not run on GitHub; the Docker daemon was not available in this environment
to validate the build locally either, so the Dockerfile/compose file are
validated by review, not by a live build (same limitation the
cv-quality-mlops project documented for the same reason).

**CT** (`.github/workflows/ct.yml`): runs weekly (and on manual dispatch),
testing the continuous-training *decision mechanism* (drift/confidence
checks, the Prefect flow, the promotion gate) via `pytest mlops/tests
orchestration/tests`. It cannot retrain the detector - no GPU on the
runner. A real retrain is the same human-runs-Kaggle step described in
point 4.

## 7. Monitoring: system and model

Code: `app/backend/main.py` (`/metrics`, `/monitoring`, `/health`),
`mlops/monitoring.py` (drift + prediction-quality logic),
`static/monitoring.html`, `monitoring/prometheus.yml`, `docker-compose.yml`.

System level (`GET /metrics`, Prometheus format): request count and latency
labeled by **route template** (e.g. `/scan/{scan_id}`), never the resolved
URL - tested directly (`test_metrics_label_by_route_template_not_resolved_url`)
by hitting `/scan/111` and `/scan/222` and confirming neither id appears as
a label value, only the template.

Model level (`GET /monitoring`, JSON; rendered at `/static/monitoring.html`):

| What | How |
|---|---|
| Prediction quality | mean confidence across recent scans, read straight from `Scan.result` rows already stored by the app (`load_recent_scan_confidences`) |
| Data drift | brightness/contrast/sharpness, PSI **and** Kolmogorov-Smirnov; a variable is flagged only if both agree (`check_drift`) - reduces false alarms from either test alone |
| Decision | `retrain_decision()`: flags drift + a mean-confidence floor; read by the `continuous-training` flow |

Demo:

```bash
python mlops/monitoring.py simulate-drift
```

Measured in this demo (real numbers from this session's run, not fixed):
brightness 137.0 -> 61.2 (PSI 12.4), contrast 54.3 -> 24.4 (PSI 11.2),
sharpness 222.9 -> 46.5 (PSI 2.7) - all three flagged, both tests agreeing,
KS p < 0.0001 on every variable.
**Limit**: this app doesn't have enough real traffic yet for drift detection
to mean anything on its own; `simulate-drift` darkens real test photos to
prove the PSI/KS mechanism actually fires, it is not a report of a real
production incident.

## Known gaps across all 7 points

- `mlflow.db`/`mlruns/` and the DVC remote are both local-only - a second
  machine (or CI) cannot see this project's experiment history or pull its
  data/models without first pointing both at shared storage.
- `docker-compose.yml`'s Prometheus service was written to scrape `/metrics`
  but never started (no Docker daemon here) - validated by review only.
- Coverage is 62% - orchestration's `deploy.py` (0%, needs a live Prefect
  server to exercise) and parts of `flows.py`'s `data_prep_pipeline`/
  `continuous_training` bodies (exercised live manually, not under pytest
  with coverage instrumentation) pull the number down.
