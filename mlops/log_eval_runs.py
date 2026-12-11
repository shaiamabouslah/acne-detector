"""Logs this session's own CV evaluation runs (face-crop impact, framing
robustness) into MLflow - live runs, not backfilled, since these were run
fresh via the dvc.yaml pipeline (dvc repro). Run after the dvc.yaml
eval_face_crop / eval_framing_robustness stages have produced their reports.

Usage: python mlops/log_eval_runs.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mlops.tracking import log_experiment

EXPERIMENT = "skin-detector-cv-eval"
BACKEND = ROOT / "app" / "backend"


def log_face_crop_impact():
    report = json.loads((BACKEND / "reports" / "face_crop_eval.json").read_text())
    metrics = {
        "overall_recall_crop_off": report["overall_recall_crop_off"],
        "overall_recall_crop_on": report["overall_recall_crop_on"],
        "n_gt_total": report["n_gt_total"],
    }
    for cls, vals in report["per_class"].items():
        if vals["recall_crop_off"] is not None:
            metrics[f"recall_off_{cls}"] = vals["recall_crop_off"]
        if vals["recall_crop_on"] is not None:
            metrics[f"recall_on_{cls}"] = vals["recall_crop_on"]
    run_id = log_experiment(
        EXPERIMENT, "face-crop-impact-on-test-set",
        params={"test": "pre-cropped fsp+spd test set", "iou_threshold": 0.3},
        metrics=metrics,
        artifacts=[BACKEND / "reports" / "face_crop_eval.json"],
        tags={"eval_type": "face_crop_impact"},
    )
    print(f"face_crop_impact logged: {run_id}")


def log_framing_robustness():
    path = BACKEND / "reports" / "framing_robustness_eval.json"
    report = json.loads(path.read_text())
    fractions = sorted({k.rsplit("_at_", 1)[1] for k in report})
    for frac in fractions:
        off, on = report[f"recall_crop_off_at_{frac}"], report[f"recall_crop_on_at_{frac}"]
        metrics = {
            "recall_crop_off": off,
            "recall_crop_on": on,
            "delta": round(on - off, 4),
            "n_gt_off": report[f"n_gt_off_at_{frac}"],
            "n_gt_on": report[f"n_gt_on_at_{frac}"],
        }
        run_id = log_experiment(
            EXPERIMENT, f"framing-robustness-face-fraction-{frac}",
            params={"face_fraction": float(frac), "iou_threshold": 0.3,
                    "variants_per_image": 2},
            metrics=metrics,
            tags={"eval_type": "framing_robustness"},
        )
        print(f"framing_robustness face_fraction={frac} logged: {run_id}")
    log_experiment(
        EXPERIMENT, "framing-robustness-full-report",
        artifacts=[path],
        tags={"eval_type": "framing_robustness_report"},
    )


if __name__ == "__main__":
    log_face_crop_impact()
    if (BACKEND / "reports" / "framing_robustness_eval.json").exists():
        log_framing_robustness()
    else:
        print("framing_robustness_eval.json not found yet, skipping")
