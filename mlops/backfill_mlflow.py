"""Logs the two Kaggle-trained detector runs (results_run1, results_run2) into
MLflow as proper experiment runs, tagged source=backfill, since they were
trained before MLflow was wired into this project. Every value here is read
from the runs' own summary.json/test_metrics.csv - nothing is invented or
recomputed. Safe to re-run: each call creates a new backfill run, so run once.

Usage: python mlops/backfill_mlflow.py
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mlops.tracking import log_experiment

EXPERIMENT = "skin-detector-detection"


def _read_test_metrics(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def backfill_run1():
    base = ROOT / "results_run1" / "files"
    summary = json.loads((base / "summary.json").read_text())
    rows = _read_test_metrics(base / "test_metrics.csv")

    params = {
        "run": "run1",
        "pipeline": "single-stage",
        "preset": summary["preset"],
        "selected_model": summary["selected"],
        "img_size": 960,
    }
    metrics = {f"val_AP50_{k}": v for k, v in summary["val_macro_AP50"].items()}
    metrics["onnx_latency_ms"] = summary["onnx_latency_ms"]
    metrics["robustness_original_macro_AP50"] = summary["robustness"][0]["macro_AP50"]
    metrics["robustness_blur_macro_AP50"] = summary["robustness"][2]["macro_AP50"]
    for row in rows:
        key = f"test_AP50_{row['source']}_{row['concern']}"
        metrics[key] = float(row["AP50"])
        metrics[f"test_F1_{row['source']}_{row['concern']}"] = float(row["F1"])
    fair_or_usable = {c for c, v in summary["verdict"].items() if v in ("fair", "usable")}
    metrics["mean_AP50_fair_or_usable"] = _mean(
        [float(r["AP50"]) for r in rows if r["concern"] in fair_or_usable]
    )
    for c in summary["acne_count"]:
        metrics[f"acne_count_spearman_{c['source']}"] = c["spearman"]

    artifacts = [base / f for f in ("model_card.md", "summary.json", "test_metrics.csv",
                                     "robustness.csv", "confusion_types.csv",
                                     "export/skin_detector.onnx")]
    run_id = log_experiment(
        EXPERIMENT, "run1-yolov8s-singlestage",
        params=params, metrics=metrics, artifacts=artifacts,
        tags={"source": "backfill", "date": "2026-12-03", "verdict_json": json.dumps(summary["verdict"])},
    )
    print(f"run1 logged: {run_id}")
    return run_id


def backfill_run2():
    base = ROOT / "results_run2" / "files"
    summary = json.loads((base / "summary.json").read_text())
    rows = _read_test_metrics(base / "test_metrics.csv")

    params = {
        "run": "run2",
        "pipeline": "two-stage",
        "preset": summary["preset"],
        "stage1_model": "yolov8s",
        "stage2_model": "resnet18",
        "extra_data": "rfacne",
    }
    metrics = {"onnx_latency_stage1_ms": summary["latency_ms"]["stage1"],
               "onnx_latency_stage2_50crops_ms": summary["latency_ms"]["stage2_50_crops"],
               "stage2_val_macro_F1": summary["stage2_val_macro_F1"],
               "background_rejected": summary["background_rejected"],
               "subtype_accuracy": summary["subtype"]["accuracy"],
               "subtype_macro_F1": summary["subtype"]["macro_F1"],
               "robustness_original_macro_AP50": summary["robustness"][0]["macro_AP50"],
               "robustness_blur_macro_AP50": summary["robustness"][2]["macro_AP50"]}
    for row in rows:
        key = f"test_AP50_{row['source']}_{row['concern']}"
        metrics[key] = float(row["AP50"])
        metrics[f"test_F1_{row['source']}_{row['concern']}"] = float(row["F1"])
    fair_or_usable = {c for c, v in summary["verdict"].items() if v in ("fair", "usable")}
    metrics["mean_AP50_fair_or_usable"] = _mean(
        [float(r["AP50"]) for r in rows if r["concern"] in fair_or_usable]
    )
    for c in summary["counting"]:
        metrics[f"acne_count_spearman_{c['source']}"] = c["spearman_acne"]

    artifacts = [base / f for f in ("model_card.md", "summary.json", "test_metrics.csv",
                                     "robustness.csv", "confusion_types.csv", "localisation.csv",
                                     "stage2_confusion.csv", "subtype_confusion.csv",
                                     "export/skin_stage1.onnx", "export/skin_stage2.onnx",
                                     "export/skin_subtype.onnx")]
    run_id = log_experiment(
        EXPERIMENT, "run2-twostage-rfacne",
        params=params, metrics=metrics, artifacts=artifacts,
        tags={"source": "backfill", "date": "2026-12-04", "verdict_json": json.dumps(summary["verdict"])},
    )
    print(f"run2 logged: {run_id}")
    return run_id


if __name__ == "__main__":
    backfill_run1()
    backfill_run2()
