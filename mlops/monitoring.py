"""Model-level monitoring: prediction-quality signal from real scans already
stored in app.db, and data-drift detection (image statistics) with a
reproducible simulate-drift demo, since this app does not yet have enough
real traffic for drift detection to be meaningful on its own.

A variable is only flagged as drifting if BOTH the PSI and the
Kolmogorov-Smirnov test agree - reduces false alarms from either test alone.
"""
import json
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "app" / "backend" / "app.db"

PSI_WARN = 0.1
PSI_ALERT = 0.25


def load_recent_scan_confidences(db_path=DB_PATH, limit=500):
    """Returns a flat list of per-concern confidence scores from the most
    recent scans actually stored by the app."""
    if not Path(db_path).exists():
        return []
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT result FROM scans ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    confidences = []
    for (result_json,) in rows:
        try:
            report = json.loads(result_json) if isinstance(result_json, str) else result_json
        except (TypeError, json.JSONDecodeError):
            continue
        confidences.extend(r["confidence"] for r in report)
    return confidences


def image_stats(image_path_or_array):
    """brightness, contrast, sharpness - the same cheap, interpretable triplet
    a real-world drift monitor would compute per uploaded photo."""
    if isinstance(image_path_or_array, (str, Path)):
        img = cv2.imread(str(image_path_or_array))
    else:
        img = image_path_or_array
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def psi(reference, current, bins=10):
    """Population Stability Index between two 1-D samples."""
    reference, current = np.asarray(reference, dtype=float), np.asarray(current, dtype=float)
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_frac = np.clip(ref_counts / max(len(reference), 1), 1e-6, None)
    cur_frac = np.clip(cur_counts / max(len(current), 1), 1e-6, None)
    return float(np.sum((cur_frac - ref_frac) * np.log(cur_frac / ref_frac)))


def check_drift(reference_by_var, current_by_var):
    """For each variable present in both dicts of 1-D samples, runs PSI + KS
    and flags it only if both agree it has drifted (PSI >= PSI_WARN and the
    KS test rejects the same-distribution null at p < 0.05)."""
    report = {}
    for var in reference_by_var:
        if var not in current_by_var:
            continue
        ref, cur = reference_by_var[var], current_by_var[var]
        psi_value = psi(ref, cur)
        ks_stat, ks_p = scipy_stats.ks_2samp(ref, cur)
        flagged = bool(psi_value >= PSI_WARN and ks_p < 0.05)
        report[var] = {
            "psi": round(psi_value, 4),
            "ks_statistic": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_p), 4),
            "flagged": flagged,
            "reference_mean": round(float(np.mean(ref)), 3),
            "current_mean": round(float(np.mean(cur)), 3),
        }
    return report


def retrain_decision(reference_by_var=None, current_by_var=None, min_mean_confidence=0.15):
    """Combines drift flags and a basic prediction-quality floor into a single
    retrain-or-not decision with reasons, read by the continuous-training flow."""
    reasons = []
    if reference_by_var and current_by_var:
        drift = check_drift(reference_by_var, current_by_var)
        for var, d in drift.items():
            if d["flagged"]:
                reasons.append(f"drift in {var}: PSI={d['psi']}, KS p={d['ks_pvalue']}")
    confidences = load_recent_scan_confidences()
    if confidences:
        mean_conf = sum(confidences) / len(confidences)
        if mean_conf < min_mean_confidence:
            reasons.append(f"mean prediction confidence {mean_conf:.3f} below floor {min_mean_confidence}")
    return {"retrain_needed": bool(reasons), "reasons": reasons}


def simulate_drift(n=40):
    """Reproducible demo: computes image-stat drift between normal test
    photos and artificially darkened copies of the same photos, and shows the
    PSI/KS alert actually firing. Prints real, freshly measured numbers."""
    sys.path.insert(0, str(ROOT / "app" / "backend"))
    data_dir = ROOT / "data_yolo" / "images"
    photos = sorted((data_dir / "test_fsp").glob("*.jpg"))[:n] + sorted((data_dir / "test_spd").glob("*.jpg"))[:n]
    if not photos:
        print("No test photos found under data_yolo/images - run from a checkout with DVC data pulled.")
        return

    reference = {"brightness": [], "contrast": [], "sharpness": []}
    current = {"brightness": [], "contrast": [], "sharpness": []}
    for p in photos:
        img = cv2.imread(str(p))
        if img is None:
            continue
        stats_normal = image_stats(img)
        dark = (img.astype(np.float32) * 0.45).astype(np.uint8)
        stats_dark = image_stats(dark)
        for k in reference:
            reference[k].append(stats_normal[k])
            current[k].append(stats_dark[k])

    report = check_drift(reference, current)
    print(f"{'variable':<12}{'ref_mean':<12}{'cur_mean':<12}{'PSI':<10}{'KS p':<10}{'flagged':<8}")
    for var, d in report.items():
        print(f"{var:<12}{d['reference_mean']:<12}{d['current_mean']:<12}{d['psi']:<10}{d['ks_pvalue']:<10}{d['flagged']:<8}")
    return report


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "simulate-drift":
        simulate_drift()
    else:
        print(retrain_decision())
