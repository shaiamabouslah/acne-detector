import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mlops import monitoring


def test_psi_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    sample = rng.normal(50, 10, 500)
    assert monitoring.psi(sample, sample) < 1e-6


def test_psi_large_for_shifted_distribution():
    rng = np.random.default_rng(0)
    reference = rng.normal(50, 10, 500)
    shifted = rng.normal(20, 10, 500)
    assert monitoring.psi(reference, shifted) > monitoring.PSI_ALERT


def test_check_drift_flags_only_when_psi_and_ks_agree():
    rng = np.random.default_rng(0)
    reference = {"brightness": rng.normal(100, 15, 300)}
    current_same = {"brightness": rng.normal(100, 15, 300)}
    current_shifted = {"brightness": rng.normal(55, 15, 300)}

    report_same = monitoring.check_drift(reference, current_same)
    report_shifted = monitoring.check_drift(reference, current_shifted)

    assert report_same["brightness"]["flagged"] is False
    assert report_shifted["brightness"]["flagged"] is True


def test_load_recent_scan_confidences_reads_real_schema(tmp_path):
    db_path = tmp_path / "app.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE scans (id INTEGER, created_at TEXT, result TEXT)")
    report = [{"id": "acne", "confidence": 0.7}, {"id": "wrinkles", "confidence": 0.2}]
    conn.execute("INSERT INTO scans VALUES (1, '2026-01-01', ?)", (json.dumps(report),))
    conn.commit()
    conn.close()

    confidences = monitoring.load_recent_scan_confidences(db_path)
    assert sorted(confidences) == [0.2, 0.7]


def test_retrain_decision_flags_low_confidence(tmp_path, monkeypatch):
    monkeypatch.setattr(monitoring, "load_recent_scan_confidences", lambda: [0.05, 0.08, 0.03])
    decision = monitoring.retrain_decision(min_mean_confidence=0.15)
    assert decision["retrain_needed"] is True
    assert "confidence" in decision["reasons"][0]


def test_retrain_decision_no_reasons_when_healthy(monkeypatch):
    monkeypatch.setattr(monitoring, "load_recent_scan_confidences", lambda: [0.8, 0.75, 0.9])
    decision = monitoring.retrain_decision(min_mean_confidence=0.15)
    assert decision["retrain_needed"] is False
    assert decision["reasons"] == []
