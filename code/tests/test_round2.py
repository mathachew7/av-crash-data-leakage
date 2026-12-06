"""Unit tests for round-2 helpers: punctuation normalisation, base-rate agreement, speed bins,
and the label-noise pipeline on synthetic reports."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq1_engine as E  # noqa: E402
import round2 as R  # noqa: E402
from test_rq1 import CFG, make_rows  # noqa: E402


def test_punct_norm():
    assert R.punct_norm("Waymo LLC.") == R.punct_norm("waymo  llc") == "waymo llc"
    assert R.punct_norm("Mercedes-Benz") == "mercedes benz"
    assert R.punct_norm("Beep, Inc.") == "beep inc"


def test_base_rate_agreement():
    a = np.array(["none"] * 9 + ["injury"], dtype=object)
    b = np.array(["none"] * 8 + ["injury"] * 2, dtype=object)
    br = R.base_rate_agreement(a, b)
    assert abs(br["expected_independent_marginals"] - (0.9 * 0.8 + 0.1 * 0.2)) < 1e-12
    assert abs(br["expected_pooled_base_rate"] - (0.85 ** 2 + 0.15 ** 2)) < 1e-12
    assert abs(br["majority_class_share"] - 0.85) < 1e-12


def test_speed_bin():
    assert R.speed_bin("0") == "0"
    assert R.speed_bin("12") == "6-15"
    assert R.speed_bin("45") == "31+"
    assert R.speed_bin("") == "unknown"
    assert R.speed_bin("-1") == "unknown"


def test_macro_f1():
    y = np.array([0, 0, 1, 1])
    assert R.macro_f1(y, y) == 1.0
    assert R.macro_f1(y, np.array([0, 0, 0, 0])) < 0.5


def test_label_noise_runs_and_counts_differences():
    rows = []
    for i in range(60):
        inj = "Minor" if i % 4 == 0 else "No Injuries Reported"
        state = "CA" if i % 4 == 0 else "AZ"
        rows.append({"Report ID": f"r{i}", "Report Version": "1", "Same Incident ID": f"s{i}",
                     "Highest Injury Severity Alleged": inj, "State": state})
        if i < 3:  # three reports change label in a second version
            new = "No Injuries Reported" if inj == "Minor" else "Minor"
            rows.append({"Report ID": f"r{i}", "Report Version": "2", "Same Incident ID": f"s{i}",
                         "Highest Injury Severity Alleged": new, "State": state})
    df = make_rows(rows)
    P = E.prepare(df, CFG, "archive")
    res, per = R.label_noise(df, P, CFG)
    assert res["reports"] == 60
    assert res["labels_differ"] == 3
    assert (per.fold >= 0).all()
    assert set(per.pred_trained_first) <= {0, 1}
    assert 0 <= res["macro_f1"]["trained_latest_eval_latest"] <= 1
