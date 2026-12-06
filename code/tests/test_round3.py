"""Unit tests for round 3: clean_split (incident keys, latest version, one row per incident, folds),
labels, narrative cleaning, leaky-term removal, weighted metrics and the protocol splits."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import clean_split as CS  # noqa: E402
import round3 as R  # noqa: E402
import sgo_lib as L  # noqa: E402


def frame(rows):
    cols = ["Report ID", "Report Version", "Report Type", "Incident Date", "Same Incident ID",
            "Reporting Entity", "Operating Entity"]
    df = pd.DataFrame(rows, columns=cols)
    df["_row"] = np.arange(len(df))
    df["_ver"] = df["Report Version"].astype(int)
    return df


ROWS = [
    ["A1", "1", "10-Day Update", "MAY-2024", "s1", "Waymo LLC", "Waymo LLC"],
    ["A1", "2", "Update", "MAY-2024", "s1", "Waymo LLC", "Waymo LLC"],
    ["B1", "1", "10-Day Update", "MAY-2024", "s1", "Transdev Alternative Services", "Waymo LLC."],
    ["C1", "1", "10-Day Update", "JUN-2024", "", "Zoox, Inc.", "Zoox Inc"],
    ["D1", "1", "10-Day Update", "JUN-2024", "s2", "Cruise LLC", "Cruise LLC"],
    ["D1", "2", "Update", "JUN-2024", "s3", "Cruise LLC", "Cruise LLC"],
    ["E1", "1", "10-Day Update", "JUN-2024", "s3", "General Motors, LLC", "Cruise LLC"],
    ["F1", "1", "Monthly - No Incident", "", "", "X", "X"],
]


def test_crash_rows_and_keys():
    df = CS.crash_rows(frame(ROWS))
    assert len(df) == 7
    k = CS.incident_keys(df)
    assert k.iloc[0] == k.iloc[1] == k.iloc[2] == "I:A1"
    assert k.iloc[3] == "I:C1"
    # D1 changes Same Incident ID s2 -> s3; E1 has s3: one incident across the drift
    assert k.iloc[4] == k.iloc[5] == k.iloc[6] == "I:D1"
    assert k.nunique() == 3


def test_latest_and_clean():
    df = CS.crash_rows(frame(ROWS))
    last = df.loc[CS.latest_index(df)]
    assert sorted(zip(last["Report ID"], last["Report Version"])) == [
        ("A1", "2"), ("B1", "1"), ("C1", "1"), ("D1", "2"), ("E1", "1")]
    c = CS.clean_incidents(df)
    assert list(c["incident_key"]) == ["I:A1", "I:C1", "I:D1"]
    assert list(c["Report ID"]) == ["A1", "C1", "D1"]  # operator's report preferred
    assert list(c["Report Version"]) == ["2", "1", "2"]
    assert list(c["reports_in_incident"]) == [2, 1, 2]
    assert list(c["rows_in_incident"]) == [3, 1, 3]


def test_operator_matches_sgo_lib():
    for a, b in [("Waymo LLC", "Waymo LLC."), ("Transdev Alternative Services", "Waymo LLC"),
                 ("General Motors, LLC", "Cruise LLC"), ("Zoox, Inc.", "Zoox Inc"), ("", "x")]:
        assert CS.is_operator(a, b) == L.is_operator(a, b)
        assert CS.entity_key(a) == L.entity_key(a)


def test_incident_folds_balanced_and_deterministic():
    keys = [f"I:{i}" for i in range(23)]
    f1 = CS.incident_folds(keys, 5, 101)
    f2 = CS.incident_folds(list(reversed(keys)), 5, 101)
    assert f1 == f2
    sizes = np.bincount(list(f1.values()))
    assert sizes.max() - sizes.min() <= 1


def test_labels():
    assert R.vru_label("Non-Motorist: Cyclist") == 1.0
    assert R.vru_label(" Motorcycle ") == 1.0
    assert R.vru_label("Passenger Car") == 0.0
    assert np.isnan(R.vru_label("Unknown")) and np.isnan(R.vru_label(""))
    assert R.injury_label("fatal") == 1.0 and R.injury_label("none") == 0.0
    assert np.isnan(R.injury_label("unknown"))


def test_narrative_cleaning_and_leaky_terms():
    assert R.clean_narrative("[REDACTED, MAY CONTAIN CONFIDENTIAL BUSINESS INFORMATION]", "") == ""
    assert R.clean_narrative("Some text", "Y") == ""
    assert R.clean_narrative("On [XXX] the AV  stopped", " ") == "on the av stopped"
    cfg3 = json.loads(R.CFG3_PATH.read_text())
    t = R.strip_terms(["passenger was injured and transported to hospital; paint scuffed; pain reported"],
                      cfg3["leaky_terms"]["any_injury"])[0]
    assert "injur" not in t and "hospital" not in t and "transported" not in t
    assert "paint" in t and " pain " not in f" {t} "
    t2 = R.strip_terms(["a cyclist on a bike hit the av; pedestrians walking"],
                       cfg3["leaky_terms"]["vulnerable_road_user"])[0]
    assert t2 == "a on a hit the av;"


def test_weighted_metrics_match_sklearn():
    from sklearn.metrics import f1_score, roc_auc_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.random(200), 2)
    p = (s >= 0.5).astype(int)
    w = rng.integers(0, 4, 200).astype(float)
    rep = np.repeat(np.arange(200), w.astype(int))
    assert abs(R.w_macro_f1(y, p, w) - f1_score(y[rep], p[rep], average="macro")) < 1e-12
    assert abs(R.w_auroc(y, s, w) - roc_auc_score(y[rep], s[rep])) < 1e-12
    assert abs(R.w_auroc(y, s, np.ones(200)) - roc_auc_score(y, s)) < 1e-12


def test_protocol_splits_grouping():
    n = 60
    y = np.array([0, 1] * 30)
    groups = np.array([f"g{i // 3}" for i in range(n)])
    comp = np.array(["big"] * 30 + ["mid"] * 25 + ["tiny"] * 5)
    idx = pd.Index(range(n))
    for tr, te in R.protocol_splits("P_clean", idx, y, groups, comp, 101, 5, 20):
        assert not set(groups[tr]) & set(groups[te])
    sp = R.protocol_splits("P_company", idx, y, groups, comp, 101, 5, 20)
    assert len(sp) == 3  # big, mid, pooled small
    for tr, te in sp:
        assert len(set(comp[te])) == 1 and not set(comp[tr]) & set(comp[te])
    cover = np.concatenate([te for _, te in R.protocol_splits("P_naive", idx, y, groups, comp, 101, 5, 20)])
    assert sorted(cover) == list(range(n))


def test_frozen_config_hash():
    R.load_cfg3()
