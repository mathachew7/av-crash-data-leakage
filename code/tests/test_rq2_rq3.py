"""Unit tests for co-reporter pairing, the permutation null, fast kappa/AC1, and the
record-selection sensitivity counts on synthetic incidents."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_rq2  # noqa: E402
import p7_rq3  # noqa: E402
import rq1_engine as E  # noqa: E402
import sgo_lib as L  # noqa: E402
from test_rq1 import CFG, make_rows  # noqa: E402


def incidents():
    # S1: Cruise (operator) and GM report the same crash; GM's second version raises severity.
    # S2: Waymo alone, two versions, Unknown -> Minor.
    # S3: three entities (excluded from RQ2 pairs, counted).
    # S4: GM files two reports for the same incident with Cruise; the later one is kept.
    return make_rows([
        {"Report ID": "c1", "Report Version": "1", "Same Incident ID": "S1", "Reporting Entity": "Cruise LLC",
         "Operating Entity": "Cruise LLC", "Highest Injury Severity Alleged": "No Injuries Reported",
         "Incident Date": "MAR-2023", "City": "San Francisco"},
        {"Report ID": "g1", "Report Version": "1", "Same Incident ID": "S1", "Reporting Entity": "General Motors, LLC",
         "Operating Entity": "Cruise LLC", "Highest Injury Severity Alleged": "No Injuries Reported",
         "Incident Date": "MAR-2023", "City": "San Francisco"},
        {"Report ID": "g1", "Report Version": "2", "Same Incident ID": "S1", "Reporting Entity": "General Motors, LLC",
         "Operating Entity": "Cruise LLC", "Highest Injury Severity Alleged": "Minor",
         "Incident Date": "MAR-2023", "City": "", "Report Submission Date": "MAY-2024"},
        {"Report ID": "w1", "Report Version": "1", "Same Incident ID": "S2", "Reporting Entity": "Waymo LLC",
         "Operating Entity": "Waymo LLC", "Highest Injury Severity Alleged": "Unknown", "Incident Date": "JAN-2024"},
        {"Report ID": "w1", "Report Version": "2", "Same Incident ID": "S2", "Reporting Entity": "Waymo LLC",
         "Operating Entity": "Waymo LLC", "Highest Injury Severity Alleged": "Minor", "Incident Date": "JAN-2024"},
        {"Report ID": "x1", "Report Version": "1", "Same Incident ID": "S3", "Reporting Entity": "X"},
        {"Report ID": "y1", "Report Version": "1", "Same Incident ID": "S3", "Reporting Entity": "Y"},
        {"Report ID": "z1", "Report Version": "1", "Same Incident ID": "S3", "Reporting Entity": "Z"},
        {"Report ID": "c2", "Report Version": "1", "Same Incident ID": "S4", "Reporting Entity": "Cruise LLC",
         "Operating Entity": "Cruise LLC", "Incident Date": "MAR-2023"},
        {"Report ID": "g2", "Report Version": "1", "Same Incident ID": "S4", "Reporting Entity": "General Motors, LLC",
         "Operating Entity": "Cruise LLC", "Incident Date": "MAR-2023", "Report Submission Date": "JAN-2024"},
        {"Report ID": "g3", "Report Version": "1", "Same Incident ID": "S4", "Reporting Entity": "General Motors, LLC",
         "Operating Entity": "Cruise LLC", "Incident Date": "MAR-2023", "Report Submission Date": "FEB-2024",
         "City": "Austin"},
    ])


def test_pairing_counts_and_latest_version():
    pairs, info, fields = p6_rq2.build_pairs_from(incidents(), CFG)
    assert info["incidents_2_entities"] == 2 and info["incidents_3plus_entities"] == 1
    assert info["incident_entity_cells_with_multiple_reports"] == 1
    p = pairs.set_index("sid")
    assert set(p.index) == {"s1", "s4"}
    # S1 uses GM's latest version: Minor vs Cruise's no injury, City blank on GM's side
    assert p.loc["s1", "A::" + p6_rq2.INJ] == "none" and p.loc["s1", "B::" + p6_rq2.INJ] == "injury"
    assert p.loc["s1", "B::City"] == L.MISSING
    assert p.loc["s1", "op_a"] and not p.loc["s1", "op_b"]
    # S4 keeps GM's later report g3
    assert p.loc["s4", "report_b"] == "g3"
    assert "Reporting Entity" not in fields


def test_null_partners_never_self_and_same_stratum():
    pairs = pd.DataFrame({"pair": ["a"] * 4 + ["b"] * 3 + ["c"], "year": [1, 1, 1, 2, 1, 1, 1, 1]})
    partners, in_null = p6_rq2.null_partners(pairs, 200, np.random.default_rng(0))
    assert list(in_null) == [True, True, True, False, True, True, True, False]
    for d in range(200):
        for i in np.flatnonzero(in_null):
            j = partners[d, i]
            assert j != i
            assert pairs.pair[j] == pairs.pair[i] and pairs.year[j] == pairs.year[i]


def test_fast_kappa_ac1_match_reference():
    rng = np.random.default_rng(3)
    a = rng.choice(["x", "y", "z"], 80, p=[0.7, 0.2, 0.1])
    b = np.where(rng.random(80) < 0.8, a, rng.choice(["x", "y", "z"], 80))
    ca, cb, _ = p6_rq2.codes(a, b)
    k, g = p6_rq2.kappa_ac1(ca, cb)
    assert k == pytest.approx(L.cohen_kappa(a, b))
    assert g == pytest.approx(L.gwet_ac1(a, b))


def test_sensitivity_rules():
    df = incidents()
    P = E.prepare(df, CFG, "archive")
    inc = p7_rq3.incident_table(df, P, CFG).set_index("sid")
    s1 = inc.loc["S:s1"]
    assert s1.entity == "Cruise LLC"                 # operator preferred
    assert s1.operator_latest == "none"
    assert s1.other_entity == "injury"               # GM latest version
    assert s1.latest_recent == "injury"              # GM's report was updated last
    assert s1.maximum == "injury" and s1.minimum == "none"
    s2 = inc.loc["S:s2"]
    assert s2["first"] == "unknown" and s2.operator_latest == "injury"
    assert s2.maximum == "injury" and s2.minimum == "injury"
    assert inc.loc["S:s3", "reports"] == 3


def test_blank_incident_id_is_own_incident():
    df = make_rows([{"Report ID": "a", "Report Version": "1", "Same Incident ID": ""},
                    {"Report ID": "b", "Report Version": "1", "Same Incident ID": ""}])
    P = E.prepare(df, CFG, "archive")
    inc = p7_rq3.incident_table(df, P, CFG)
    assert sorted(inc.sid) == ["R:a", "R:b"]
