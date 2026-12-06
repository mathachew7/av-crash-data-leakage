"""Unit tests on synthetic version chains: chaining, field diffs, Unknown and redaction
handling, severity mapping across both form generations, statistics."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rq1_engine as E  # noqa: E402
import sgo_lib as L  # noqa: E402

CFG = L.load_config()


def make_rows(rows):
    """rows: list of dicts with Report ID, Report Version and any field overrides."""
    cols = set()
    for f in CFG["fields"]:
        cols.add(f["column"])
        if f.get("unknown_flag"):
            cols.add(f["unknown_flag"])
        if f.get("cbi_flag"):
            cols.add(f["cbi_flag"])
    cols |= {"Report ID", "Report Version", "Report Type", "Report Submission Date", "Incident Date",
             "Narrative", "Narrative - CBI?", "Same Incident ID", "Same Vehicle ID",
             "Highest Injury Severity Alleged", "Reporting Entity", "Operating Entity"}
    base = {c: "" for c in cols}
    base.update({"Report Type": "Monthly", "Report Submission Date": "JAN-2024", "Incident Date": "JAN-2024",
                 "Highest Injury Severity Alleged": "No Injuries Reported", "Reporting Entity": "A Co",
                 "Operating Entity": "A Co", "Make": "Jaguar", "State": "CA", "Narrative": "text"})
    out = []
    for r in rows:
        x = dict(base)
        x.update(r)
        out.append(x)
    df = pd.DataFrame(out)
    df["_row"] = np.arange(len(df))
    df["_ver"] = pd.to_numeric(df["Report Version"]).astype("Int64")
    df["_file"] = "test"
    return df


# ---------------------------------------------------------------- chaining

def test_chain_complete_and_ordered():
    df = make_rows([{"Report ID": "r1", "Report Version": "2"}, {"Report ID": "r1", "Report Version": "1"},
                    {"Report ID": "r2", "Report Version": "1"}])
    ch = L.chains(df).set_index("report_id")
    assert ch.loc["r1", "n_versions"] == 2 and ch.loc["r1", "complete"]
    assert df.loc[ch.loc["r1", "first_idx"], "Report Version"] == "1"
    assert df.loc[ch.loc["r1", "last_idx"], "Report Version"] == "2"
    assert ch.loc["r2", "n_versions"] == 1


def test_chain_gap_is_incomplete():
    df = make_rows([{"Report ID": "r1", "Report Version": "1"}, {"Report ID": "r1", "Report Version": "3"}])
    assert not L.chains(df).iloc[0].complete


def test_chain_missing_v1_is_incomplete():
    df = make_rows([{"Report ID": "r1", "Report Version": "2"}, {"Report ID": "r1", "Report Version": "3"}])
    assert not L.chains(df).iloc[0].complete


# ---------------------------------------------------------------- normalisation

def test_formatting_only_is_not_a_revision():
    assert L.change_class("i-pace", "i-pace", "I-Pace", "I-PACE ") == "formatting_only"
    assert "formatting_only" not in L.REVISION_CLASSES


@pytest.mark.parametrize("old,new,cls", [
    (L.MISSING, "ca", "fill_in"), (L.UNKNOWN, "ca", "fill_in"), ("ca", "az", "correction"),
    ("ca", L.UNKNOWN, "retraction"), ("ca", L.MISSING, "retraction"), (L.REDACTED, "ca", "redaction_change"),
    ("ca", L.REDACTED, "redaction_change"), (L.MISSING, L.UNKNOWN, "unknown_token_change"),
    ("ca", "ca", "none")])
def test_change_classes(old, new, cls):
    assert L.change_class(old, new) == cls


def test_unknown_and_redacted_tokens():
    assert L.norm_value("Unknown, see Narrative", "value") == L.UNKNOWN
    assert L.norm_value("", "value", unknown_flag="Y") == L.UNKNOWN
    assert L.norm_value("   ", "value") == L.MISSING
    assert L.norm_value("[REDACTED, MAY CONTAIN CONFIDENTIAL BUSINESS INFORMATION]", "value") == L.REDACTED
    assert L.norm_value("[MAY CONTAIN PERSONALLY IDENTIFIABLE INFORMATION]", "value") == L.REDACTED
    assert L.norm_value("Yes", "value", cbi_flag="Y") == L.REDACTED
    assert L.norm_value("  San   Francisco ", "value") == "san francisco"


def test_flag_fields_blank_is_no():
    assert L.norm_value("", "flag") == "n"
    assert L.norm_value(" Y", "flag") == "y"


# ---------------------------------------------------------------- severity

@pytest.mark.parametrize("raw,cls", [
    ("Fatality", "fatal"), ("Serious", "injury"), ("Moderate", "injury"), ("Minor", "injury"),
    ("No Injuries Reported", "none"), ("Unknown", "unknown"), ("", "unknown"),
    ("Minor W/O Hospitalization", "injury"), ("Serious W/ Hospitalization", "injury"),
    ("Moderate W/ Hospitalization", "injury"), ("No Injured Reported", "none"),
    ("Property Damage. No Injured Reported", "none"), ("Serious W/O Hospitalization", "injury")])
def test_severity_mapping_both_generations(raw, cls):
    assert L.severity_class(raw, CFG) == cls


def test_severity_moves():
    assert L.severity_move("none", "injury") == "escalation"
    assert L.severity_move("fatal", "injury") == "de_escalation"
    assert L.severity_move("unknown", "none") == "unknown_to_known"
    assert L.severity_move("injury", "unknown") == "known_to_unknown"
    assert L.severity_move("none", "none") == "same"


# ---------------------------------------------------------------- field diffing

def synthetic_chain():
    return make_rows([
        {"Report ID": "r1", "Report Version": "1", "City": "", "State": "CA", "Model": "I-Pace",
         "Highest Injury Severity Alleged": "No Injuries Reported", "Narrative": "a",
         "Report Submission Date": "JAN-2024"},
        {"Report ID": "r1", "Report Version": "2", "City": "Phoenix", "State": "CA", "Model": "I-PACE",
         "Highest Injury Severity Alleged": "Minor", "Narrative": "a", "Report Submission Date": "MAR-2024",
         "Report Type": "Update"},
        {"Report ID": "r1", "Report Version": "3", "City": "Phoenix", "State": "AZ", "Model": "I-PACE",
         "Highest Injury Severity Alleged": "Minor", "Narrative": "b", "Report Submission Date": "APR-2024",
         "Report Type": "Update"},
        {"Report ID": "r2", "Report Version": "1"},
        {"Report ID": "r2", "Report Version": "2"},
    ])


def test_first_last_diff():
    P = E.prepare(synthetic_chain(), CFG, "archive")
    d = E.field_diffs(P, CFG, "first_last").set_index(["report_id", "field"])
    assert d.loc[("r1", "City"), "change_class"] == "fill_in"
    assert d.loc[("r1", "State"), "change_class"] == "correction"
    assert d.loc[("r1", "Model"), "change_class"] == "formatting_only"
    assert d.loc[("r1", "Highest Injury Severity Alleged"), "change_class"] == "correction"
    assert d.loc[("r1", "Narrative"), "change_class"] == "correction"
    assert not d.loc[("r2", "State"), "revised"]
    assert d.loc[("r1", "City"), "later_type"] == "Update"


def test_consecutive_and_empty_updates():
    P = E.prepare(synthetic_chain(), CFG, "archive")
    dc = E.field_diffs(P, CFG, "consecutive")
    m5, pairs = E.pair_summary(dc)
    assert m5["version_pairs"] == 3
    assert m5["empty_updates"] == 1          # r2 v1 -> v2 has no change at all
    assert m5["narrative_only"] == 0         # r1 v2 -> v3 also changes State
    sev = E.severity_tables(P, CFG)
    assert sev["S1"]["numerator"] == 1 and sev["S1"]["denominator_both_known"] == 2
    assert P["chains"].set_index("report_id").loc["r1", "months_first_to_last"] == 3


def test_regime_assignment():
    assert E.regime_of(L.month_index("APR-2023"), "archive", CFG) == "R1"
    assert E.regime_of(L.month_index("MAY-2023"), "archive", CFG) == "transition"
    assert E.regime_of(L.month_index("JUN-2023"), "archive", CFG) == "R2"
    assert E.regime_of(L.month_index("JAN-2026"), "current", CFG) == "R3"


def test_population_filter():
    df = make_rows([{"Report ID": "a", "Report Version": "1"},
                    {"Report ID": "b", "Report Version": "1", "Report Type": "No New or Updated Incident Reports"},
                    {"Report ID": "c", "Report Version": "1", "Incident Date": " "}])
    kept, info = L.crash_rows(df, CFG)
    assert list(kept["Report ID"]) == ["a"]
    assert info["dropped_no_incident_report_type"] == 1 and info["dropped_blank_incident_date"] == 1


# ---------------------------------------------------------------- statistics

def test_wilson_known_value():
    lo, hi = L.wilson(10, 100)
    assert abs(lo - 0.0552) < 1e-3 and abs(hi - 0.1744) < 1e-3


def test_kappa_and_ac1():
    a = ["x", "x", "y", "y"]
    assert L.cohen_kappa(a, a) == pytest.approx(1.0)
    assert L.cohen_kappa(["x", "y", "x", "y"], ["y", "x", "y", "x"]) == pytest.approx(-1.0)
    # Gwet AC1 for two raters, two categories, perfect agreement on a skewed sample
    assert L.gwet_ac1(["x"] * 9 + ["y"], ["x"] * 9 + ["y"]) == pytest.approx(1.0)
    # Skewed table where kappa is low but AC1 high (the kappa paradox)
    a = ["n"] * 18 + ["y", "n"]
    b = ["n"] * 18 + ["n", "y"]
    assert L.cohen_kappa(a, b) < 0 < 0.8 < L.gwet_ac1(a, b)
    assert math.isnan(L.gwet_ac1(["x"], ["x"]))


def test_sign_test():
    assert L.sign_test_p(0, 0) != L.sign_test_p(0, 0)
    assert L.sign_test_p(5, 10) == pytest.approx(1.0)
    assert L.sign_test_p(0, 10) == pytest.approx(2 / 1024)


def test_bootstrap_deterministic():
    x = np.arange(50, dtype=float)
    a = L.bootstrap_ci(lambda i: x[i].mean(), 50, np.random.default_rng(1), 200)
    b = L.bootstrap_ci(lambda i: x[i].mean(), 50, np.random.default_rng(1), 200)
    assert a == b and a[0] < 24.5 < a[1]


def test_operator_matching():
    assert L.is_operator("Waymo LLC", "Waymo, LLC.")
    assert L.is_operator("Kodiak Robotics", "Kodiak Robotics, Inc.")
    assert not L.is_operator("Transdev Alternative Services", "Waymo LLC")
    assert not L.is_operator("General Motors, LLC", "Cruise LLC")
