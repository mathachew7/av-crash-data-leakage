"""Unit tests for round 4 helpers: date and time parsing, clock distance, component checks, the
missed-pair rule inputs, bootstrap p values, Holm adjustment, Wilson interval and key merging."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import round4 as R  # noqa: E402


def test_month_index():
    assert R.month_index("JUN-2025") - R.month_index("MAY-2025") == 1
    assert R.month_index("JAN-25") == R.month_index("jan-2025")
    assert R.month_index("DEC-2024") + 1 == R.month_index("JAN-2025")
    assert np.isnan(R.month_index("")) and np.isnan(R.month_index("2025-06"))


def test_minutes_and_clock():
    assert R.minutes("07:05") == 425 and np.isnan(R.minutes("")) and np.isnan(R.minutes("25:00"))
    assert R.clock_dist(R.minutes("23:50"), R.minutes("00:10")) == 20
    assert R.max_clock_spread([R.minutes("10:00"), np.nan, R.minutes("10:45")]) == 45
    assert R.max_clock_spread([np.nan]) == 0


def test_motor_vehicle_literal_rule():
    assert R.motor_vehicle("Passenger Car") and R.motor_vehicle("SUV")
    assert not R.motor_vehicle("Non-Motorist: Cyclist")
    assert not R.motor_vehicle("Other Fixed Object") and not R.motor_vehicle("Other, see Narrative")
    assert not R.motor_vehicle("Unknown") and not R.motor_vehicle("")


def test_known_text():
    assert R.known_text(" San Francisco ") == "san francisco"
    assert R.known_text("[MAY CONTAIN PERSONALLY IDENTIFIABLE INFORMATION]") == ""
    assert R.known_text("Unknown") == ""


def test_boot_p_and_holm():
    assert R.boot_p(np.array([0.1] * 1000)) == 1 / 1000
    assert R.boot_p(np.array([-1.0] * 500 + [1.0] * 500)) == 1.0
    adj = R.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_wilson():
    lo, hi = R.wilson(0, 10)
    assert lo == 0 or abs(lo) < 1e-12
    assert 0.27 < hi < 0.32
    lo, hi = R.wilson(199, 200)
    assert 0.97 < lo < 0.973 and 0.998 < hi <= 1


def test_union_keys():
    k = pd.Series(["I:a", "I:b", "I:c", "I:d"])
    out = R.union_keys(k, [("I:b", "I:c"), ("I:c", "I:d")])
    assert out.tolist() == ["I:a", "I:b", "I:b", "I:b"]


def _df(rows):
    cols = ["Report ID", "Report Version", "Incident Date", "Incident Time (24:00)", "City", "State",
            "Same Vehicle ID", "Crash With", "Reporting Entity"]
    df = pd.DataFrame(rows, columns=cols)
    df["_row"] = np.arange(len(df))
    df["_ver"] = df["Report Version"].astype(int)
    return df


def test_component_checks_pass_and_flag():
    df = _df([
        ["A", "1", "MAY-2024", "10:00", "Phoenix", "AZ ", "v1", "SUV", "Waymo LLC"],
        ["A", "2", "MAY-2024", "10:05", "Phoenix", "AZ ", "v1", "SUV", "Waymo LLC"],
        ["B", "1", "MAY-2024", "10:00", "phoenix", "AZ", "v1", "SUV", "Transdev"],
        ["C", "1", "MAY-2024", "10:00", "Austin", "TX", "v2", "Non-Motorist: Cyclist", "Zoox"],
        ["C", "2", "JUL-2024", "18:00", "Austin", "TX", "v3", "Non-Motorist: Cyclist", "Zoox"],
        ["D", "1", "JUL-2024", "18:00", "Austin", "TX", "v4", "Non-Motorist: Cyclist", "Zoox"],
    ])
    keys = pd.Series(["I:A", "I:A", "I:A", "I:C", "I:C", "I:C"], index=df.index)
    c = R.component_checks(df, keys).set_index("incident_key")
    assert c.loc["I:A", "verdict_rule"] == "PASS"
    assert c.loc["I:C", "verdict_rule"] == "FLAG"
    assert set(c.loc["I:C", "failed"].split("|")) == {"date", "time", "vehicle"}


def test_component_two_vehicles_motor_passes():
    df = _df([
        ["A", "1", "MAY-2024", "10:00", "Phoenix", "AZ", "v1", "Passenger Car", "Waymo LLC"],
        ["B", "1", "MAY-2024", "10:00", "Phoenix", "AZ", "v2", "Passenger Car", "Waymo LLC"],
        ["B", "2", "MAY-2024", "10:00", "Phoenix", "AZ", "v2", "Passenger Car", "Waymo LLC"],
    ])
    keys = pd.Series(["I:A"] * 3, index=df.index)
    c = R.component_checks(df, keys)
    assert c.iloc[0]["verdict_rule"] == "PASS" and c.iloc[0]["same_vehicle_ids"] == 2
