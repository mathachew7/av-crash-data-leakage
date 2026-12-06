"""P2: C2 population filter (crash rows only) and the gate re-run with the frozen thresholds."""
import json

import pandas as pd

import sgo_lib as L


def gate_counts(df: pd.DataFrame) -> dict:
    ch = L.chains(df)
    multi = ch[ch.n_versions >= 2]
    sid = df[df["Same Incident ID"].str.strip() != ""]
    ent = sid.groupby("Same Incident ID")["Reporting Entity"].nunique()
    return {
        "report_ids": int(len(ch)),
        "multi_version_ids": int(len(multi)),
        "multi_version_complete": int(multi.complete.sum()),
        "all_chains_complete_share": float(ch.complete.mean()) if len(ch) else float("nan"),
        "multi_chains_complete_share": float(multi.complete.mean()) if len(multi) else float("nan"),
        "co_reported_incidents": int((ent >= 2).sum()),
        "incidents_3plus_entities": int((ent >= 3).sum()),
    }


def main():
    cfg = L.load_config()
    g = cfg["gate"]
    funnel, counts = [], {}
    for snap in ("archive", "current"):
        for kind in ("ADS", "ADAS", "OTHER"):
            df = L.read_raw(snap, kind)
            kept, info = L.crash_rows(df, cfg)
            c = gate_counts(kept)
            counts[f"{snap}_{kind}"] = c
            funnel.append({"snapshot": snap, "kind": kind, **info, **c})
    L.write_csv(pd.DataFrame(funnel), "p2_funnel.csv")
    ads, adas = counts["archive_ADS"], counts["archive_ADAS"]
    multi_total = ads["multi_version_ids"] + adas["multi_version_ids"]
    complete_share = ((ads["multi_version_complete"] + adas["multi_version_complete"]) /
                      multi_total if multi_total else 0.0)
    tests = {
        "multi_version_ads_plus_adas": {"value": multi_total, "threshold": g["min_multi_version_ads_plus_adas"],
                                        "pass": multi_total >= g["min_multi_version_ads_plus_adas"]},
        "multi_version_ads": {"value": ads["multi_version_ids"], "threshold": g["min_multi_version_ads"],
                              "pass": ads["multi_version_ids"] >= g["min_multi_version_ads"]},
        "co_reported_ads_incidents": {"value": ads["co_reported_incidents"],
                                      "threshold": g["min_co_reported_ads"],
                                      "pass": ads["co_reported_incidents"] >= g["min_co_reported_ads"]},
        "complete_chain_share": {"value": complete_share, "threshold": g["min_complete_share"],
                                 "pass": complete_share >= g["min_complete_share"]},
    }
    result = {"population": "archive files, crash rows only (C2)", "tests": tests,
              "gate_pass": all(t["pass"] for t in tests.values()), "counts": counts}
    L.write_json(result, "p2_gate.json")
    print(json.dumps(tests, indent=1))
    print("GATE PASS:", result["gate_pass"])
    if not result["gate_pass"]:
        raise SystemExit("P2 gate failed: stop rule fired, no headline metric is computed.")


if __name__ == "__main__":
    main()
