"""P8: secondary populations (versions only): archive ADAS, current ADS, current ADAS.
OTHER files: counts only (see p2_funnel.csv). Also counts Report IDs that appear in both snapshots."""
import pandas as pd

import p4_rq1
import sgo_lib as L


def main():
    cfg = L.load_config()
    rows = []
    for snap, kind in (("archive", "ADAS"), ("current", "ADS"), ("current", "ADAS")):
        s = p4_rq1.run_population(snap, kind, cfg, f"secondary_{snap}_{kind}", full=False)
        rows.append({"population": f"{snap}_{kind}", "reports": s["reports"],
                     "multi_version_reports": s["multi_version_reports"],
                     "S1_numerator": s["S1"]["numerator"], "S1_denominator_both_known": s["S1"]["denominator_both_known"],
                     "S1": s["S1"]["S1"], "version_pairs": s["M5"]["version_pairs"],
                     "empty_update_share": s["M5"]["empty_share"],
                     "empty_or_narrative_only_share": s["M5"]["empty_or_narrative_only_share"],
                     "median_months_first_to_last": s["M6"]["median_months"]})
    L.write_csv(pd.DataFrame(rows), "secondary_summary.csv")
    overlap = []
    for kind in ("ADS", "ADAS", "OTHER"):
        a = set(L.read_raw("archive", kind)["Report ID"])
        for k2 in ("ADS", "ADAS", "OTHER"):
            c = set(L.read_raw("current", k2)["Report ID"])
            overlap.append({"archive_file": kind, "current_file": k2, "shared_report_ids": len(a & c)})
    L.write_csv(pd.DataFrame(overlap), "secondary_snapshot_overlap.csv")
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
