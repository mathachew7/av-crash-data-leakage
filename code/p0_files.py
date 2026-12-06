"""P0: file inventory, checksums, row and column counts, and the raw gate counts from the first data check."""
import pandas as pd

import sgo_lib as L

EXPECTED_RAW_ARCHIVE_ADS = {"rows": 2295, "report_ids": 1899, "multi_version": 360,
                            "co_reported_incidents": 356}


def raw_counts(df: pd.DataFrame) -> dict:
    ch = L.chains(df)
    multi = ch[ch.n_versions >= 2]
    sid = df[df["Same Incident ID"].str.strip() != ""]
    ent = sid.groupby("Same Incident ID")["Reporting Entity"].nunique()
    first = df.loc[multi.first_idx, "Highest Injury Severity Alleged"].str.strip().values
    last = df.loc[multi.last_idx, "Highest Injury Severity Alleged"].str.strip().values
    return {
        "rows": int(len(df)),
        "report_ids": int(df["Report ID"].nunique()),
        "multi_version": int(len(multi)),
        "multi_version_complete": int(multi.complete.sum()),
        "co_reported_incidents": int((ent >= 2).sum()),
        "severity_string_first_ne_last": int((first != last).sum()),
    }


def main():
    rows = []
    for snap in ("archive", "current"):
        for kind in ("ADS", "ADAS", "OTHER"):
            p = L.raw_path(snap, kind)
            df = L.read_raw(snap, kind)
            rc = raw_counts(df)
            rows.append({"snapshot": snap, "kind": kind,
                         "path": str(p.relative_to(L.ROOT)),
                         "sha256": L.file_sha256(p), "bytes": p.stat().st_size,
                         "columns": df.shape[1] - 3, **rc})
    out = pd.DataFrame(rows)
    L.write_csv(out, "p0_files.csv")
    a = out[(out.snapshot == "archive") & (out.kind == "ADS")].iloc[0]
    check = {k: {"expected": v, "observed": int(a[k]), "match": int(a[k]) == v}
             for k, v in EXPECTED_RAW_ARCHIVE_ADS.items()}
    check["severity_string_first_ne_last"] = {
        "expected": 38, "observed": int(a["severity_string_first_ne_last"]),
        "match": int(a["severity_string_first_ne_last"]) == 38}
    check["all_match"] = all(v["match"] for v in check.values() if isinstance(v, dict))
    L.write_json(check, "p0_gate_count_check.json")
    print(out.drop(columns=["sha256", "path"]).to_string())
    print("first-check counts reproduced:", check["all_match"])


if __name__ == "__main__":
    main()
