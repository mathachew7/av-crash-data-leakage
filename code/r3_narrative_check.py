"""Round 3 side check (found while building the narrative features; post-hoc, earlier outputs untouched).

sgo_lib.is_redaction_text treats any narrative that CONTAINS '[XXX]' as redacted, so RQ1 (P4) maps most
archive ADS narratives to the single token <REDACTED> and cannot see edits to them. This script re-counts
first-to-last narrative changes of the multi-version archive ADS crash reports with the round 3 cleaning
(only a CBI flag or a leading '[redacted' / '[may contain' marks a narrative as redacted; inline '[XXX]'
place-holders are removed; case-folded; whitespace collapsed).
Output: results/r3_narrative_redaction_check.json
"""
from __future__ import annotations

import difflib

import numpy as np

import clean_split as CS
import round3 as R
import sgo_lib as L


def main():
    cfg = L.load_config()
    df = CS.crash_rows(CS.read_sgo(L.raw_path("archive", "ADS")))
    df["t"] = [R.clean_narrative(a, b) for a, b in zip(df["Narrative"], df["Narrative - CBI?"])]
    df["engine_redacted"] = df["Narrative"].map(L.is_redaction_text)
    df["has_xxx"] = df["Narrative"].str.contains(r"\[XXX\]", case=False, regex=True)
    d = df.sort_values(["Report ID", "_ver", "_row"])
    g = d.groupby("Report ID")
    size = g.size()
    mv = size[size > 1].index
    f = g.head(1).set_index("Report ID").loc[mv]
    last = g.tail(1).set_index("Report ID").loc[mv]
    diff = (f.t != last.t).to_numpy()
    both = ((f.t != "") & (last.t != "")).to_numpy()
    sim = np.array([difflib.SequenceMatcher(None, a, b).ratio()
                    for a, b in zip(f.t[diff & both], last.t[diff & both])])
    # consecutive pairs
    pairs = changed_pairs = 0
    for _, grp in g:
        ts = grp.t.tolist()
        for a, b in zip(ts, ts[1:]):
            pairs += 1
            changed_pairs += int(a != b)
    out = {"status": "post-hoc side check, earlier outputs unchanged; see results/STATUS.md Round 3",
           "crash_rows": int(len(df)),
           "rows_engine_treats_narrative_as_redacted": int(df.engine_redacted.sum()),
           "rows_with_inline_xxx": int(df.has_xxx.sum()),
           "rows_cbi_or_leading_marker_redacted": int((df.t == "").sum()),
           "multi_version_reports": int(len(mv)),
           "first_last_narrative_differs_round3_cleaning": int(diff.sum()),
           "first_last_differs_both_nonempty": int((diff & both).sum()),
           "first_version_narratives_with_inline_xxx": int(f.has_xxx.sum()),
           "differing_pairs_similarity_median": float(np.median(sim)) if len(sim) else None,
           "differing_pairs_similarity_share_above_0_9": float(np.mean(sim > 0.9)) if len(sim) else None,
           "consecutive_version_pairs": pairs,
           "consecutive_pairs_narrative_differs_round3_cleaning": changed_pairs,
           "earlier_rq1_value_for_comparison": "rq1 narrative revised in 40 of 357 multi-version reports (STATUS.md M2)",
           "config_sha256_unchanged": L.config_sha256() == open(L.CODE / "CONFIG_SHA256.txt").read().split()[0],
           "severity_map_entries": len(cfg["severity_map"])}
    L.write_json(out, "r3_narrative_redaction_check.json")
    print("narrative check done")


if __name__ == "__main__":
    main()
