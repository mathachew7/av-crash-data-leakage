"""P7: RQ3 sensitivity of injury-crash counts to the record-selection rule (M10, M11, S2 and the band)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import rq1_engine as E
import sgo_lib as L

RULES = ["operator_latest", "latest_recent", "first", "other_entity", "maximum", "minimum"]


def incident_table(df: pd.DataFrame, P: dict, cfg: dict) -> pd.DataFrame:
    """One row per incident with the four-level class under each of the six rules."""
    ch = P["chains"].copy()
    sev = P["sev"]
    last = df.loc[ch.last_idx]
    ch["sid"] = last["Same Incident ID"].map(L.basic_norm).values
    ch["sid"] = np.where(ch.sid == "", "R:" + ch.report_id, "S:" + ch.sid)
    ch["entity"] = last["Reporting Entity"].str.strip().values
    ch["is_operator"] = [L.is_operator(r, o) for r, o in
                         zip(ch.entity, last["Operating Entity"].str.strip().values)]
    ch["inc_year"] = [int(L.month_index(v) // 12) if L.month_index(v) == L.month_index(v) else -1
                      for v in last["Incident Date"]]
    ch["cls_first"] = sev.loc[ch.first_idx].values
    ch["cls_last"] = sev.loc[ch.last_idx].values
    ch["all_cls"] = [list(sev.loc[ix]) for ix in ch.idx_list]
    rows = []
    for sid, g in ch.groupby("sid", sort=True):
        base = g.sort_values(["is_operator", "entity", "report_id"], ascending=[False, True, True]).iloc[0]
        recent = g.sort_values(["last_month", "is_operator", "entity", "report_id"],
                               ascending=[False, False, True, True]).iloc[0]
        other = g.sort_values(["is_operator", "entity", "report_id"], ascending=[True, True, True]).iloc[0]
        known = [c for lst in g.all_cls for c in lst if c in L.SEV_ORDER]
        mx = max(known, key=L.SEV_ORDER.get) if known else "unknown"
        mn = min(known, key=L.SEV_ORDER.get) if known else "unknown"
        rows.append({"sid": sid, "entity": base.entity, "year": base.inc_year, "reports": len(g),
                     "versions": int(g.n_versions.sum()), "has_operator": bool(g.is_operator.any()),
                     "operator_latest": base.cls_last, "latest_recent": recent.cls_last,
                     "first": base.cls_first, "other_entity": other.cls_last, "maximum": mx, "minimum": mn})
    return pd.DataFrame(rows)


def main():
    cfg = L.load_config()
    raw = L.read_raw("archive", "ADS")
    df, _ = L.crash_rows(raw, cfg)
    P = E.prepare(df, cfg, "archive")
    inc = incident_table(df, P, cfg)
    anyinj = set(cfg["any_injury_classes"])
    min_cell = cfg["rq3"]["min_cell"]

    size = inc.groupby(["entity", "year"]).size()
    big = set(size[size >= min_cell].index)
    inc["cell_entity"] = [e if (e, y) in big else "other (pooled)" for e, y in zip(inc.entity, inc.year)]

    rng = np.random.default_rng(cfg["seeds"]["bootstrap"])
    B = cfg["draws"]["bootstrap"]
    rows = []
    for (ent, yr), g in inc.groupby(["cell_entity", "year"], sort=True):
        r = {"entity": ent, "year": yr, "incidents": len(g)}
        for rule in RULES:
            r[f"any_injury_{rule}"] = int(g[rule].isin(anyinj).sum())
            r[f"fatal_{rule}"] = int((g[rule] == "fatal").sum())
            r[f"unknown_{rule}"] = int((g[rule] == "unknown").sum())
        base = g["operator_latest"].isin(anyinj).to_numpy()
        boots = [int(base[rng.integers(0, len(base), len(base))].sum()) for _ in range(B)]
        r["baseline_boot_lo"] = float(np.quantile(boots, 0.025))
        r["baseline_boot_hi"] = float(np.quantile(boots, 0.975))
        for rule in RULES[1:]:
            r[f"diff_{rule}"] = r[f"any_injury_{rule}"] - r["any_injury_operator_latest"]
            r[f"reldiff_{rule}"] = (r[f"diff_{rule}"] / r["any_injury_operator_latest"]
                                    if r["any_injury_operator_latest"] else np.nan)
        env = r["any_injury_maximum"] - r["any_injury_minimum"]
        r["envelope_abs"] = env
        r["envelope_rel_to_baseline"] = env / max(r["any_injury_operator_latest"], 1)
        r["baseline_zero_flag"] = r["any_injury_operator_latest"] == 0
        r["envelope_outside_boot_interval"] = bool(r["any_injury_maximum"] > r["baseline_boot_hi"] or
                                                    r["any_injury_minimum"] < r["baseline_boot_lo"])
        rows.append(r)
    cells = pd.DataFrame(rows)
    # year-over-year change of the baseline count in the same cell
    cells = cells.sort_values(["entity", "year"]).reset_index(drop=True)
    cells["yoy_change_baseline"] = cells.groupby("entity")["any_injury_operator_latest"].diff()
    L.write_csv(cells, "rq3_cells.csv")

    tot = {"incidents": int(len(inc))}
    for rule in RULES:
        tot[f"any_injury_{rule}"] = int(inc[rule].isin(anyinj).sum())
        tot[f"fatal_{rule}"] = int((inc[rule] == "fatal").sum())
        tot[f"unknown_{rule}"] = int((inc[rule] == "unknown").sum())
    base = inc["operator_latest"].isin(anyinj).to_numpy()
    boots = [int(base[rng.integers(0, len(base), len(base))].sum()) for _ in range(B)]
    tot["baseline_boot_lo"], tot["baseline_boot_hi"] = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    L.write_csv(pd.DataFrame([{"rule": r, "any_injury": tot[f"any_injury_{r}"], "fatal": tot[f"fatal_{r}"],
                               "unknown": tot[f"unknown_{r}"],
                               "diff_vs_baseline": tot[f"any_injury_{r}"] - tot["any_injury_operator_latest"]}
                              for r in RULES]), "rq3_totals_by_rule.csv")

    by_year = inc.groupby("year").apply(
        lambda g: pd.Series({**{f"any_injury_{r}": int(g[r].isin(anyinj).sum()) for r in RULES},
                             "incidents": len(g)}), include_groups=False).reset_index()
    L.write_csv(by_year, "rq3_by_year.csv")

    cls = inc[RULES].to_numpy(dtype=object)
    depends = np.array([len(set(r)) > 1 for r in cls])
    known_dep = (inc.maximum != inc.minimum).to_numpy()
    lo, hi = L.wilson(int(depends.sum()), len(inc))
    lo2, hi2 = L.wilson(int(known_dep.sum()), len(inc))
    m11 = {"incidents": int(len(inc)), "class_depends_on_rule": int(depends.sum()),
           "share": float(depends.mean()), "wilson_lo": lo, "wilson_hi": hi,
           "known_class_max_ne_min": int(known_dep.sum()), "known_share": float(known_dep.mean()),
           "known_wilson_lo": lo2, "known_wilson_hi": hi2,
           "multi_report_incidents": int((inc.reports >= 2).sum()),
           "multi_version_incidents": int((inc.versions > inc.reports).sum()),
           "incidents_without_operator_report": int((~inc.has_operator).sum())}

    elig = cells[cells.incidents >= min_cell]
    s2_row = elig.loc[elig.envelope_rel_to_baseline.idxmax()]
    s2 = {"S2": float(s2_row.envelope_rel_to_baseline), "cell_entity": s2_row.entity, "cell_year": int(s2_row.year),
          "cell_incidents": int(s2_row.incidents), "envelope_abs": int(s2_row.envelope_abs),
          "baseline": int(s2_row.any_injury_operator_latest), "baseline_zero_flag": bool(s2_row.baseline_zero_flag),
          "eligible_cells": int(len(elig)),
          "cells_at_or_above_10pct": int((elig.envelope_rel_to_baseline >= 0.10).sum()),
          "cells_at_or_above_5pct": int((elig.envelope_rel_to_baseline >= 0.05).sum()),
          "cells_envelope_outside_bootstrap_interval": int(elig.envelope_outside_boot_interval.sum())}
    # Transparency only (the band uses S2 above): the same statistic without zero-baseline cells
    # and without the pooled cells.
    nz = elig[~elig.baseline_zero_flag]
    named = nz[nz.entity != "other (pooled)"]
    for tag, sub in (("excluding_zero_baseline", nz), ("named_cells_only_nonzero_baseline", named)):
        if len(sub):
            rr = sub.loc[sub.envelope_rel_to_baseline.idxmax()]
            s2[f"S2_{tag}"] = {"value": float(rr.envelope_rel_to_baseline), "cell": f"{rr.entity} {int(rr.year)}",
                               "envelope_abs": int(rr.envelope_abs), "baseline": int(rr.any_injury_operator_latest),
                               "cells": int(len(sub))}
    import json
    s1 = json.loads((L.RESULTS / "rq1_summary.json").read_text())["S1"]["S1"]
    if s1 < 0.05 and s2["S2"] < 0.05:
        band = "stable"
    elif s1 >= 0.10 or s2["S2"] >= 0.10:
        band = "material"
    else:
        band = "moderate"
    out = {"totals": tot, "M11": m11, "S2": s2, "S1_from_rq1": s1, "band": band,
           "band_rule": cfg["bands"]}
    L.write_json(out, "rq3_summary.json")
    L.write_json({"band": band, "S1": s1, "S2": s2["S2"], "S2_cell": f'{s2["cell_entity"]} {s2["cell_year"]}'},
                 "band.json")
    print(out["totals"], m11, s2, "BAND:", band)


if __name__ == "__main__":
    main()
