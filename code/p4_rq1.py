"""P4: RQ1 on the primary population (archive ADS, crash rows): M1-M6, noise floor,
identifier stability, censoring control, regime and later-report-type splits."""
import pandas as pd

import rq1_engine as E
import sgo_lib as L


def split_rates(d: pd.DataFrame, unit: str) -> pd.DataFrame:
    parts = []
    t = E.rate_table(d, [], unit)
    t.insert(0, "split", "all")
    t.insert(1, "split_value", "all")
    parts.append(t)
    for col in ("regime", "later_type"):
        t = E.rate_table(d, [col], unit).rename(columns={col: "split_value"})
        t.insert(0, "split", col)
        parts.append(t)
    t = E.rate_table(d[d.uncensored], [], unit)
    t.insert(0, "split", "uncensored_12m")
    t.insert(1, "split_value", "first version >= 12 months before coverage end")
    parts.append(t)
    return pd.concat(parts, ignore_index=True)


def run_population(snapshot: str, kind: str, cfg: dict, prefix: str, full: bool = True) -> dict:
    raw = L.read_raw(snapshot, kind)
    df, info = L.crash_rows(raw, cfg)
    P = E.prepare(df, cfg, snapshot)
    dfl = E.field_diffs(P, cfg, "first_last")
    dcon = E.field_diffs(P, cfg, "consecutive")
    L.write_csv(split_rates(dfl, "field"), f"{prefix}_field_rates.csv")
    L.write_csv(split_rates(dfl, "group"), f"{prefix}_group_rates.csv")
    L.write_csv(E.rate_table(dcon, [], "field"), f"{prefix}_consecutive_field_rates.csv")
    prev = pd.concat([E.prevalence(P).assign(split="all"),
                      E.prevalence(P, "regime").assign(split="regime"),
                      E.prevalence(P, "uncensored").assign(split="uncensored_12m")], ignore_index=True)
    L.write_csv(prev, f"{prefix}_prevalence.csv")
    ch = P["chains"]
    lt = ch[ch.n_versions >= 2].last_type.value_counts().rename_axis("later_report_type").reset_index(name="multi_version_reports")
    L.write_csv(lt, f"{prefix}_later_report_types.csv")
    sev = E.severity_tables(P, cfg)
    L.write_csv(sev["matrix"].reset_index(), f"{prefix}_severity_matrix.csv")
    L.write_csv(sev["moves"], f"{prefix}_severity_moves.csv")
    L.write_csv(sev["raw_matrix"].reset_index(), f"{prefix}_severity_raw_matrix.csv")
    by_reg = []
    for reg in sorted(ch.regime.unique()):
        s = E.severity_tables(P, cfg, subset=lambda m, reg=reg: m.regime == reg)
        by_reg.append({"regime": reg, **{k: v for k, v in s["S1"].items() if k != "unmapped_values"},
                       **{f"move_{r.move}": r.count for r in s["moves"].itertuples()}})
    s = E.severity_tables(P, cfg, subset=lambda m: m.uncensored)
    by_reg.append({"regime": "uncensored_12m", **{k: v for k, v in s["S1"].items() if k != "unmapped_values"},
                   **{f"move_{r.move}": r.count for r in s["moves"].itertuples()}})
    L.write_csv(pd.DataFrame(by_reg), f"{prefix}_severity_by_regime.csv")
    m5, pairs = E.pair_summary(dcon)
    summary = {"population": f"{snapshot}_{kind} crash rows", "filter": info,
               "reports": int(len(ch)), "multi_version_reports": int((ch.n_versions >= 2).sum()),
               "S1": sev["S1"], "M5": m5, "M6": E.months_summary(P),
               "identifier_stability": E.identifier_stability(P, cfg)}
    if full:
        nc = cfg["negative_control_fields"]
        x = dfl[dfl.field.isin(nc)]
        pooled = x.groupby("report_id").revised.any()
        lo, hi = L.wilson(int(pooled.sum()), len(pooled))
        nf = E.rate_table(x, [], "field")
        nf = pd.concat([nf, pd.DataFrame([{"field": "ANY negative-control field", "n": len(pooled),
                                           "revised": int(pooled.sum()), "rate": pooled.mean(),
                                           "wilson_lo": lo, "wilson_hi": hi}])], ignore_index=True)
        L.write_csv(nf, f"{prefix}_noise_floor.csv")
        summary["noise_floor_any_field"] = {"revised": int(pooled.sum()), "n": int(len(pooled)),
                                            "rate": float(pooled.mean()), "wilson_lo": lo, "wilson_hi": hi}
        thr = cfg["stop_rules"]["p4_empty_or_narrative_only_share"]
        summary["stop_rule_p4"] = {"threshold": thr, "value": m5["empty_or_narrative_only_share"],
                                   "fired": m5["empty_or_narrative_only_share"] > thr}
        L.DERIVED.mkdir(parents=True, exist_ok=True)
        rec = dfl[dfl.change_class != "none"].sort_values(["report_id", "field"]).reset_index(drop=True)
        rec.to_csv(L.DERIVED / f"{prefix}_change_records.csv", index=False, lineterminator="\n")
        summary["change_records"] = int(len(rec))
        summary["revised_field_records"] = int(rec.revised.sum())
    L.write_json(summary, f"{prefix}_summary.json")
    return summary


def main():
    cfg = L.load_config()
    s = run_population("archive", "ADS", cfg, "rq1")
    print({k: s[k] for k in ("reports", "multi_version_reports", "S1", "M5", "M6", "noise_floor_any_field",
                             "stop_rule_p4")})


if __name__ == "__main__":
    main()
