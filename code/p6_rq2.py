"""P6: RQ2 co-reporter agreement on archive ADS incidents with exactly two reporting entities.

M7 three-class outcome per field, M8 Cohen's kappa and Gwet's AC1 with bootstrap intervals,
permutation null (same entity pair and incident year, different incident), M9 injury direction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import rq1_engine as E
import sgo_lib as L

INJ = "Injury class (four-level)"


def build_pairs(cfg: dict) -> tuple[pd.DataFrame, dict, list]:
    raw = L.read_raw("archive", "ADS")
    df, _ = L.crash_rows(raw, cfg)
    return build_pairs_from(df, cfg)


def build_pairs_from(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict, list]:
    P = E.prepare(df, cfg, "archive")
    ch = P["chains"].copy()
    last = df.loc[ch.last_idx]
    ch["sid"] = last["Same Incident ID"].map(L.basic_norm).values
    ch["entity"] = last["Reporting Entity"].str.strip().values
    ch["operating"] = last["Operating Entity"].str.strip().values
    ch["is_operator"] = [L.is_operator(r, o) for r, o in zip(ch.entity, ch.operating)]
    ch["inc_year"] = [int(L.month_index(v) // 12) if L.month_index(v) == L.month_index(v) else -1
                      for v in last["Incident Date"]]
    c = ch[ch.sid != ""]
    n_ent = c.groupby("sid").entity.nunique()
    info = {"incidents_with_id": int(len(n_ent)), "incidents_1_entity": int((n_ent == 1).sum()),
            "incidents_2_entities": int((n_ent == 2).sum()), "incidents_3plus_entities": int((n_ent >= 3).sum()),
            "reports_blank_incident_id": int((ch.sid == "").sum())}
    two = c[c.sid.isin(n_ent[n_ent == 2].index)].sort_values(["sid", "entity", "last_month", "report_id"],
                                                             ascending=[True, True, False, True])
    dup = two.groupby(["sid", "entity"]).size()
    info["incident_entity_cells_with_multiple_reports"] = int((dup > 1).sum())
    two = two.drop_duplicates(["sid", "entity"], keep="first")
    norm = P["norm"]
    fields = [f["column"] for f in cfg["fields"] if f["column"] != "Reporting Entity"]
    rows = []
    for sid, g in two.groupby("sid", sort=True):
        a, b = g.iloc[0], g.iloc[1]
        rec = {"sid": sid, "entity_a": a.entity, "entity_b": b.entity, "pair": f"{a.entity} | {b.entity}",
               "year": a.inc_year, "report_a": a.report_id, "report_b": b.report_id,
               "op_a": bool(a.is_operator), "op_b": bool(b.is_operator)}
        for f in fields:
            rec["A::" + f] = norm.at[a.last_idx, f]
            rec["B::" + f] = norm.at[b.last_idx, f]
        rec["narrative_identical"] = bool(norm.at[a.last_idx, "__narrative__"] == norm.at[b.last_idx, "__narrative__"]
                                          and norm.at[a.last_idx, "__narrative__"] not in L.NONVALUES)
        rec["A::" + INJ] = P["sev"].at[a.last_idx]
        rec["B::" + INJ] = P["sev"].at[b.last_idx]
        rows.append(rec)
    return pd.DataFrame(rows), info, fields + [INJ]


def valued(x: np.ndarray, field: str) -> np.ndarray:
    if field == INJ:
        return np.isin(x, list(L.SEV_ORDER))
    return ~np.isin(x, L.NONVALUES)


def codes(a: np.ndarray, b: np.ndarray):
    cats = {c: i for i, c in enumerate(sorted(set(a) | set(b)))}
    return np.array([cats[x] for x in a]), np.array([cats[x] for x in b]), len(cats)


def kappa_ac1(ca: np.ndarray, cb: np.ndarray) -> tuple[float, float]:
    n = len(ca)
    if n == 0:
        return np.nan, np.nan
    k = int(max(ca.max(), cb.max())) + 1
    pa = np.bincount(ca, minlength=k) / n
    pb = np.bincount(cb, minlength=k) / n
    po = float(np.mean(ca == cb))
    pe_k = float(np.sum(pa * pb))
    kap = (po - pe_k) / (1 - pe_k) if pe_k < 1 else np.nan
    present = (pa + pb) > 0
    q = int(present.sum())
    if q < 2:
        return kap, np.nan
    pi = (pa + pb)[present] / 2
    pe_g = float(np.sum(pi * (1 - pi)) / (q - 1))
    ac1 = (po - pe_g) / (1 - pe_g) if pe_g < 1 else np.nan
    return kap, ac1


def null_partners(pairs: pd.DataFrame, draws: int, rng: np.random.Generator):
    """Partner index per draw: same entity pair and incident year, always a different incident."""
    n = len(pairs)
    grp = pairs.groupby(["pair", "year"], sort=True).indices
    members = [np.asarray(grp[k]) for k in sorted(grp) if len(grp[k]) >= 2]
    in_null = np.zeros(n, bool)
    for m in members:
        in_null[m] = True
    partners = np.full((draws, n), -1, dtype=int)
    for d in range(draws):
        for m in members:
            k = len(m)
            shift = rng.integers(1, k, k)
            partners[d, m] = m[(np.arange(k) + shift) % k]
    return partners, in_null


def main():
    cfg = L.load_config()
    pairs, info, fields = build_pairs(cfg)
    n = len(pairs)
    rng_b = np.random.default_rng(cfg["seeds"]["bootstrap"])
    rng_p = np.random.default_rng(cfg["seeds"]["permutation"])
    B, D = cfg["draws"]["bootstrap"], cfg["draws"]["permutation"]
    min_rank = cfg["rq2"]["min_both_valued_to_rank"]

    partners, in_null = null_partners(pairs, D, rng_p)

    rows, by_pair = [], []
    for f in fields:
        A = pairs["A::" + f].to_numpy(dtype=object)
        Bv = pairs["B::" + f].to_numpy(dtype=object)
        va, vb = valued(A, f), valued(Bv, f)
        both = va & vb
        agree = both & (A == Bv)
        disagree = both & (A != Bv)
        unk = ~both
        nb = int(both.sum())
        row = {"field": f, "incidents": n, "agree": int(agree.sum()), "disagree": int(disagree.sum()),
               "unknown_or_redacted": int(unk.sum()), "both_valued": nb,
               "agreement_both_valued": agree.sum() / nb if nb else np.nan,
               "ranked": nb >= min_rank}
        lo, hi = L.wilson(int(agree.sum()), nb)
        row["agreement_wilson_lo"], row["agreement_wilson_hi"] = lo, hi
        if nb:
            ca, cb, _ = codes(A[both], Bv[both])
            kap, ac1 = kappa_ac1(ca, cb)
            idx_both = np.flatnonzero(both)
            kb, ab = [], []
            for _ in range(B):
                s = idx_both[rng_b.integers(0, nb, nb)]
                x, y, _ = codes(A[s], Bv[s])
                kk, aa = kappa_ac1(x, y)
                kb.append(kk)
                ab.append(aa)
            kb, ab = np.array(kb, float), np.array(ab, float)
            row.update({"categories": int(len(set(A[both]) | set(Bv[both]))), "kappa": kap, "ac1": ac1,
                        "kappa_lo": np.nanquantile(kb, 0.025) if np.isfinite(kb).any() else np.nan,
                        "kappa_hi": np.nanquantile(kb, 0.975) if np.isfinite(kb).any() else np.nan,
                        "ac1_lo": np.nanquantile(ab, 0.025) if np.isfinite(ab).any() else np.nan,
                        "ac1_hi": np.nanquantile(ab, 0.975) if np.isfinite(ab).any() else np.nan})
        # null: agreement among both-valued swapped pairs, null-eligible incidents only
        sel = np.flatnonzero(in_null)
        obs_b = both[sel]
        row["null_eligible_incidents"] = int(len(sel))
        row["observed_agreement_null_subset"] = (agree[sel].sum() / obs_b.sum()) if obs_b.sum() else np.nan
        null_vals = []
        for d in range(D):
            j = partners[d, sel]
            Bs = Bv[j]
            bv = va[sel] & valued(Bs, f)
            null_vals.append((A[sel][bv] == Bs[bv]).mean() if bv.any() else np.nan)
        null_vals = np.array(null_vals, float)
        row["null_mean"] = float(np.nanmean(null_vals)) if np.isfinite(null_vals).any() else np.nan
        row["null_p95"] = float(np.nanquantile(null_vals, 0.95)) if np.isfinite(null_vals).any() else np.nan
        row["null_p_value"] = float((np.sum(null_vals >= row["observed_agreement_null_subset"]) + 1) / (D + 1)) \
            if np.isfinite(null_vals).any() and row["observed_agreement_null_subset"] == row["observed_agreement_null_subset"] else np.nan
        rows.append(row)
        for p, g in pairs.groupby("pair", sort=True):
            ix = g.index.to_numpy()
            nbp = int(both[ix].sum())
            by_pair.append({"field": f, "pair": p, "incidents": len(ix), "agree": int(agree[ix].sum()),
                            "disagree": int(disagree[ix].sum()), "unknown_or_redacted": int(unk[ix].sum()),
                            "both_valued": nbp, "agreement_both_valued": agree[ix].sum() / nbp if nbp else np.nan})
    res = pd.DataFrame(rows)
    L.write_csv(res, "rq2_fields.csv")
    L.write_csv(pd.DataFrame(by_pair), "rq2_fields_by_pair.csv")

    # M9 direction of injury class, operator versus other entity
    A = pairs["A::" + INJ].to_numpy(dtype=object)
    Bv = pairs["B::" + INJ].to_numpy(dtype=object)
    one_op = pairs.op_a ^ pairs.op_b
    both_known = valued(A, INJ) & valued(Bv, INJ)
    sel = pairs[one_op & both_known]
    op_cls = np.where(sel.op_a, sel["A::" + INJ], sel["B::" + INJ])
    ot_cls = np.where(sel.op_a, sel["B::" + INJ], sel["A::" + INJ])
    op_r = np.array([L.SEV_ORDER[x] for x in op_cls])
    ot_r = np.array([L.SEV_ORDER[x] for x in ot_cls])
    hi_op, hi_ot = int((op_r > ot_r).sum()), int((ot_r > op_r).sum())
    m9 = {"incidents_one_operator_both_known": int(len(sel)), "operator_higher": hi_op, "other_higher": hi_ot,
          "tie": int((op_r == ot_r).sum()), "sign_test_p": L.sign_test_p(hi_op, hi_op + hi_ot),
          "incidents_operator_unidentified_or_both": int((~one_op).sum())}
    trans = pd.crosstab(pd.Series(op_cls, name="operator"), pd.Series(ot_cls, name="other_entity"))
    L.write_csv(trans.reset_index(), "rq2_injury_operator_vs_other.csv")

    pair_counts = pairs.pair.value_counts()
    top2 = pair_counts.head(2).sum() / n if n else np.nan
    rq2c = cfg["rq2"]["answered_if"]
    inj = res.set_index("field").loc[INJ]
    n_fields50 = int((res[res.field != INJ].both_valued >= min_rank).sum())
    answered = (inj.both_valued >= rq2c["min_incidents_both_valued_injury"]) and \
               (n_fields50 >= rq2c["min_fields_with_50_both_valued"])
    summary = {"incidents_analysed": n, **info, "pairs": pair_counts.to_dict(),
               "top2_pair_share": top2, "top2_over_80pct": bool(top2 > 0.8),
               "null_eligible_incidents": int(in_null.sum()),
               "injury_both_valued": int(inj.both_valued), "fields_with_50_both_valued": n_fields50,
               "rq2_answered": bool(answered), "M9": m9,
               "narrative_identical_pairs": int(pairs.narrative_identical.sum()),
               "bootstrap_draws": B, "permutation_draws": D}
    L.write_json(summary, "rq2_summary.json")
    print({k: summary[k] for k in ("incidents_analysed", "top2_pair_share", "injury_both_valued",
                                   "fields_with_50_both_valued", "rq2_answered", "M9")})


if __name__ == "__main__":
    main()
