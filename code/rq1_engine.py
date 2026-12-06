"""RQ1 engine: version chains, field diffs, change classes, severity movement.

Used by p4_rq1.py (primary population) and p8_secondary.py (secondary populations).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import sgo_lib as L


def regime_of(month_idx: float, snapshot: str, cfg: dict) -> str:
    if snapshot == "current":
        return "R3"
    r = cfg["regimes"]
    lo1, hi1 = (L.month_index(x) for x in r["R1_original_first_amended"])
    tlo, thi = (L.month_index(x) for x in r["transition"])
    lo2, hi2 = (L.month_index(x) for x in r["R2_second_amended"])
    if month_idx != month_idx:
        return "unknown"
    if lo1 <= month_idx <= hi1:
        return "R1"
    if tlo <= month_idx <= thi:
        return "transition"
    if lo2 <= month_idx <= hi2:
        return "R2"
    return "outside"


def prepare(df: pd.DataFrame, cfg: dict, snapshot: str) -> dict:
    """Crash rows -> chains plus normalised tokens."""
    fields = cfg["fields"]
    norm = L.normalise_frame(df, fields)
    nar = cfg["narrative"]
    norm["__narrative__"] = [
        L.REDACTED if (L.basic_norm(c) == "y" or L.is_redaction_text(v))
        else (L.basic_norm(v) or L.MISSING)
        for v, c in zip(df[nar["column"]], df.get(nar["cbi_flag"], pd.Series([""] * len(df), index=df.index)))]
    for idf in cfg["identifier_fields"]:
        norm["__id__" + idf] = df[idf].map(L.basic_norm)
    sev = df["Highest Injury Severity Alleged"].map(lambda v: L.severity_class(v, cfg))
    sub = df["Report Submission Date"].map(L.month_index)
    ch = L.chains(df)
    end_key = f"{snapshot}_coverage_end_month"
    end = L.month_index(cfg["snapshot"][end_key])
    ch["first_month"] = sub.loc[ch.first_idx].values
    ch["last_month"] = sub.loc[ch.last_idx].values
    ch["months_first_to_last"] = ch["last_month"] - ch["first_month"]
    ch["regime"] = [regime_of(m, snapshot, cfg) for m in ch["first_month"]]
    ch["uncensored"] = ch["first_month"] <= end - cfg["censoring"]["months"]
    ch["last_type"] = df.loc[ch.last_idx, "Report Type"].str.strip().values
    ch["entity"] = df.loc[ch.first_idx, "Reporting Entity"].str.strip().values
    ch["sev_first"] = sev.loc[ch.first_idx].values
    ch["sev_last"] = sev.loc[ch.last_idx].values
    ch["sev_raw_first"] = df.loc[ch.first_idx, "Highest Injury Severity Alleged"].str.strip().values
    ch["sev_raw_last"] = df.loc[ch.last_idx, "Highest Injury Severity Alleged"].str.strip().values
    ch["sev_move"] = [L.severity_move(a, b) for a, b in zip(ch.sev_first, ch.sev_last)]
    return {"df": df, "norm": norm, "sev": sev, "chains": ch}


def field_diffs(P: dict, cfg: dict, mode: str = "first_last") -> pd.DataFrame:
    """Long table: one row per (report or version pair, field) for multi-version reports.

    mode 'first_last' compares the first and last version; 'consecutive' every adjacent pair.
    """
    df, norm, ch = P["df"], P["norm"], P["chains"]
    multi = ch[ch.n_versions >= 2]
    pairs = []
    for r in multi.itertuples(index=False):
        if mode == "first_last":
            pairs.append((r.report_id, r.idx_list[0], r.idx_list[-1], 1, r.n_versions))
        else:
            for k in range(1, len(r.idx_list)):
                pairs.append((r.report_id, r.idx_list[k - 1], r.idx_list[k], k, k + 1))
    if not pairs:
        return pd.DataFrame()
    rid, a, b, va, vb = map(list, zip(*pairs))
    a_idx, b_idx = pd.Index(a), pd.Index(b)
    meta = ch.set_index("report_id")
    later_type = df.loc[b_idx, "Report Type"].str.strip().values
    out = []
    for f in cfg["fields"]:
        col = f["column"]
        raw_a = df.loc[a_idx, col].values if col in df.columns else np.array([""] * len(a))
        raw_b = df.loc[b_idx, col].values if col in df.columns else np.array([""] * len(b))
        na, nb = norm.loc[a_idx, col].values, norm.loc[b_idx, col].values
        cls = [L.change_class(x, y, rx, ry) for x, y, rx, ry in zip(na, nb, raw_a, raw_b)]
        out.append(pd.DataFrame({
            "report_id": rid, "from_version": va, "to_version": vb,
            "field": col, "group": f["group"], "ftype": f["type"],
            "raw_old": raw_a, "raw_new": raw_b, "norm_old": na, "norm_new": nb,
            "change_class": cls, "later_type": later_type}))
    nar_a = norm.loc[a_idx, "__narrative__"].values
    nar_b = norm.loc[b_idx, "__narrative__"].values
    out.append(pd.DataFrame({
        "report_id": rid, "from_version": va, "to_version": vb, "field": "Narrative",
        "group": "Narrative", "ftype": "narrative", "raw_old": "", "raw_new": "",
        "norm_old": "", "norm_new": "",
        "change_class": [L.change_class(x, y) for x, y in zip(nar_a, nar_b)],
        "later_type": later_type}))
    d = pd.concat(out, ignore_index=True)
    d["regime"] = meta.loc[d.report_id, "regime"].values
    d["uncensored"] = meta.loc[d.report_id, "uncensored"].values
    d["revised"] = d.change_class.isin(L.REVISION_CLASSES)
    return d


def rate_table(d: pd.DataFrame, by: list[str], unit: str = "field") -> pd.DataFrame:
    """Per-field (or per-group) revision rate with Wilson 95% intervals and class shares."""
    if unit == "group":
        g = (d.groupby(by + ["report_id", "from_version", "to_version", "group"], observed=True)
             .agg(revised=("revised", "any")).reset_index())
        key = "group"
    else:
        g = d
        key = "field"
    rows = []
    for k, s in g.groupby(by + [key], observed=True, sort=True):
        n, kk = len(s), int(s.revised.sum())
        lo, hi = L.wilson(kk, n)
        row = dict(zip(by + [key], k if isinstance(k, tuple) else (k,)))
        row.update({"n": n, "revised": kk, "rate": kk / n if n else np.nan,
                    "wilson_lo": lo, "wilson_hi": hi})
        if unit == "field":
            for c in L.REVISION_CLASSES + ("formatting_only",):
                row[c] = int((s.change_class == c).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def severity_tables(P: dict, cfg: dict, subset=None) -> dict:
    ch = P["chains"]
    multi = ch[ch.n_versions >= 2]
    if subset is not None:
        multi = multi[subset(multi)]
    order = ["fatal", "injury", "none", "unknown", "unmapped"]
    mat = pd.crosstab(pd.Categorical(multi.sev_first, order), pd.Categorical(multi.sev_last, order),
                      dropna=False)
    mat.index.name, mat.columns.name = "first", "last"
    known = multi[multi.sev_first.isin(L.SEV_ORDER) & multi.sev_last.isin(L.SEV_ORDER)]
    s1k = int((known.sev_first != known.sev_last).sum())
    moves = multi.sev_move.value_counts().reindex(
        ["same", "escalation", "de_escalation", "unknown_to_known", "known_to_unknown"], fill_value=0)
    lo, hi = L.wilson(s1k, len(known))
    s1 = {"numerator": s1k, "denominator_both_known": int(len(known)),
          "S1": s1k / len(known) if len(known) else np.nan, "wilson_lo": lo, "wilson_hi": hi,
          "multi_version_reports": int(len(multi)), "all_reports": int(len(ch)),
          "share_of_multi_version": s1k / len(multi) if len(multi) else np.nan,
          "share_of_all_reports": s1k / len(ch) if len(ch) else np.nan,
          "unmapped_values": sorted(set(multi.loc[multi.sev_first == "unmapped", "sev_raw_first"]) |
                                    set(multi.loc[multi.sev_last == "unmapped", "sev_raw_last"]))}
    mv = []
    for m, k in moves.items():
        lo, hi = L.wilson(int(k), len(multi))
        mv.append({"move": m, "count": int(k), "share_of_multi_version": k / len(multi) if len(multi) else np.nan,
                   "wilson_lo": lo, "wilson_hi": hi})
    raw = pd.crosstab(multi.sev_raw_first.replace("", "(blank)"), multi.sev_raw_last.replace("", "(blank)"))
    return {"matrix": mat, "S1": s1, "moves": pd.DataFrame(mv), "raw_matrix": raw}


def pair_summary(dc: pd.DataFrame) -> dict:
    """M5 empty updates and the narrative-only share over consecutive version pairs."""
    key = ["report_id", "from_version", "to_version"]
    s = dc[dc.ftype != "narrative"].groupby(key).revised.any().rename("structured")
    n = dc[dc.ftype == "narrative"].set_index(key).revised.rename("narrative")
    p = pd.concat([s, n], axis=1).reset_index()
    total = len(p)
    empty = int((~p.structured & ~p.narrative).sum())
    nar_only = int((~p.structured & p.narrative).sum())
    lo, hi = L.wilson(empty, total)
    return {"version_pairs": total, "empty_updates": empty, "empty_share": empty / total if total else np.nan,
            "empty_wilson_lo": lo, "empty_wilson_hi": hi,
            "narrative_only": nar_only, "structured_change": int(p.structured.sum()),
            "empty_or_narrative_only_share": (empty + nar_only) / total if total else np.nan}, p


def identifier_stability(P: dict, cfg: dict) -> dict:
    ch, norm = P["chains"], P["norm"]
    multi = ch[ch.n_versions >= 2]
    out = {"multi_version_reports": int(len(multi))}
    for idf in cfg["identifier_fields"]:
        col = "__id__" + idf
        changed = blank_any = 0
        for r in multi.itertuples(index=False):
            vals = list(norm.loc[r.idx_list, col])
            if len(set(vals)) > 1:
                changed += 1
            if "" in vals:
                blank_any += 1
        lo, hi = L.wilson(changed, len(multi))
        out[idf] = {"reports_with_differing_values": changed,
                    "share": changed / len(multi) if len(multi) else np.nan,
                    "wilson_lo": lo, "wilson_hi": hi, "reports_with_a_blank_value": blank_any}
    return out


def months_summary(P: dict) -> dict:
    ch = P["chains"]
    m = ch.loc[ch.n_versions >= 2, "months_first_to_last"].dropna()
    return {"n": int(len(m)), "median_months": float(np.median(m)) if len(m) else np.nan,
            "p90_months": float(np.quantile(m, 0.9)) if len(m) else np.nan,
            "max_months": float(m.max()) if len(m) else np.nan,
            "note": "month resolution: submission dates are MON-YYYY"}


def prevalence(P: dict, by: str | None = None) -> pd.DataFrame:
    ch = P["chains"]
    groups = [("all", ch)] if by is None else list(ch.groupby(by, sort=True))
    rows = []
    for k, g in groups:
        n, kk = len(g), int((g.n_versions >= 2).sum())
        lo, hi = L.wilson(kk, n)
        rows.append({"group": k, "reports": n, "multi_version": kk, "share": kk / n if n else np.nan,
                     "wilson_lo": lo, "wilson_hi": hi,
                     "complete_chains_multi": int(g.loc[g.n_versions >= 2, "complete"].sum())})
    return pd.DataFrame(rows)
