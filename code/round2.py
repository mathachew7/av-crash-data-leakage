"""Round 2 (blind review R1 fixes): extra statistics on top of P4-P7, written to results/round2.json.

Reads earlier result files and the raw archive ADS file; never rewrites an earlier output.
  M5  kappa and AC1 with bootstrap 95% intervals for every compared field (collected from rq2_fields.csv),
      operator vs non-operator sign test, base-rate expected agreement for the injury class (m4).
  M6  reconciliation of 60 configured fields with 59 compared fields.
  m1  share of consecutive version pairs that change no structured field.
  m2  355 co-reported incidents (gate) vs 353 (RQ2).
  m3  transition-period reports in the S1 denominator.
  m5  Operating Entity agreement with punctuation-normalised names.
  M2  label-noise experiment: logistic regression trained on first-version vs latest-version labels.
  M4  rule envelope as absolute and relative shifts, with no comparison to the bootstrap interval.

Label-noise design (fixed before any result was seen):
  unit = archive ADS crash report with a known class (none, injury, fatal) in its first and latest version;
  target = two-level injury class (any injury = injury or fatal, versus none);
  features = latest-version structured fields (same features for both label sources), one-hot,
  categories with fewer than 5 reports pooled; Highest Injury Severity Alleged, Incident Date,
  Incident Time, City, Model are left out, SV Precrash Speed is binned;
  split = 5-fold StratifiedGroupKFold on the latest-version labels, groups = Same Incident ID
  (blank -> own Report ID), shuffle with the master seed;
  model = LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000, solver='lbfgs');
  evaluation = out-of-fold predictions, macro-F1 against latest-version labels (reference) and against
  first-version labels; paired bootstrap over incidents (1,000 draws, bootstrap seed) for the difference.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

import p6_rq2
import rq1_engine as E
import sgo_lib as L

INJ = p6_rq2.INJ
LN_DROP = ["Highest Injury Severity Alleged", "Incident Date", "Incident Time (24:00)", "City", "Model",
           "SV Precrash Speed (MPH)"]
SPEED_BINS = [-0.5, 0.5, 5, 15, 30, 1e9]
SPEED_LABELS = ["0", "1-5", "6-15", "16-30", "31+"]


def rj(name: str) -> dict:
    return json.loads((L.RESULTS / name).read_text())


def punct_norm(v: str) -> str:
    """Case-fold, drop every non-alphanumeric character, collapse spaces (suffixes kept)."""
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", L.basic_norm(v)).split())


def base_rate_agreement(a: np.ndarray, b: np.ndarray) -> dict:
    """Expected agreement under independent marginals (kappa chance term) and under a pooled base rate."""
    cats = sorted(set(a) | set(b))
    pa = {c: float(np.mean(a == c)) for c in cats}
    pb = {c: float(np.mean(b == c)) for c in cats}
    pooled = {c: (pa[c] + pb[c]) / 2 for c in cats}
    return {"categories": cats, "marginal_a": pa, "marginal_b": pb,
            "expected_independent_marginals": sum(pa[c] * pb[c] for c in cats),
            "expected_pooled_base_rate": sum(p * p for p in pooled.values()),
            "majority_class_share": max(pooled.values())}


def speed_bin(raw: str) -> str:
    try:
        x = float(str(raw).strip())
    except ValueError:
        return "unknown"
    if not np.isfinite(x) or x < 0:
        return "unknown"
    return str(pd.cut([x], SPEED_BINS, labels=SPEED_LABELS)[0])


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(y, p, average="macro", labels=[0, 1], zero_division=0))


def label_noise(df: pd.DataFrame, P: dict, cfg: dict) -> tuple[dict, pd.DataFrame]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import OneHotEncoder

    seed = cfg["seeds"]["master"]
    anyinj = set(cfg["any_injury_classes"])
    ch = P["chains"]
    known = ch[ch.sev_first.isin(L.SEV_ORDER) & ch.sev_last.isin(L.SEV_ORDER)].reset_index(drop=True)
    last = df.loc[known.last_idx]
    sid = last["Same Incident ID"].map(L.basic_norm).values
    groups = np.where(sid == "", "R:" + known.report_id, "S:" + sid)
    cols = [f["column"] for f in cfg["fields"] if f["column"] not in LN_DROP]
    X = pd.DataFrame({c: P["norm"].loc[known.last_idx, c].values for c in cols})
    X["speed_bin"] = [speed_bin(v) for v in last["SV Precrash Speed (MPH)"]]
    y_first = known.sev_first.isin(anyinj).astype(int).to_numpy()
    y_last = known.sev_last.isin(anyinj).astype(int).to_numpy()

    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = {"first": np.full(len(X), -1), "latest": np.full(len(X), -1)}
    fold_id = np.full(len(X), -1)
    train_diff = []
    for k, (tr, te) in enumerate(folds.split(X, y_last, groups)):
        enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False)
        Xtr = enc.fit_transform(X.iloc[tr])
        Xte = enc.transform(X.iloc[te])
        fold_id[te] = k
        train_diff.append(float(np.mean(y_first[tr] != y_last[tr])))
        for name, y in (("first", y_first), ("latest", y_last)):
            m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, solver="lbfgs")
            m.fit(Xtr, y[tr])
            oof[name][te] = m.predict(Xte)

    pf, pl = oof["first"], oof["latest"]
    rng = np.random.default_rng(cfg["seeds"]["bootstrap"])
    ug, ginv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(ginv == i) for i in range(len(ug))]
    diffs = []
    for _ in range(cfg["draws"]["bootstrap"]):
        pick = rng.integers(0, len(ug), len(ug))
        ix = np.concatenate([members[i] for i in pick])
        diffs.append(macro_f1(y_last[ix], pl[ix]) - macro_f1(y_last[ix], pf[ix]))
    diffs = np.array(diffs)
    changed = y_first != y_last
    res = {
        "design": "see module docstring of code/round2.py (fixed before results)",
        "population": "archive ADS crash reports with a known class in first and latest version",
        "reports": int(len(X)), "incident_groups": int(len(ug)), "folds": 5, "seed": seed,
        "features_raw_columns": len(cols) + 1,
        "positives_first": int(y_first.sum()), "positives_latest": int(y_last.sum()),
        "labels_differ": int(changed.sum()), "labels_differ_share": float(changed.mean()),
        "labels_differ_among_multi_version": int(changed[known.n_versions.to_numpy() >= 2].sum()),
        "multi_version_reports_in_population": int((known.n_versions >= 2).sum()),
        "training_labels_differ_share_per_fold": train_diff,
        "reports_dropped_unknown_first_or_latest": int(len(ch) - len(known)),
        "macro_f1": {
            "trained_first_eval_latest": macro_f1(y_last, pf),
            "trained_latest_eval_latest": macro_f1(y_last, pl),
            "trained_first_eval_first": macro_f1(y_first, pf),
            "trained_latest_eval_first": macro_f1(y_first, pl)},
        "diff_latest_minus_first_eval_latest": {
            "value": macro_f1(y_last, pl) - macro_f1(y_last, pf),
            "boot_lo": float(np.quantile(diffs, 0.025)), "boot_hi": float(np.quantile(diffs, 0.975)),
            "draws": int(len(diffs)), "unit": "incident group"},
        "test_predictions_differ": int((pf != pl).sum()),
        "test_predictions_differ_share": float(np.mean(pf != pl)),
        "test_predictions_differ_on_changed_labels": int((pf != pl)[changed].sum()),
        "predicted_positive_first": int(pf.sum()), "predicted_positive_latest": int(pl.sum()),
    }
    per = pd.DataFrame({"report_id": known.report_id, "group": groups, "fold": fold_id,
                        "label_first": y_first, "label_latest": y_last, "pred_trained_first": pf,
                        "pred_trained_latest": pl})
    return res, per


def main():
    cfg = L.load_config()
    raw = L.read_raw("archive", "ADS")
    df, _ = L.crash_rows(raw, cfg)
    P = E.prepare(df, cfg, "archive")
    out = {}

    # ---------------- M6: field reconciliation
    cfg_fields = [f["column"] for f in cfg["fields"]]
    rq2f = pd.read_csv(L.RESULTS / "rq2_fields.csv")
    compared = [f for f in rq2f.field if f != INJ]
    dropped = [f for f in cfg_fields if f not in compared]
    out["M6_fields"] = {
        "configured_fields": len(cfg_fields),
        "configured_value_fields": sum(f["type"] == "value" for f in cfg["fields"]),
        "configured_flag_fields": sum(f["type"] == "flag" for f in cfg["fields"]),
        "rq2_compared_configured_fields": len(compared),
        "rq2_dropped": dropped,
        "rq2_dropped_reason": "Reporting Entity defines the two co-reporters, so it differs in every pair by "
                              "construction (p6_rq2.build_pairs_from excludes it)",
        "rq2_derived_rows": [INJ],
        "rq2_rows_total": int(len(rq2f)),
        "rq1_fields_diffed": len(cfg_fields),
    }

    # ---------------- M5: kappa and AC1 with intervals, every compared field
    keep = ["field", "both_valued", "agreement_both_valued", "categories", "kappa", "kappa_lo", "kappa_hi",
            "ac1", "ac1_lo", "ac1_hi"]
    tab = rq2f[keep].copy()
    L.write_csv(tab, "r2_kappa_ac1_all_fields.csv")
    out["M5_kappa_ac1"] = {
        "file": "r2_kappa_ac1_all_fields.csv", "rows": int(len(tab)),
        "bootstrap_draws": int(rj("rq2_summary.json")["bootstrap_draws"]),
        "kappa_undefined_fields": tab.loc[tab.kappa.isna(), "field"].tolist(),
        "ac1_undefined_fields": tab.loc[tab.ac1.isna(), "field"].tolist(),
        "kappa_min": float(tab.kappa.min()), "kappa_min_field": tab.loc[tab.kappa.idxmin(), "field"],
        "kappa_median": float(tab.kappa.median()),
        "ac1_min": float(tab.ac1.min()), "ac1_min_field": tab.loc[tab.ac1.idxmin(), "field"],
        "ac1_median": float(tab.ac1.median()),
        "fields_kappa_below_0_8": int((tab.kappa < 0.8).sum()),
        "fields_kappa_lo_below_0_6": int((tab.kappa_lo < 0.6).sum()),
        "injury": tab[tab.field == INJ].iloc[0].to_dict(),
    }

    # sign test and base rates
    pairs, _, _ = p6_rq2.build_pairs_from(df, cfg)
    m9 = rj("rq2_summary.json")["M9"]
    out["M5_sign_test"] = {
        **m9,
        "discordant_pairs": m9["operator_higher"] + m9["other_higher"],
        "result": "no discordant pair, so the sign test has n = 0 and no p-value; neither role reports a "
                  "higher class in any of the compared incidents",
    }
    A = pairs["A::" + INJ].to_numpy(dtype=object)
    Bv = pairs["B::" + INJ].to_numpy(dtype=object)
    bk = p6_rq2.valued(A, INJ) & p6_rq2.valued(Bv, INJ)
    br = base_rate_agreement(A[bk], Bv[bk])
    inj_row = rq2f.set_index("field").loc[INJ]
    br.update({"n_both_known": int(bk.sum()), "observed_agreement": float(inj_row.agreement_both_valued),
               "permutation_null_mean": float(inj_row.null_mean), "permutation_null_p95": float(inj_row.null_p95)})
    out["m4_injury_base_rate"] = br

    # ---------------- m5: Operating Entity with punctuation-normalised names
    a = np.array([punct_norm(v) if v not in L.NONVALUES else v for v in pairs["A::Operating Entity"]], dtype=object)
    b = np.array([punct_norm(v) if v not in L.NONVALUES else v for v in pairs["B::Operating Entity"]], dtype=object)
    both = p6_rq2.valued(a, "Operating Entity") & p6_rq2.valued(b, "Operating Entity")
    ag = int((both & (a == b)).sum())
    lo, hi = L.wilson(ag, int(both.sum()))
    oe = rq2f.set_index("field").loc["Operating Entity"]
    ca, cb, _ = p6_rq2.codes(a[both], b[both])
    kap, ac1 = p6_rq2.kappa_ac1(ca, cb)
    out["m5_operating_entity"] = {
        "frozen_normalisation": {"agree": int(oe.agree), "both_valued": int(oe.both_valued),
                                 "agreement": float(oe.agreement_both_valued), "kappa": float(oe.kappa),
                                 "ac1": float(oe.ac1)},
        "punctuation_normalised": {"agree": ag, "both_valued": int(both.sum()),
                                   "agreement": ag / both.sum() if both.sum() else np.nan,
                                   "wilson_lo": lo, "wilson_hi": hi, "kappa": kap, "ac1": ac1,
                                   "rule": "case-fold, every non-alphanumeric character to a space, spaces "
                                           "collapsed; company suffixes kept"},
        "disagreements_remaining": sorted({f"{x} | {y}" for x, y in zip(a[both], b[both]) if x != y}),
    }

    # ---------------- m1: no structured change share
    m5 = rj("rq1_summary.json")["M5"]
    n_pairs = m5["version_pairs"]
    no_struct = n_pairs - m5["structured_change"]
    lo, hi = L.wilson(no_struct, n_pairs)
    out["m1_no_structured_change"] = {
        "version_pairs": n_pairs, "no_structured_change": no_struct, "share": no_struct / n_pairs,
        "wilson_lo": lo, "wilson_hi": hi,
        "of_which_no_change_at_all": m5["empty_updates"], "of_which_narrative_only": m5["narrative_only"],
        "no_change_at_all_share": m5["empty_share"],
        "definitions": "no_structured_change: none of the 60 structured fields revised (narrative may change); "
                       "no_change_at_all (the 65.4% figure): no structured field and no narrative revised"}

    # ---------------- m2: 355 vs 353
    sid_raw = df["Same Incident ID"].str.strip()
    g = df[sid_raw != ""]
    ent_any = g.groupby(g["Same Incident ID"])["Reporting Entity"].nunique()
    gate_set = set(ent_any[ent_any >= 2].index.map(L.basic_norm))
    rq2_set = set(pairs.sid)
    only_gate = sorted(gate_set - rq2_set)
    detail = []
    ch = P["chains"]
    last = df.loc[ch.last_idx]
    ch_sid = last["Same Incident ID"].map(L.basic_norm).values
    for s in only_gate:
        rows = g[g["Same Incident ID"].map(L.basic_norm) == s]
        rids = sorted(rows["Report ID"].unique())
        latest_sids = {r: ch_sid[ch.report_id.to_numpy() == r][0] for r in rids}
        detail.append({"same_incident_id": s, "report_ids": rids,
                       "entities_any_version": sorted(rows["Reporting Entity"].str.strip().unique()),
                       "latest_version_same_incident_id": latest_sids})
    out["m2_co_reported"] = {
        "gate_count": int(len(gate_set)), "gate_rule": "any version of any crash row; raw Same Incident ID; "
                                                       "two or more Reporting Entity values (p2_gate.py)",
        "rq2_count": int(len(rq2_set)), "rq2_rule": "latest version of each report; Same Incident ID and "
                                                     "Reporting Entity from that version; exactly two entities",
        "only_in_gate": detail, "only_in_rq2": sorted(rq2_set - gate_set),
        "p2_gate_json_value": rj("p2_gate.json")["counts"]["archive_ADS"]["co_reported_incidents"]}

    # ---------------- m3: transition reports in S1
    multi = ch[ch.n_versions >= 2]
    kn = multi[multi.sev_first.isin(L.SEV_ORDER) & multi.sev_last.isin(L.SEV_ORDER)]
    by_reg = {}
    for reg, s in kn.groupby("regime", sort=True):
        by_reg[reg] = {"known_both_ends": int(len(s)), "class_changed": int((s.sev_first != s.sev_last).sum()),
                       "escalation": int((s.sev_move == "escalation").sum()),
                       "de_escalation": int((s.sev_move == "de_escalation").sum())}
    out["m3_s1_by_regime"] = {"regime_basis": cfg["regimes"]["basis"], "transition_months": cfg["regimes"]["transition"],
                              "by_regime": by_reg, "total_known_both_ends": int(len(kn))}

    # ---------------- M4: envelope as plain shifts
    tot = rj("rq3_summary.json")["totals"]
    base = tot["any_injury_operator_latest"]
    rules = ["latest_recent", "first", "other_entity", "maximum", "minimum"]
    shifts = {r: {"count": tot[f"any_injury_{r}"], "abs_shift": tot[f"any_injury_{r}"] - base,
                  "rel_shift": (tot[f"any_injury_{r}"] - base) / base} for r in rules}
    env = tot["any_injury_maximum"] - tot["any_injury_minimum"]
    all_counts = [tot[f"any_injury_{r}"] for r in ["operator_latest"] + rules]
    cells = pd.read_csv(L.RESULTS / "rq3_cells.csv")
    el = cells[cells.incidents >= cfg["rq3"]["min_cell"]].copy()
    el["max_abs_shift_any_rule"] = el[[f"diff_{r}" for r in rules]].abs().max(axis=1)
    cell_tab = el[["entity", "year", "incidents", "any_injury_operator_latest", "any_injury_maximum",
                   "any_injury_minimum", "envelope_abs", "max_abs_shift_any_rule"]].copy()
    cell_tab["envelope_rel_to_baseline"] = np.where(el.any_injury_operator_latest > 0,
                                                    el.envelope_abs / el.any_injury_operator_latest.where(
                                                        el.any_injury_operator_latest > 0), np.nan)
    L.write_csv(cell_tab, "r2_rule_envelope_cells.csv")
    out["M4_envelope"] = {
        "baseline_any_injury": base, "shifts_by_rule": shifts,
        "envelope_max_minus_min_abs": env, "envelope_max_minus_min_rel": env / base,
        "range_all_six_rules": [min(all_counts), max(all_counts)],
        "range_all_six_rules_abs": max(all_counts) - min(all_counts),
        "range_all_six_rules_rel": (max(all_counts) - min(all_counts)) / base,
        "fatal_by_rule": {r: tot[f"fatal_{r}"] for r in ["operator_latest"] + rules},
        "cells_file": "r2_rule_envelope_cells.csv", "eligible_cells": int(len(cell_tab)),
        "cell_envelope_abs_max": int(cell_tab.envelope_abs.max()),
        "cell_envelope_abs_median": float(cell_tab.envelope_abs.median()),
        "note": "deterministic shifts on the full set of reported crashes; no sampling interval is used"}

    # ---------------- M2: label-noise experiment
    ln, per = label_noise(df, P, cfg)
    L.write_csv(per, "r2_label_noise_predictions.csv")
    out["M2_label_noise"] = ln

    L.write_json(out, "round2.json")
    print(json.dumps({"M6": out["M6_fields"]["rq2_dropped"], "m2": [d["same_incident_id"] for d in detail],
                      "M2": ln["macro_f1"], "diff": ln["diff_latest_minus_first_eval_latest"],
                      "labels_differ": ln["labels_differ"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
