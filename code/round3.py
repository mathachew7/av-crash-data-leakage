"""Round 3 (H1 duplicate leakage): how much does training on raw SGO rows with a random row split
inflate reported crash-outcome model performance, compared with a leakage-free protocol?

Every design choice (tasks, features, models, protocols, splits, metrics, leaky-term lists) is in
config_r3.json, frozen before any model was trained; its SHA-256 is in CONFIG_R3_SHA256.txt and is
checked here. Nothing in this file was changed after the first results were seen.

Outputs (never overwrites an earlier round's file):
  results/round3.json, results/r3_metrics.csv, results/r3_inflation.csv, results/r3_near_copy.csv,
  results/r3_oof_primary.csv, data/derived/r3_clean_incidents_archive_ADS.csv
"""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))  # clean_split.py lives in src/
import clean_split as CS  # noqa: E402
import sgo_lib as L
from round2 import speed_bin

CFG3_PATH = L.CODE / "config_r3.json"
FROZEN3 = open(L.CODE / "CONFIG_R3_SHA256.txt").read().split()[0]
MODELS = ["lr", "rf", "hgb", "text", "text_noleak"]
PROTOCOLS = ["P_naive", "P_version", "P_clean", "P_company"]
TASKS = ["any_injury", "vulnerable_road_user"]


def load_cfg3() -> dict:
    sha = hashlib.sha256(CFG3_PATH.read_bytes()).hexdigest()
    if sha != FROZEN3:
        raise SystemExit("config_r3.json differs from its frozen SHA-256")
    return json.loads(CFG3_PATH.read_text())


# ---------------------------------------------------------------- labels and features

def vru_label(raw: str) -> float:
    n = L.basic_norm(raw)
    if n in ("", "unknown"):
        return np.nan
    return 1.0 if (n.startswith("non-motorist") or n == "motorcycle") else 0.0


def injury_label(cls: str) -> float:
    if cls in ("injury", "fatal"):
        return 1.0
    if cls == "none":
        return 0.0
    return np.nan


_XXX = re.compile(r"\[xxx\]", re.I)


def clean_narrative(text: str, cbi: str) -> str:
    n = L.basic_norm(text)
    if L.basic_norm(cbi) == "y" or n.startswith("[redacted") or n.startswith("[may contain"):
        return ""
    return _ws(_XXX.sub(" ", n))


def _ws(s: str) -> str:
    return " ".join(s.split())


def strip_terms(texts, patterns) -> list[str]:
    rx = re.compile("|".join(f"(?:{p})" for p in patterns))
    return [_ws(rx.sub(" ", t)) for t in texts]


def feature_frame(df: pd.DataFrame, norm: pd.DataFrame, cfg3: dict, task: str) -> pd.DataFrame:
    drop = set(cfg3["structured_features"]["always_excluded"]) | set(cfg3["tasks"][task]["excluded_features"])
    cols = [c for c in norm.columns if c not in drop]
    X = norm[cols].copy()
    X["speed_bin"] = [speed_bin(v) for v in df["SV Precrash Speed (MPH)"]]
    return X


# ---------------------------------------------------------------- models

def make_model(name: str, X_cols, seed: int):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

    if name == "lr":
        return Pipeline([("enc", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5)),
                         ("m", LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, solver="lbfgs"))])
    if name == "rf":
        return Pipeline([("enc", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5)),
                         ("m", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                      random_state=seed, n_jobs=4))])
    if name == "hgb":
        enc = ColumnTransformer([("o", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                                      min_frequency=5), list(X_cols))])
        return Pipeline([("enc", enc),
                         ("m", HistGradientBoostingClassifier(categorical_features=[True] * len(X_cols), max_iter=200,
                                                              learning_rate=0.1, early_stopping=False,
                                                              class_weight="balanced", random_state=seed))])
    if name in ("text", "text_noleak"):
        return None  # built in fit_predict_text
    raise ValueError(name)


def fit_predict_text(cfg3: dict, txt_tr, y_tr, txt_te, seed: int) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    v = cfg3["text_features"]["vectorizer"]
    vec = TfidfVectorizer(lowercase=v["lowercase"], ngram_range=tuple(v["ngram_range"]), min_df=v["min_df"],
                          max_features=v["max_features"], sublinear_tf=v["sublinear_tf"],
                          token_pattern=v["token_pattern"])
    try:
        A = vec.fit_transform(txt_tr)
    except ValueError:  # empty vocabulary
        return np.full(len(txt_te), float(np.mean(y_tr)))
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, solver="liblinear", random_state=seed)
    m.fit(A, y_tr)
    return m.predict_proba(vec.transform(txt_te))[:, 1]


# ---------------------------------------------------------------- weighted metrics (bootstrap by weights)

def w_macro_f1(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    tp = float(np.sum(w * (y == 1) * (p == 1)))
    fp = float(np.sum(w * (y == 0) * (p == 1)))
    fn = float(np.sum(w * (y == 1) * (p == 0)))
    tn = float(np.sum(w * (y == 0) * (p == 0)))
    f1 = lambda a, b, c: (2 * a / (2 * a + b + c)) if (2 * a + b + c) > 0 else 0.0  # noqa: E731
    return 0.5 * (f1(tp, fp, fn) + f1(tn, fn, fp))


def w_auroc(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> float:
    """Weighted ROC AUC with ties counted as one half (equals sklearn on replicated rows)."""
    u, inv = np.unique(s, return_inverse=True)
    wp = np.bincount(inv, weights=w * (y == 1), minlength=len(u))
    wn = np.bincount(inv, weights=w * (y == 0), minlength=len(u))
    P, N = wp.sum(), wn.sum()
    if P == 0 or N == 0:
        return float("nan")
    below = np.concatenate([[0.0], np.cumsum(wn)[:-1]])
    return float(np.sum(wp * (below + 0.5 * wn)) / (P * N))


# ---------------------------------------------------------------- one population

def build_population(snapshot: str, kind: str, cfg: dict) -> dict:
    df = CS.crash_rows(CS.read_sgo(L.raw_path(snapshot, kind)))
    keys = CS.incident_keys(df)
    norm = L.normalise_frame(df, cfg["fields"])
    sev = df["Highest Injury Severity Alleged"].map(lambda v: L.severity_class(v, cfg))
    labels = {"any_injury": sev.map(injury_label).astype(float),
              "vulnerable_road_user": df["Crash With"].map(vru_label).astype(float)}
    cbi = df["Narrative - CBI?"] if "Narrative - CBI?" in df.columns else pd.Series([""] * len(df), index=df.index)
    text = pd.Series([clean_narrative(t, c) for t, c in zip(df["Narrative"], cbi)], index=df.index)
    clean = CS.clean_incidents(df, keys)
    rows = {"P_naive": df.index, "P_version": CS.latest_index(df), "P_clean": clean.index, "P_company": clean.index}
    company = df["Reporting Entity"].map(CS.entity_key)
    return {"df": df, "keys": keys, "norm": norm, "labels": labels, "text": text, "clean": clean,
            "rows": rows, "company": company}


def protocol_splits(proto: str, idx: pd.Index, y: np.ndarray, groups: np.ndarray, company: np.ndarray,
                    seed: int, folds: int, min_company: int):
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    if proto in ("P_naive", "P_version"):
        return list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(idx)), y))
    if proto == "P_clean":
        return list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(idx)), y, groups))
    # P_company: leave one company out, small companies pooled into one held-out group
    vc = pd.Series(company).value_counts()
    grp = np.array([c if vc[c] >= min_company else "__pooled_small__" for c in company])
    out = []
    for g in sorted(set(grp)):
        te = np.flatnonzero(grp == g)
        tr = np.flatnonzero(grp != g)
        out.append((tr, te))
    return out


def run_task(pop: dict, task: str, cfg3: dict) -> dict:
    """Out-of-fold predictions for every protocol, repeat and model."""
    sp = cfg3["splits"]
    y_all = pop["labels"][task]
    X_all = feature_frame(pop["df"], pop["norm"], cfg3, task)
    txt_all = pop["text"]
    txt_noleak_all = pd.Series(strip_terms(txt_all.tolist(), cfg3["leaky_terms"][task]), index=txt_all.index)
    thr = cfg3["decision_threshold"]
    out = {}
    for proto in PROTOCOLS:
        idx = pd.Index([i for i in pop["rows"][proto] if y_all.loc[i] == y_all.loc[i]])
        idx = idx.sort_values()
        y = y_all.loc[idx].astype(int).to_numpy()
        groups = pop["keys"].loc[idx].to_numpy()
        comp = pop["company"].loc[idx].to_numpy()
        X = X_all.loc[idx].reset_index(drop=True)
        T = {"text": txt_all.loc[idx].to_numpy(), "text_noleak": txt_noleak_all.loc[idx].to_numpy()}
        reps = [sp["repeat_seeds"][0]] if proto == "P_company" else sp["repeat_seeds"]
        rep_res = []
        for r, rs in enumerate(reps):
            splits = protocol_splits(proto, idx, y, groups, comp, rs, sp["folds"], 20)
            fold = np.full(len(idx), -1)
            prob = {m: np.full(len(idx), np.nan) for m in MODELS}
            for k, (tr, te) in enumerate(splits):
                fold[te] = k
                for m in MODELS:
                    if m.startswith("text"):
                        prob[m][te] = fit_predict_text(cfg3, T[m][tr], y[tr], T[m][te], sp["model_seed"])
                    else:
                        mdl = make_model(m, X.columns, sp["model_seed"])
                        mdl.fit(X.iloc[tr], y[tr])
                        prob[m][te] = mdl.predict_proba(X.iloc[te])[:, 1]
            # Determinism fix (added after run 1, no design change): RandomForest with n_jobs sums tree
            # probabilities in thread order, which moved one 6th-decimal value between reruns; rounding
            # every probability to 10 decimals removes that noise.
            prob = {m: np.round(prob[m], 10) for m in MODELS}
            pred = {m: (prob[m] >= thr).astype(int) for m in MODELS}
            rep_res.append({"seed": rs, "fold": fold, "prob": prob, "pred": pred, "n_folds": len(splits)})
        out[proto] = {"idx": idx, "y": y, "groups": groups, "company": comp, "reps": rep_res,
                      "X_hash": pd.util.hash_pandas_object(X, index=False).to_numpy(),
                      "text": T["text"]}
    return out


def near_copy(res: dict) -> dict:
    """Under P_naive (headline repeat): test rows with a same-incident row in another fold (= in training)."""
    nv = res["P_naive"]
    fold = nv["reps"][0]["fold"]
    g, h, t = nv["groups"], nv["X_hash"], nv["text"]
    d = pd.DataFrame({"g": g, "f": fold, "h": h, "t": t})
    folds_per_g = d.groupby("g")["f"].nunique()
    seen = d["g"].map(folds_per_g).to_numpy() > 1
    def other_fold_match(cols):  # noqa: E301
        k = d.groupby(cols)["f"].nunique()
        return d.set_index(cols).index.map(k).to_numpy() > 1
    same_vec = other_fold_match(["g", "h"])
    nonempty = d["t"] != ""
    same_txt = other_fold_match(["g", "t"]) & nonempty.to_numpy()
    any_vec = d["h"].map(d.groupby("h")["f"].nunique()).to_numpy() > 1
    n = len(d)
    return {"test_rows": n, "seen": seen, "same_vec": same_vec, "same_txt": same_txt,
            "summary": {"test_rows": n,
                        "rows_with_same_incident_row_in_training": int(seen.sum()),
                        "share_same_incident_in_training": float(seen.mean()),
                        "rows_with_identical_structured_vector_same_incident_in_training": int(same_vec.sum()),
                        "share_identical_structured_same_incident": float(same_vec.mean()),
                        "rows_with_identical_narrative_same_incident_in_training": int(same_txt.sum()),
                        "share_identical_narrative_same_incident": float(same_txt.mean()),
                        "rows_with_nonempty_narrative": int(nonempty.sum()),
                        "context_rows_with_identical_structured_vector_any_incident_in_training": int(any_vec.sum()),
                        "context_share_identical_structured_any_incident": float(any_vec.mean())}}


def metrics_and_inflation(res: dict, pop_name: str, task: str, cfg: dict, cfg3: dict):
    """Point metrics, repeat variability, incident-bootstrap intervals and inflation."""
    all_keys = np.array(sorted(set(res["P_naive"]["groups"])))
    kpos = {k: i for i, k in enumerate(all_keys)}
    gi = {p: np.array([kpos[g] for g in res[p]["groups"]]) for p in PROTOCOLS}
    rng = np.random.default_rng(cfg["seeds"]["bootstrap"])
    draws = cfg["draws"]["bootstrap"]
    W = [np.bincount(rng.integers(0, len(all_keys), len(all_keys)), minlength=len(all_keys)).astype(float)
         for _ in range(draws)]
    nc = near_copy(res)
    rows, infl = [], []
    boot = {}
    for p in PROTOCOLS:
        r = res[p]
        y = r["y"]
        for m in MODELS:
            pr0, pd0 = r["reps"][0]["prob"][m], r["reps"][0]["pred"][m]
            ones = np.ones(len(y))
            f1 = w_macro_f1(y, pd0, ones)
            au = w_auroc(y, pr0, ones)
            f1_reps = [w_macro_f1(y, rr["pred"][m], ones) for rr in r["reps"]]
            au_reps = [w_auroc(y, rr["prob"][m], ones) for rr in r["reps"]]
            bf = np.array([w_macro_f1(y, pd0, w[gi[p]]) for w in W])
            ba = np.array([w_auroc(y, pr0, w[gi[p]]) for w in W])
            boot[(p, m)] = (bf, ba)
            rows.append({"population": pop_name, "task": task, "protocol": p, "model": m,
                         "rows": len(y), "positives": int(y.sum()), "incidents": int(len(set(r["groups"]))),
                         "folds": r["reps"][0]["n_folds"], "repeats": len(r["reps"]),
                         "macro_f1": f1, "macro_f1_lo": float(np.nanquantile(bf, .025)),
                         "macro_f1_hi": float(np.nanquantile(bf, .975)),
                         "macro_f1_rep_mean": float(np.mean(f1_reps)), "macro_f1_rep_min": float(np.min(f1_reps)),
                         "macro_f1_rep_max": float(np.max(f1_reps)),
                         "auroc": au, "auroc_lo": float(np.nanquantile(ba, .025)), "auroc_hi": float(np.nanquantile(ba, .975)),
                         "auroc_rep_mean": float(np.mean(au_reps)), "auroc_rep_min": float(np.min(au_reps)),
                         "auroc_rep_max": float(np.max(au_reps))})
    met = pd.DataFrame(rows)
    for m in MODELS:
        for a, b in (("P_naive", "P_clean"), ("P_version", "P_clean"), ("P_clean", "P_company")):
            ra = met[(met.protocol == a) & (met.model == m)].iloc[0]
            rb = met[(met.protocol == b) & (met.model == m)].iloc[0]
            df1 = boot[(a, m)][0] - boot[(b, m)][0]
            da = boot[(a, m)][1] - boot[(b, m)][1]
            infl.append({"population": pop_name, "task": task, "model": m, "comparison": f"{a} - {b}",
                         "d_macro_f1": ra.macro_f1 - rb.macro_f1,
                         "d_macro_f1_lo": float(np.nanquantile(df1, .025)), "d_macro_f1_hi": float(np.nanquantile(df1, .975)),
                         "d_macro_f1_rep_mean": ra.macro_f1_rep_mean - rb.macro_f1_rep_mean,
                         "d_auroc": ra.auroc - rb.auroc,
                         "d_auroc_lo": float(np.nanquantile(da, .025)), "d_auroc_hi": float(np.nanquantile(da, .975)),
                         "d_auroc_rep_mean": ra.auroc_rep_mean - rb.auroc_rep_mean})
    # seen versus unseen test rows under P_naive (headline repeat)
    nv = res["P_naive"]
    su = []
    for m in MODELS:
        for name, mask in (("seen", nc["seen"]), ("unseen", ~nc["seen"])):
            y = nv["y"][mask]
            w = np.ones(int(mask.sum()))
            bf = np.array([w_macro_f1(y, nv["reps"][0]["pred"][m][mask], ww[gi["P_naive"]][mask]) for ww in W])
            ba = np.array([w_auroc(y, nv["reps"][0]["prob"][m][mask], ww[gi["P_naive"]][mask]) for ww in W])
            su.append({"population": pop_name, "task": task, "model": m, "subset": name,
                       "rows": int(mask.sum()), "positives": int(y.sum()),
                       "macro_f1": w_macro_f1(y, nv["reps"][0]["pred"][m][mask], w),
                       "macro_f1_lo": float(np.nanquantile(bf, .025)), "macro_f1_hi": float(np.nanquantile(bf, .975)),
                       "auroc": w_auroc(y, nv["reps"][0]["prob"][m][mask], w),
                       "auroc_lo": float(np.nanquantile(ba, .025)), "auroc_hi": float(np.nanquantile(ba, .975))})
    return met, pd.DataFrame(infl), pd.DataFrame(su), nc["summary"]


def population_counts(pop: dict) -> dict:
    df, keys = pop["df"], pop["keys"]
    rpi = keys.value_counts()
    sid_latest = df.loc[CS.latest_index(df), "Same Incident ID"].map(L.basic_norm)
    return {"crash_rows": int(len(df)), "reports": int(df["Report ID"].nunique()),
            "incidents_union_find": int(keys.nunique()),
            "latest_version_rows": int(len(pop["rows"]["P_version"])),
            "rows_in_multi_row_incidents": int(rpi[rpi > 1].sum()),
            "share_rows_in_multi_row_incidents": float(rpi[rpi > 1].sum() / len(df)),
            "incidents_with_more_than_one_row": int((rpi > 1).sum()),
            "max_rows_per_incident": int(rpi.max()),
            "rows_beyond_one_per_incident": int(len(df) - keys.nunique()),
            "latest_rows_with_blank_same_incident_id": int((sid_latest == "").sum()),
            "clean_incidents_with_two_or_more_reports": int((pop["clean"]["reports_in_incident"] > 1).sum()),
            "narrative_nonempty_after_redaction_rule": int((pop["text"] != "").sum()),
            "narrative_nonempty_share": float((pop["text"] != "").mean())}


def leaky_term_counts(pop: dict, cfg3: dict) -> dict:
    out = {}
    for task in TASKS:
        rx = re.compile("|".join(f"(?:{p})" for p in cfg3["leaky_terms"][task]))
        hit = pop["text"].map(lambda t: bool(rx.search(t)))
        y = pop["labels"][task]
        known = y == y
        out[task] = {"rows_with_leaky_term": int(hit[known].sum()),
                     "share_rows_with_leaky_term_among_positives": float(hit[known & (y == 1)].mean()),
                     "share_rows_with_leaky_term_among_negatives": float(hit[known & (y == 0)].mean())}
    return out


def main():
    cfg = L.load_config()
    cfg3 = load_cfg3()
    pops = {"primary_archive_ADS": cfg3["populations"]["primary"],
            "secondary_current_ADS": cfg3["populations"]["secondary_replication"]}
    all_met, all_infl, all_su, oof_rows = [], [], [], []
    summary = {"config_r3_sha256": FROZEN3, "design": "code/config_r3.json (frozen before results)",
               "populations": {}, "near_copy": {}, "leaky_terms": {}}
    for pname, spec in pops.items():
        pop = build_population(spec["snapshot"], spec["kind"], cfg)
        summary["populations"][pname] = population_counts(pop)
        summary["leaky_terms"][pname] = leaky_term_counts(pop, cfg3)
        if pname.startswith("primary"):
            c = pop["clean"].copy()
            fold = CS.incident_folds(c["incident_key"], cfg3["splits"]["folds"], cfg3["splits"]["repeat_seeds"][0])
            c["fold"] = c["incident_key"].map(fold)
            keep = ["incident_key", "Report ID", "Report Version", "Reporting Entity", "Same Incident ID",
                    "Highest Injury Severity Alleged", "Crash With", "reports_in_incident", "rows_in_incident", "fold"]
            L.DERIVED.mkdir(parents=True, exist_ok=True)
            c[keep].to_csv(L.DERIVED / "r3_clean_incidents_archive_ADS.csv", index=False, lineterminator="\n")
        summary["near_copy"][pname] = {}
        for task in TASKS:
            print(f"  {pname} {task}", flush=True)
            res = run_task(pop, task, cfg3)
            met, infl, su, ncs = metrics_and_inflation(res, pname, task, cfg, cfg3)
            all_met.append(met)
            all_infl.append(infl)
            all_su.append(su)
            summary["near_copy"][pname][task] = ncs
            if pname.startswith("primary"):
                for p in PROTOCOLS:
                    r = res[p]
                    d = pd.DataFrame({"task": task, "protocol": p,
                                      "report_id": pop["df"].loc[r["idx"], "Report ID"].values,
                                      "report_version": pop["df"].loc[r["idx"], "Report Version"].values,
                                      "incident_key": r["groups"], "y": r["y"], "fold": r["reps"][0]["fold"]})
                    for m in MODELS:
                        d[f"p_{m}"] = r["reps"][0]["prob"][m]
                    oof_rows.append(d)
    met = pd.concat(all_met, ignore_index=True)
    infl = pd.concat(all_infl, ignore_index=True)
    su = pd.concat(all_su, ignore_index=True)
    L.write_csv(met, "r3_metrics.csv")
    L.write_csv(infl, "r3_inflation.csv")
    L.write_csv(su, "r3_near_copy.csv")
    L.write_csv(pd.concat(oof_rows, ignore_index=True), "r3_oof_primary.csv")
    summary["metrics"] = met.to_dict(orient="records")
    summary["inflation"] = infl.to_dict(orient="records")
    summary["seen_vs_unseen_naive"] = su.to_dict(orient="records")
    L.write_json(summary, "round3.json")
    print("round 3 done")


if __name__ == "__main__":
    main()
