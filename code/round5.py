"""Round 5 (fix round for the third strict review, BLIND_REVIEW_R3 Majors 1, 3, 4, 5, 6 and minors).

Design frozen in config_r5.json (SHA-256 in CONFIG_R5_SHA256.txt) before any round 5 model was trained;
the public-pipeline reproduction protocol is frozen in config_r5_public.json (CONFIG_R5_PUBLIC_SHA256.txt)
before it ran. Both hashes are checked here. Models, features, labels, folds and seeds come unchanged
from config_r3.json through round3.py and round4.py.

  Major 3  across-seed spread of every Table II entry (seed sets S_split and S_joint) and a joint
           bootstrap over incidents and seeds for every estimand.
  Major 4  one-sided bootstrap p-values with 5,000 draws, Holm within families of 16 tests.
  Major 5  the archive ADAS file as a second population: duplicate audit, leakage estimand, company hold-out.
  Major 6  regularized trees (rf min_samples_leaf 5 and 20, hgb max_depth 2).
  Major 1  reproduction of a public SGO pipeline that splits reports at random.
  minors   leakage share from unrounded values, per-company detail, AUPRC, figure values.

Outputs (never overwrites an earlier round's file): results/round5.json and results/r5_*.csv.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))  # clean_split.py lives in src/
import clean_split as CS  # noqa: E402
import round3 as R3
import round4 as R4
import sgo_lib as L

CFG5_PATH = L.CODE / "config_r5.json"
CFG5P_PATH = L.CODE / "config_r5_public.json"
FROZEN5 = open(L.CODE / "CONFIG_R5_SHA256.txt").read().split()[0]
FROZEN5P = open(L.CODE / "CONFIG_R5_PUBLIC_SHA256.txt").read().split()[0]
MODELS = ["lr", "rf", "hgb", "text"]
SEEDED = ["rf", "hgb"]
REG = ["rf_leaf5", "rf_leaf20", "hgb_depth2"]
TASKS = R3.TASKS
METRICS = ("macro_f1", "auroc")
B = 5000
B_AUPRC = 1000
N_JOBS = 8
ENTRIES = ["P_naive@all", "P_naive@clean", "P_grouped_all@all", "P_grouped_all@clean", "P_clean", "P_company"]
ESTIMANDS = {"leakage": ("P_naive@clean", "P_grouped_all@clean"),
             "naive_on_clean_vs_clean": ("P_naive@clean", "P_clean"),
             "training_composition": ("P_grouped_all@clean", "P_clean"),
             "test_composition": ("P_naive@all", "P_naive@clean"),
             "reported_naive_vs_clean": ("P_naive@all", "P_clean"),
             "company_drop": ("P_clean", "P_company")}


def _check(path, frozen, name):
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != frozen:
        raise SystemExit(f"{name} differs from its frozen SHA-256")
    return json.loads(path.read_text())


# ---------------------------------------------------------------- statistics (unit-tested)

def one_sided_p(d: np.ndarray) -> float:
    """p = (1 + #{d <= 0}) / (n + 1) over non-missing draws; H1: estimand > 0."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    return float((1 + np.sum(d <= 0)) / (len(d) + 1))


def boot_weights(n_keys: int, draws: int, seed: int) -> np.ndarray:
    """Same construction as round 4 Boot (the first 1,000 rows equal round 4's draws)."""
    rng = np.random.default_rng(seed)
    return np.array([np.bincount(rng.integers(0, n_keys, n_keys), minlength=n_keys).astype(np.float32)
                     for _ in range(draws)])


def _group_matrix(s: np.ndarray):
    u, inv = np.unique(s, return_inverse=True)
    G = sparse.csr_matrix((np.ones(len(s)), (np.arange(len(s)), inv)), shape=(len(s), len(u)))
    return G


def vec_metrics(y, prob, pred, Wr: np.ndarray, want_ap: bool = False) -> dict:
    """Weighted macro-F1, AUROC (ties count one half) and average precision for each weight row of Wr."""
    Wr = np.asarray(Wr, float)
    y1 = (y == 1).astype(float)
    y0 = 1.0 - y1
    p1 = (pred == 1).astype(float)
    p0 = 1.0 - p1
    tp, fp, fn, tn = Wr @ (y1 * p1), Wr @ (y0 * p1), Wr @ (y1 * p0), Wr @ (y0 * p0)
    with np.errstate(invalid="ignore", divide="ignore"):
        f_pos = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f_neg = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
    out = {"macro_f1": 0.5 * (f_pos + f_neg)}
    G = _group_matrix(prob)
    wp = np.asarray((sparse.csr_matrix(Wr * y1) @ G).todense())
    wn = np.asarray((sparse.csr_matrix(Wr * y0) @ G).todense())
    P, N = wp.sum(1), wn.sum(1)
    below = np.cumsum(wn, 1) - wn
    with np.errstate(invalid="ignore", divide="ignore"):
        out["auroc"] = np.where((P > 0) & (N > 0), (wp * (below + 0.5 * wn)).sum(1) / (P * N), np.nan)
        if want_ap:
            tpc = np.cumsum(wp[:, ::-1], 1)
            fpc = np.cumsum(wn[:, ::-1], 1)
            prec = np.where(tpc + fpc > 0, tpc / (tpc + fpc), 0.0)
            rec = tpc / P[:, None]
            drec = np.diff(np.concatenate([np.zeros((len(P), 1)), rec], 1), axis=1)
            out["auprc"] = np.where(P > 0, (drec * prec).sum(1), np.nan)
    return out


def draw_metrics(y, prob, pred, gi, W, chunk: int = 1000, ap_draws: int = 0) -> dict:
    """Metric value for every bootstrap draw (rows of W are incident weights; gi maps rows to incidents)."""
    res = {"macro_f1": [], "auroc": []}
    aps = []
    for s in range(0, len(W), chunk):
        Wr = W[s:s + chunk][:, gi]
        want = s < ap_draws
        m = vec_metrics(y, prob, pred, Wr, want_ap=want)
        res["macro_f1"].append(m["macro_f1"])
        res["auroc"].append(m["auroc"])
        if want:
            aps.append(m["auprc"][: max(0, min(chunk, ap_draws - s))])
    out = {k: np.concatenate(v) for k, v in res.items()}
    if ap_draws:
        out["auprc"] = np.concatenate(aps)
    return out


def point_metrics(y, prob, pred) -> dict:
    m = vec_metrics(y, prob, pred, np.ones((1, len(y))), want_ap=True)
    return {k: float(v[0]) for k, v in m.items()}


def ci(a) -> list:
    a = np.asarray(a, float)
    return [float(np.nanquantile(a, .025)), float(np.nanquantile(a, .975))]


def spread(vals) -> dict:
    v = np.asarray(vals, float)
    return {"n": int(len(v)), "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "min": float(np.min(v)), "max": float(np.max(v))}


def mc_weighted(y, pred, Wr: np.ndarray, classes) -> dict:
    """Weighted accuracy, support-weighted F1 and macro F1 (multi-class) per weight row."""
    Wr = np.asarray(Wr, float)
    tot = Wr.sum(1)
    acc = (Wr @ (y == pred).astype(float)) / tot
    f1s, sup = [], []
    for c in classes:
        yc, pc = (y == c).astype(float), (pred == c).astype(float)
        tp, fp, fn = Wr @ (yc * pc), Wr @ ((1 - yc) * pc), Wr @ (yc * (1 - pc))
        with np.errstate(invalid="ignore", divide="ignore"):
            f1s.append(np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0))
        sup.append(Wr @ yc)
    F, S = np.array(f1s), np.array(sup)
    present = S > 0
    macro = np.where(present, F, 0).sum(0) / present.sum(0)
    weighted = (F * S).sum(0) / S.sum(0)
    return {"accuracy": acc, "weighted_f1": weighted, "macro_f1": macro}


# ---------------------------------------------------------------- fitting

def make_model5(name: str, cols, seed: int):
    base = {"rf_leaf5": "rf", "rf_leaf20": "rf", "hgb_depth2": "hgb"}.get(name, name)
    mdl = R3.make_model(base, cols, seed)
    if base == "rf":
        mdl.set_params(m__n_jobs=1)
    if name == "rf_leaf5":
        mdl.set_params(m__min_samples_leaf=5)
    elif name == "rf_leaf20":
        mdl.set_params(m__min_samples_leaf=20)
    elif name == "hgb_depth2":
        mdl.set_params(m__max_depth=2)
    return mdl


def _fit5(m, Xtr, ytr, Xte, ttr, tte, cfg3, seed):
    if m == "text":
        return R3.fit_predict_text(cfg3, ttr, ytr, tte, seed)
    mdl = make_model5(m, Xtr.columns, seed)
    mdl.fit(Xtr, ytr)
    return mdl.predict_proba(Xte)[:, 1]


def run_specs5(specs: list[dict], cfg3: dict) -> None:
    """Each spec: idx, y, X, T, splits (per rep), models, model_seeds (per rep). Fills spec['reps']."""
    jobs, where = [], []
    for si, s in enumerate(specs):
        for r, splits in enumerate(s["splits"]):
            for k, (tr, te) in enumerate(splits):
                for m in s["models"]:
                    jobs.append(delayed(_fit5)(m, s["X"].iloc[tr], s["y"][tr], s["X"].iloc[te], s["T"][tr], s["T"][te],
                                               cfg3, s["model_seeds"][r]))
                    where.append((si, r, k, m, te))
    out = Parallel(n_jobs=N_JOBS, backend="loky")(jobs)
    for s in specs:
        s["reps"] = [{"prob": {m: np.full(len(s["idx"]), np.nan) for m in s["models"]},
                      "fold": np.full(len(s["idx"]), -1)} for _ in s["splits"]]
    for (si, r, k, m, te), p in zip(where, out):
        specs[si]["reps"][r]["prob"][m][te] = p
        specs[si]["reps"][r]["fold"][te] = k
    thr = cfg3["decision_threshold"]
    for s in specs:
        for rr in s["reps"]:
            rr["prob"] = {m: np.round(v, 10) for m, v in rr["prob"].items()}
            rr["pred"] = {m: (v >= thr).astype(int) for m, v in rr["prob"].items()}


def joint_seeds(cfg3) -> list[int]:
    base = cfg3["splits"]["model_seed"]
    return [base + r for r in range(len(cfg3["splits"]["repeat_seeds"]))]


def build_specs(pop, task, cfg3):
    """S_split specs (round 4 design, all models) plus extra fits for S_joint and the regularized trees."""
    y_all, known, X_all = R4.task_frames(pop, task, cfg3)
    naive_idx = pop["df"].index[known.to_numpy()]
    clean_idx = pd.Index([i for i in pop["clean"].index if known.loc[i]])
    base_seed = cfg3["splits"]["model_seed"]
    js = joint_seeds(cfg3)
    S = {}
    for proto, rows, kind in (("P_naive", naive_idx, "row"), ("P_grouped_all", naive_idx, "group"),
                              ("P_clean", clean_idx, "group"), ("P_company", clean_idx, "company")):
        sp = R4.make_spec(proto, rows, pop, task, cfg3, X_all, y_all, kind, MODELS)
        sp["model_seeds"] = [base_seed] * len(sp["splits"])
        S[("split", proto)] = sp
        jt = dict(sp)
        if kind == "company":
            jt["splits"] = [sp["splits"][0]] * (len(js) - 1)
        else:
            jt["splits"] = sp["splits"][1:]
        jt["models"] = SEEDED
        jt["model_seeds"] = js[1:]
        S[("joint_extra", proto)] = jt
        if kind != "company":
            rg = dict(sp)
            rg["models"] = REG
            rg["model_seeds"] = [base_seed] * len(sp["splits"])
            S[("reg", proto)] = rg
    run_specs5(list(S.values()), cfg3)
    return S, naive_idx, clean_idx


def joint_reps(S, proto):
    """S_joint reps: rep 0 = S_split rep 0; reps 1..4: rf/hgb from the joint fits, lr/text from the same split."""
    sp, jt = S[("split", proto)], S[("joint_extra", proto)]
    reps = [sp["reps"][0]]
    for r in range(len(jt["reps"])):
        src = sp["reps"][r + 1] if proto != "P_company" else sp["reps"][0]
        prob = {m: (jt["reps"][r]["prob"][m] if m in SEEDED else src["prob"][m]) for m in MODELS}
        pred = {m: (jt["reps"][r]["pred"][m] if m in SEEDED else src["pred"][m]) for m in MODELS}
        reps.append({"prob": prob, "pred": pred, "fold": src["fold"]})
    return reps


def entry_rows(S, entry, seedset, naive_idx, clean_idx):
    proto, at = (entry.split("@") + [None])[:2]
    rows = {"all": naive_idx, "clean": clean_idx, None: clean_idx}[at]
    spec = S[("split", proto)] if seedset != "reg" else S[("reg", proto)]
    reps = spec["reps"] if seedset in ("split", "reg") else joint_reps(S, proto)
    pos = np.searchsorted(spec["idx"].to_numpy(), rows.to_numpy())
    assert (spec["idx"].to_numpy()[pos] == rows.to_numpy()).all()
    return spec, reps, pos


# ---------------------------------------------------------------- per population and task

def analyse(S, naive_idx, clean_idx, pop, pname, task, W, R_joint):
    keys_task = sorted(set(pop["keys"].loc[naive_idx]))
    kpos = {k: i for i, k in enumerate(keys_task)}
    met_rows, est_rows, reg_rows = [], [], []
    draws = {}   # (seedset, entry, model, rep) -> metric draws
    pts = {}     # (seedset, entry, model) -> per-rep point metrics
    for seedset in ("split", "joint"):
        for entry in ENTRIES:
            spec, reps, pos = entry_rows(S, entry, seedset, naive_idx, clean_idx)
            y = spec["y"][pos]
            gi = np.array([kpos[g] for g in spec["groups"][pos]])
            for m in MODELS:
                pr = [point_metrics(y, rr["prob"][m][pos], rr["pred"][m][pos]) for rr in reps]
                pts[(seedset, entry, m)] = pr
                nrep = len(reps) if seedset == "joint" else len(reps)
                for r in range(nrep):
                    if seedset == "split" and r > 0:
                        continue
                    if seedset == "joint" and entry not in ENTRIES:
                        continue
                    want_ap = B_AUPRC if (seedset == "split" and r == 0) else 0
                    if seedset == "joint" and r == 0:
                        draws[(seedset, entry, m, 0)] = draws[("split", entry, m, 0)]
                        continue
                    draws[(seedset, entry, m, r)] = draw_metrics(y, reps[r]["prob"][m][pos], reps[r]["pred"][m][pos],
                                                                 gi, W, ap_draws=want_ap)
                if seedset == "split":
                    d0 = draws[(seedset, entry, m, 0)]
                    row = {"population": pname, "task": task, "entry": entry, "model": m, "rows": int(len(y)),
                           "positives": int(y.sum()), "prevalence": float(y.mean()), "reps_split": len(reps)}
                    for k in ("macro_f1", "auroc", "auprc"):
                        row[k] = pr[0][k]
                        row[f"{k}_lo"], row[f"{k}_hi"] = ci(d0[k])
                    for k in ("macro_f1", "auroc", "auprc"):
                        sp_ = spread([p[k] for p in pr])
                        row.update({f"{k}_split_{a}": b for a, b in sp_.items() if a != "n"})
                    met_rows.append(row)
    # joint spread columns
    for row in met_rows:
        pj = pts[("joint", row["entry"], row["model"])]
        for k in ("macro_f1", "auroc", "auprc"):
            sp_ = spread([p[k] for p in pj])
            row.update({f"{k}_joint_{a}": b for a, b in sp_.items() if a != "n"})
        row["reps_joint"] = len(pj)
    # estimands
    for e, (a, b) in ESTIMANDS.items():
        for m in MODELS:
            for met in METRICS:
                row = {"population": pname, "task": task, "estimand": e, "a": a, "b": b, "model": m, "metric": met}
                pa, pb = pts[("split", a, m)], pts[("split", b, m)]
                row["value"] = pa[0][met] - pb[0][met]
                na, nb = len(pa), len(pb)
                if na == nb:
                    row.update({f"split_{k}": v for k, v in spread([pa[r][met] - pb[r][met] for r in range(na)]).items()})
                else:  # P_company has one split rep: pair every rep of the other protocol with it
                    row.update({f"split_{k}": v for k, v in spread([pa[min(r, na - 1)][met] - pb[min(r, nb - 1)][met]
                                                                     for r in range(max(na, nb))]).items()})
                ja, jb = pts[("joint", a, m)], pts[("joint", b, m)]
                row.update({f"joint_{k}": v for k, v in spread([ja[r][met] - jb[r][met] for r in range(len(ja))]).items()})
                # incident bootstrap only (rep 0), 5,000 draws, one-sided
                d_inc = draws[("split", a, m, 0)][met] - draws[("split", b, m, 0)][met]
                row["inc_lo"], row["inc_hi"] = ci(d_inc)
                row["p_inc_one_sided"] = one_sided_p(d_inc)
                row["sd_inc"] = float(np.nanstd(d_inc, ddof=1))
                # round 4 construction on the first 1,000 draws (two-sided, floor 1/1,000)
                row["p_r4_two_sided_1000"] = R4.boot_p(d_inc[:1000])
                # joint bootstrap: draw b uses incident weights b and rep indices R_joint[b]
                Ja = np.stack([draws[("joint", a, m, r)][met] for r in range(len(ja))])
                Jb = np.stack([draws[("joint", b, m, r)][met] for r in range(len(jb))])
                idx = np.arange(B)
                d_j = Ja[R_joint[:, 0], idx] - Jb[R_joint[:, 1], idx]
                row["joint_lo"], row["joint_hi"] = ci(d_j)
                row["p_joint_one_sided"] = one_sided_p(d_j)
                est_rows.append(row)
    # AUPRC leakage (rep 0, first 1,000 draws)
    for m in MODELS:
        a, b = ESTIMANDS["leakage"]
        d = draws[("split", a, m, 0)]["auprc"] - draws[("split", b, m, 0)]["auprc"]
        est_rows.append({"population": pname, "task": task, "estimand": "leakage", "a": a, "b": b, "model": m,
                         "metric": "auprc", "value": pts[("split", a, m)][0]["auprc"] - pts[("split", b, m)][0]["auprc"],
                         "inc_lo": ci(d)[0], "inc_hi": ci(d)[1], "p_inc_one_sided": one_sided_p(d),
                         "note": "AUPRC: first 1,000 draws; not part of the Holm families"})
    # regularized trees (Major 6), S_split
    for m in REG + ["rf", "hgb"]:
        pr_e, dr_e = {}, {}
        for entry in ("P_naive@all", "P_naive@clean", "P_grouped_all@clean", "P_clean"):
            ss = "reg" if m in REG else "split"
            spec, reps, pos = entry_rows(S, entry, ss, naive_idx, clean_idx)
            y = spec["y"][pos]
            gi = np.array([kpos[g] for g in spec["groups"][pos]])
            pr_e[entry] = [point_metrics(y, rr["prob"][m][pos], rr["pred"][m][pos]) for rr in reps]
            dr_e[entry] = (draws[("split", entry, m, 0)] if m not in REG else
                           draw_metrics(y, reps[0]["prob"][m][pos], reps[0]["pred"][m][pos], gi, W))
        for met in METRICS:
            row = {"population": pname, "task": task, "model": m, "metric": met,
                   "regularized": m in REG}
            for entry in pr_e:
                row[entry] = pr_e[entry][0][met]
                row[entry + "_split_mean"] = float(np.mean([p[met] for p in pr_e[entry]]))
            for e in ("leakage", "reported_naive_vs_clean"):
                a, b = ESTIMANDS[e]
                d = dr_e[a][met] - dr_e[b][met]
                row[e] = pr_e[a][0][met] - pr_e[b][0][met]
                row[e + "_split_mean"] = float(np.mean([pr_e[a][r][met] - pr_e[b][r][met] for r in range(len(pr_e[a]))]))
                row[e + "_lo"], row[e + "_hi"] = ci(d)
                row[e + "_p_one_sided"] = one_sided_p(d)
            row["leakage_share_of_reported"] = row["leakage"] / row["reported_naive_vs_clean"] \
                if row["reported_naive_vs_clean"] != 0 else None
            reg_rows.append(row)
    return met_rows, est_rows, reg_rows


def holm_families(est: pd.DataFrame, pcol: str, family_cols, out_col: str, mask=None) -> list:
    est[out_col] = np.nan
    summ = []
    sub_all = est if mask is None else est[mask]
    for keys, g in sub_all.groupby(family_cols, sort=True):
        adj = R4.holm(g[pcol].tolist())
        est.loc[g.index, out_col] = adj
        summ.append({**dict(zip(family_cols, keys if isinstance(keys, tuple) else (keys,))), "p_column": pcol,
                     "tests": len(g), "significant_raw_05": int((g[pcol] < .05).sum()),
                     "significant_holm_05": int(sum(x < .05 for x in adj)),
                     "smallest_attainable_raw_p": (1 / 1000) if pcol.startswith("p_r4") else 1 / (B + 1)})
    return summ


# ---------------------------------------------------------------- per-company detail (minor 6)

def company_detail(S, pop, pname, task) -> tuple[list, dict]:
    sp = S[("split", "P_company")]
    comp, y, rr = sp["company"], sp["y"], sp["reps"][0]
    vc = pd.Series(comp).value_counts()
    largest = vc.index[0]
    rows = []
    for c in sorted(set(comp)):
        if c == largest:
            continue
        mask = comp == c
        npos, nneg = int(y[mask].sum()), int((1 - y[mask]).sum())
        for m in MODELS:
            pm = point_metrics(y[mask], rr["prob"][m][mask], rr["pred"][m][mask]) if (npos and nneg) else {}
            rows.append({"population": pname, "task": task, "company": c, "model": m,
                         "own_fold": bool(vc[c] >= 20), "incidents": int(mask.sum()), "positives": npos,
                         "negatives": nneg, "macro_f1": R3.w_macro_f1(y[mask], rr["pred"][m][mask], np.ones(int(mask.sum()))),
                         "auroc": pm.get("auroc", np.nan), "small": bool(npos < 10 or nneg < 10)})
    d = pd.DataFrame(rows)
    summ = {"largest_company": largest, "others": int((comp != largest).sum()),
            "companies_other": int(len(vc) - 1), "by_model": {}}
    keep = comp != largest
    for m in MODELS:
        big = d[(d.model == m) & (~d.small)]
        summ["by_model"][m] = {"pooled_auroc_others": point_metrics(y[keep], rr["prob"][m][keep], rr["pred"][m][keep])["auroc"],
                               "mean_per_company_auroc_10_10": float(big["auroc"].mean()) if len(big) else None,
                               "companies_10_10": int(len(big)),
                               "per_company_auroc_10_10": dict(zip(big["company"], big["auroc"].round(6)))}
    return rows, summ


# ---------------------------------------------------------------- duplicate audit (Major 5)

def dup_audit(pop, S, task) -> dict:
    sp = S[("split", "P_naive")]
    rr = sp["reps"][0]
    res = {"P_naive": {"reps": [{"fold": rr["fold"]}], "groups": sp["groups"],
                       "X_hash": pd.util.hash_pandas_object(sp["X"], index=False).to_numpy(), "text": sp["T"]}}
    nc = R3.near_copy(res)["summary"]
    df, keys = pop["df"], pop["keys"]
    vpr = df.groupby("Report ID").size()
    last = df.loc[CS.latest_index(df)]
    rpi = last.groupby(keys.loc[last.index]).size()
    return {"near_copy": nc,
            "versions_per_report": {"reports": int(len(vpr)), "with_2plus_versions": int((vpr > 1).sum()),
                                    "share_2plus": float((vpr > 1).mean()), "max": int(vpr.max())},
            "reports_per_incident": {"incidents": int(len(rpi)), "with_2plus_reports": int((rpi > 1).sum()),
                                     "share_2plus": float((rpi > 1).mean()), "max": int(rpi.max())}}


# ---------------------------------------------------------------- public pipeline reproduction (Major 1)

_CONTACT = {"Rear Left": "Back", "Rear": "Back", "Rear Right": "Back", "Left": "Nearside", "Top": "Top",
            "Front": "Front", "Front Right": "Front", "Front Left": "Front", "Right": "Offside", "Bottom": "Bottom"}
_WEATHER = ["Clear", "Snow", "Cloudy", "Fog/Smoke", "Rain", "Severe Wind", "Other", "Other Text"]
_SVCA = ["Rear Left", "Left", "Front Left", "Rear", "Top", "Front", "Rear Right", "Right", "Front Right", "Bottom"]
PUB_FEATURES = ["Make", "Model", "Model Year", "ADS Equipped?", "Automation System Engaged?", "Incident Date",
                "Incident Time (24:00)", "City", "State", "Roadway Type", "Roadway Surface", "Posted Speed Limit (MPH)",
                "Lighting", "Crash With", "SV Pre-Crash Movement", "Weather", "SV Contact Area", "Country"]
PUB_NUMERIC = ["Model Year", "Posted Speed Limit (MPH)"]


def combine_flags(row_vals: dict, prefix: str, names: list) -> str:
    return ", ".join(n for n in names if str(row_vals.get(f"{prefix} - {n}", "")).strip().upper() == "Y")


def remap_contact(cell: str) -> str:
    if not cell:
        return cell
    return ", ".join(sorted({_CONTACT.get(v.strip(), v.strip()) for v in cell.split(",")}))


def unknown_to_missing(v: str) -> str:
    v = "" if v is None else str(v)
    return "" if "unknown" in v.lower() else v


def latest_by_idxmax(df: pd.DataFrame) -> pd.DataFrame:
    """Highest numeric Report Version per Report ID, first occurrence on ties (pandas idxmax)."""
    v = pd.to_numeric(df["Report Version"], errors="coerce").fillna(-1)
    idx = v.groupby(df["Report ID"]).idxmax()
    return df.loc[sorted(idx.values)]


def encode_like_pipeline(F: pd.DataFrame) -> pd.DataFrame:
    from sklearn.preprocessing import OrdinalEncoder
    X = F.copy()
    for c in PUB_NUMERIC:
        X[c] = pd.to_numeric(X[c].replace("", np.nan), errors="coerce").fillna(-1.0)
    cats = [c for c in X.columns if c not in PUB_NUMERIC]
    for c in cats:
        X[c] = X[c].replace("", "missing")
    high = [c for c in cats if X[c].nunique() > 20]
    low = [c for c in cats if c not in high]
    for c in high:
        X[c] = X[c].map(X[c].value_counts()).astype(float)
    if low:
        X[low] = OrdinalEncoder().fit_transform(X[low])
    return X


def public_frame(cfg) -> dict:
    ad = CS.read_sgo(L.raw_path("archive", "ADAS"))
    ds = CS.read_sgo(L.raw_path("archive", "ADS"))
    cat = pd.concat([ad, ds], ignore_index=True)
    rows = latest_by_idxmax(cat).copy()
    # incident key from all crash rows of both files (round 3 rule), per Report ID
    crash = pd.concat([CS.crash_rows(ad), CS.crash_rows(ds)], ignore_index=True)
    k = CS.incident_keys(crash)
    key_by_rid = dict(zip(crash["Report ID"].str.strip(), k))
    rows["incident_key"] = [key_by_rid.get(r.strip(), "I:" + r.strip()) for r in rows["Report ID"]]
    rows["Weather"] = [combine_flags(r, "Weather", _WEATHER) for r in rows.to_dict("records")]
    rows["SV Contact Area"] = [remap_contact(combine_flags(r, "SV Contact Area", _SVCA)) for r in rows.to_dict("records")]
    rows["Country"] = "US"
    for c in PUB_FEATURES + ["Highest Injury Severity Alleged"]:
        rows[c] = rows[c].map(unknown_to_missing).str.strip()
    mi = rows["Incident Date"].map(R4.month_index)
    rows = rows[mi == mi].copy()
    rows["Incident Date"] = rows["Incident Date"].map(lambda v: str(int(R4.month_index(v))))
    lab = rows["Highest Injury Severity Alleged"]
    rows = rows[lab != ""]
    vc = rows["Highest Injury Severity Alleged"].value_counts()
    rows = rows[rows["Highest Injury Severity Alleged"].isin(vc[vc >= 10].index)].copy()
    rows["_is_op"] = [CS.is_operator(a, b) for a, b in zip(rows["Reporting Entity"], rows["Operating Entity"])]
    rows["_ent"] = rows["Reporting Entity"].str.strip()
    order = rows.sort_values(["incident_key", "_is_op", "_ent", "Report ID"], ascending=[True, False, True, True])
    clean_ix = order.groupby("incident_key", sort=True).head(1).index
    rows["_clean"] = rows.index.isin(clean_ix)
    return {"rows": rows, "classes_dropped": vc[vc < 10].to_dict(), "class_counts": vc[vc >= 10].to_dict(),
            "rows_concat": int(len(cat)), "rows_latest": int(len(latest_by_idxmax(cat)))}


def _pub_fit(Xtr, ytr, Xte, seed=42):
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=1, min_samples_split=2,
                               max_depth=None, random_state=seed, n_jobs=1)
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def _holdout(kind, y, groups, s):
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split
    ix = np.arange(len(y))
    if kind == "random":
        trv, te = train_test_split(ix, test_size=0.2, stratify=y, random_state=s)
        tr, _ = train_test_split(trv, test_size=0.1 / 0.8, stratify=y[trv], random_state=s)
    else:
        trv, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(ix, y, groups))
        a, _ = next(StratifiedGroupKFold(8, shuffle=True, random_state=s).split(trv, y[trv], groups[trv]))
        tr = trv[a]
    return np.sort(tr), np.sort(te)


def public_reproduction(cfg5p, cfg) -> dict:
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    pf = public_frame(cfg)
    rows = pf["rows"]
    seeds = cfg5p["protocols"]["seeds"]
    classes = sorted(rows["Highest Injury Severity Alleged"].unique())
    cmap = {c: i for i, c in enumerate(classes)}
    out = {"rows_concatenated": pf["rows_concat"], "rows_latest_version": pf["rows_latest"],
           "rows_used": int(len(rows)), "clean_rows": int(rows["_clean"].sum()),
           "incidents": int(rows["incident_key"].nunique()), "classes": pf["class_counts"],
           "classes_dropped_lt10": pf["classes_dropped"],
           "rows_in_multi_row_incidents": int(rows["incident_key"].map(rows["incident_key"].value_counts()).gt(1).sum())}
    sets = {"all": rows, "clean": rows[rows["_clean"]]}
    data = {}
    for nm, R in sets.items():
        X = encode_like_pipeline(R[PUB_FEATURES]).reset_index(drop=True)
        y = R["Highest Injury Severity Alleged"].map(cmap).to_numpy()
        g = R["incident_key"].to_numpy()
        data[nm] = (X, y, g, R.index.to_numpy())
    jobs, where = [], []
    for proto, (nm, kind) in {"A_own_split": ("all", "random"), "B_grouped_split": ("all", "group"),
                              "C_clean": ("clean", "random")}.items():
        X, y, g, _ = data[nm]
        for s in seeds:
            tr, te = _holdout(kind, y, g, s)
            jobs.append(delayed(_pub_fit)(X.iloc[tr], y[tr], X.iloc[te]))
            where.append(("holdout", proto, s, tr, te))
    X, y, g, ridx = data["all"]
    for s in seeds:
        for nm, spl in (("cv_row", StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)),
                        ("cv_group", StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, g))):
            for tr, te in spl:
                jobs.append(delayed(_pub_fit)(X.iloc[tr], y[tr], X.iloc[te]))
                where.append(("cv", nm, s, tr, te))
    preds = Parallel(n_jobs=N_JOBS, backend="loky")(jobs)
    ones = lambda n: np.ones((1, n))  # noqa: E731
    hold = []
    oof = {}
    keys_all = sorted(set(g))
    kpos = {k: i for i, k in enumerate(keys_all)}
    W = boot_weights(len(keys_all), B, cfg["seeds"]["bootstrap"])
    for (kind, proto, s, tr, te), p in zip(where, preds):
        if kind == "holdout":
            nm = "clean" if proto == "C_clean" else "all"
            Xh, yh, gh, _ = data[nm]
            mt = mc_weighted(yh[te], p, ones(len(te)), range(len(classes)))
            seen = np.isin(gh[te], gh[tr])
            r = {"protocol": proto, "seed": s, "train_rows": int(len(tr)), "test_rows": int(len(te)),
                 "test_rows_with_same_incident_in_train": int(seen.sum()), "share_seen": float(seen.mean()),
                 **{k: float(v[0]) for k, v in mt.items()}}
            if s == seeds[0]:
                gi = np.array([kpos[k] for k in gh[te]])
                bd = mc_weighted(yh[te], p, W[:, gi], range(len(classes)))
                for k, v in bd.items():
                    r[k + "_lo"], r[k + "_hi"] = ci(v)
            hold.append(r)
        else:
            oof.setdefault((proto, s), np.full(len(y), -1))[te] = p
    clean_mask = rows["_clean"].to_numpy()
    gi_all = np.array([kpos[k] for k in g])
    cv = []
    for s in seeds:
        for at, mask in (("all", np.ones(len(y), bool)), ("clean", clean_mask)):
            r = {"seed": s, "rows_at": at, "rows": int(mask.sum())}
            dd = {}
            for nm in ("cv_row", "cv_group"):
                pm = mc_weighted(y[mask], oof[(nm, s)][mask], ones(int(mask.sum())), range(len(classes)))
                for k, v in pm.items():
                    r[f"{nm}_{k}"] = float(v[0])
                if s == seeds[0]:
                    dd[nm] = mc_weighted(y[mask], oof[(nm, s)][mask], W[:, gi_all[mask]], range(len(classes)))
            for k in ("accuracy", "weighted_f1", "macro_f1"):
                r[f"leak_{k}"] = r[f"cv_row_{k}"] - r[f"cv_group_{k}"]
                if s == seeds[0]:
                    d = dd["cv_row"][k] - dd["cv_group"][k]
                    r[f"leak_{k}_lo"], r[f"leak_{k}_hi"] = ci(d)
                    r[f"leak_{k}_p_one_sided"] = one_sided_p(d)
            cv.append(r)
    hd = pd.DataFrame(hold)
    cvd = pd.DataFrame(cv)
    summ = {}
    for proto, g_ in hd.groupby("protocol"):
        summ[proto] = {k: spread(g_[k]) for k in ("accuracy", "weighted_f1", "macro_f1", "share_seen")}
    out["holdout_spread"] = summ
    out["cv_leakage_spread"] = {at: {k: spread(g_[f"leak_{k}"]) for k in ("accuracy", "weighted_f1", "macro_f1")}
                                for at, g_ in cvd.groupby("rows_at")}
    out["published_rf_test_accuracy_context_only"] = 0.7993
    return out, hd, cvd


# ---------------------------------------------------------------- main

def check_reproduction(met: pd.DataFrame) -> dict:
    r4 = pd.read_csv(L.RESULTS / "r4_metrics.csv")
    r4 = r4[(r4.variant == "A0_full") & (r4.population == "primary_archive_ADS")]
    worst, n = 0.0, 0
    for _, q in r4.iterrows():
        e = q["protocol_at"]
        r = met[(met.population == "primary_archive_ADS") & (met.task == q["task"]) & (met.entry == e)
                & (met.model == q["model"])]
        if not len(r):
            continue
        r = r.iloc[0]
        tol = 1e-4 if q["model"] == "rf" else 1e-6
        for k, k5 in (("macro_f1", "macro_f1"), ("auroc", "auroc"), ("macro_f1_rep_mean", "macro_f1_split_mean"),
                      ("auroc_rep_mean", "auroc_split_mean")):
            dev = abs(float(q[k]) - float(r[k5]))
            worst = max(worst, dev)
            n += 1
            if dev > tol:
                raise SystemExit(f"reproduction check failed: {q['task']} {e} {q['model']} {k} {dev}")
    return {"compared_values": n, "max_abs_deviation": worst, "passed": True}


def main():
    cfg = L.load_config()
    cfg3 = R3.load_cfg3()
    cfg5 = _check(CFG5_PATH, FROZEN5, "config_r5.json")
    cfg5p = _check(CFG5P_PATH, FROZEN5P, "config_r5_public.json")
    pops = {"primary_archive_ADS": cfg5["populations"]["primary"],
            "second_archive_ADAS": cfg5["populations"]["second_population"]}
    R_joint = np.random.default_rng(8).integers(0, len(cfg3["splits"]["repeat_seeds"]), size=(B, 2))
    summary = {"config_r5_sha256": FROZEN5, "config_r5_public_sha256": FROZEN5P,
               "design": "code/config_r5.json and code/config_r5_public.json (frozen before results)",
               "bootstrap": {"draws": B, "seed": cfg["seeds"]["bootstrap"], "joint_rep_seed": 8,
                             "p_value": "one-sided, (1 + #{d <= 0}) / (B + 1); smallest attainable 1/5001"},
               "duplicate_audit": {}, "company_detail": {}, "populations": {}}
    all_met, all_est, all_reg, all_cd = [], [], [], []
    for pname, spec in pops.items():
        pop = R3.build_population(spec["snapshot"], spec["kind"], cfg)
        summary["populations"][pname] = R3.population_counts(pop)
        for task in TASKS:
            print(f"  {pname} {task}", flush=True)
            S, naive_idx, clean_idx = build_specs(pop, task, cfg3)
            keys_task = sorted(set(pop["keys"].loc[naive_idx]))
            W = boot_weights(len(keys_task), B, cfg["seeds"]["bootstrap"])
            met, est, reg = analyse(S, naive_idx, clean_idx, pop, pname, task, W, R_joint)
            all_met += met
            all_est += est
            all_reg += reg
            summary["duplicate_audit"].setdefault(pname, {})[task] = dup_audit(pop, S, task)
            n_groups = len(S[("split", "P_company")]["splits"][0])
            cd, cs = company_detail(S, pop, pname, task)
            cs["held_out_groups"] = n_groups
            all_cd += cd
            summary["company_detail"].setdefault(pname, {})[task] = cs
            del S, W
    met = pd.DataFrame(all_met)
    summary["reproduction_check"] = check_reproduction(met)
    est = pd.DataFrame(all_est)
    core = est["metric"].isin(METRICS)
    fams = []
    fams += holm_families(est, "p_inc_one_sided", ["population", "estimand"], "p_inc_holm", core)
    fams += holm_families(est, "p_joint_one_sided", ["population", "estimand"], "p_joint_holm", core)
    fams += holm_families(est, "p_r4_two_sided_1000", ["population", "estimand"], "p_r4_holm", core)
    summary["multiplicity"] = fams
    lk = est[core & (est.estimand == "leakage")]
    summary["leakage_tests"] = {
        p: {"tests": int(len(g)), "holm_sig_incident_5000": int((g.p_inc_holm < .05).sum()),
            "holm_sig_joint_5000": int((g.p_joint_holm < .05).sum()),
            "holm_sig_round4_construction": int((g.p_r4_holm < .05).sum()),
            "lose_significance_under_joint": g[(g.p_inc_holm < .05) & (g.p_joint_holm >= .05)][["task", "model", "metric"]].to_dict(orient="records")}
        for p, g in lk.groupby("population")}
    # minor 2: leakage share from unrounded values
    share = []
    for (p, t, m, mt), g in est[core].groupby(["population", "task", "model", "metric"]):
        lv = g[g.estimand == "leakage"].iloc[0]
        rp = g[g.estimand == "reported_naive_vs_clean"].iloc[0]
        excl = rp["inc_lo"] > 0 or rp["inc_hi"] < 0
        share.append({"population": p, "task": t, "model": m, "metric": mt, "leakage": lv["value"],
                      "reported": rp["value"], "share_rep0": (lv["value"] / rp["value"]) if excl else None,
                      "share_split_mean": (lv["split_mean"] / rp["split_mean"]) if excl else None,
                      "reported_interval_excludes_0": bool(excl)})
    summary["leakage_share"] = share
    # Major 6 Holm (12 tests per population and estimand)
    reg = pd.DataFrame(all_reg)
    regfam = []
    for e in ("leakage", "reported_naive_vs_clean"):
        reg[e + "_p_holm"] = np.nan
        for p, g in reg[reg.regularized].groupby("population"):
            adj = R4.holm(g[e + "_p_one_sided"].tolist())
            reg.loc[g.index, e + "_p_holm"] = adj
            regfam.append({"population": p, "estimand": e, "tests": len(g), "significant_holm_05": int(sum(x < .05 for x in adj))})
    summary["regularized_multiplicity"] = regfam
    # figure values (minor 4)
    fig = met[met.entry.isin(["P_naive@all", "P_grouped_all@all", "P_clean", "P_company"])][
        ["population", "task", "entry", "model", "rows", "macro_f1", "macro_f1_lo", "macro_f1_hi", "macro_f1_split_mean",
         "auroc", "auroc_lo", "auroc_hi", "auroc_split_mean", "auprc", "auprc_lo", "auprc_hi"]]
    # public pipeline (Major 1)
    print("  public pipeline reproduction", flush=True)
    pub, hd, cvd = public_reproduction(cfg5p, cfg)
    summary["public_pipeline"] = pub
    L.write_csv(met, "r5_metrics.csv")
    L.write_csv(est, "r5_estimands.csv")
    L.write_csv(reg, "r5_regularized.csv")
    L.write_csv(pd.DataFrame(all_cd), "r5_company_detail.csv")
    L.write_csv(fig, "r5_figure_protocols.csv")
    L.write_csv(hd, "r5_public_holdout.csv")
    L.write_csv(cvd, "r5_public_crossfit.csv")
    summary["metrics"] = met.to_dict(orient="records")
    summary["estimands"] = est.to_dict(orient="records")
    summary["regularized"] = reg.to_dict(orient="records")
    L.write_json(summary, "round5.json")
    print("round 5 done")


if __name__ == "__main__":
    main()
