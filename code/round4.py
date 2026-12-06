"""Round 4 (fix round for the second strict review, BLIND_REVIEW_R2 M2-M5 and m2-m5).

Design frozen in config_r4.json before any round 4 model was trained or any component inspected;
its SHA-256 is in CONFIG_R4_SHA256.txt and is checked here. Models, features, labels, folds and
seeds come unchanged from config_r3.json through round3.py.

  M2  leakage on a common test set: P_naive and P_grouped_all (all rows, incident-grouped folds)
      scored only on the P_clean rows, against P_clean.
  M3  entity ablation (A1 without Reporting/Operating Entity, A2 also without Make).
  M4  incident key validation: rule check of every component with 3+ rows (written verdicts for
      flagged components are read from results/r4_key_verdicts.csv), missed near-duplicates across
      keys, P_clean rerun with the misses merged, residual identical vectors under P_clean.
  M5  P_company detail: groups, sizes, per-company scores, pooled score without the largest company.
  minor  power of the current-file replication, Holm adjustment, materiality thresholds, counts.

Outputs (never overwrites an earlier round's file): results/round4.json and results/r4_*.csv.
"""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))  # clean_split.py lives in src/
import clean_split as CS  # noqa: E402
import round3 as R3
import sgo_lib as L

CFG4_PATH = L.CODE / "config_r4.json"
FROZEN4 = open(L.CODE / "CONFIG_R4_SHA256.txt").read().split()[0]
VERDICTS = L.RESULTS / "r4_key_verdicts.csv"
PAIR_VERDICTS = L.RESULTS / "r4_missed_pair_verdicts.csv"
MODELS = ["lr", "rf", "hgb", "text"]
STRUCT = ["lr", "rf", "hgb"]
TASKS = R3.TASKS
METRICS = ("macro_f1", "auroc")
VARIANTS = {"A0_full": [], "A1_no_entity": ["Reporting Entity", "Operating Entity"],
            "A2_no_entity_no_make": ["Reporting Entity", "Operating Entity", "Make"]}
N_JOBS = 8


def load_cfg4() -> dict:
    sha = hashlib.sha256(CFG4_PATH.read_bytes()).hexdigest()
    if sha != FROZEN4:
        raise SystemExit("config_r4.json differs from its frozen SHA-256")
    return json.loads(CFG4_PATH.read_text())


# ---------------------------------------------------------------- small helpers (unit-tested)

_MON = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
                                     "nov", "dec"])}


def month_index(v: str) -> float:
    """'JUN-2025' or 'JUN-25' -> months since year 0; unknown -> nan."""
    n = L.basic_norm(v)
    m = re.fullmatch(r"([a-z]{3})-(\d{2}|\d{4})", n)
    if not m or m.group(1) not in _MON:
        return np.nan
    y = int(m.group(2))
    y = y + 2000 if y < 100 else y
    return float(y * 12 + _MON[m.group(1)])


def minutes(v: str) -> float:
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", (v or "").strip())
    if not m:
        return np.nan
    h, mi = int(m.group(1)), int(m.group(2))
    return float(h * 60 + mi) if h < 24 and mi < 60 else np.nan


def clock_dist(a: float, b: float) -> float:
    d = abs(a - b) % 1440
    return min(d, 1440 - d)


def max_clock_spread(ts) -> float:
    t = [x for x in ts if x == x]
    if len(t) < 2:
        return 0.0
    return max(clock_dist(a, b) for i, a in enumerate(t) for b in t[i + 1:])


def known_text(v: str) -> str:
    n = L.basic_norm(v)
    if n in ("", "unknown") or n.startswith("[may contain") or n.startswith("[redacted"):
        return ""
    return n


def motor_vehicle(crash_with: str) -> bool:
    """Frozen literal rule: not starting with non-motorist, not fixed object, not other, not unknown."""
    n = L.basic_norm(crash_with)
    return not (n == "" or n.startswith("non-motorist") or "fixed object" in n or n.startswith("other")
                or n == "unknown")


def boot_p(d: np.ndarray) -> float:
    d = d[~np.isnan(d)]
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    return float(min(1.0, max(p, 1 / 1000)))


def holm(ps) -> list[float]:
    ps = np.asarray(ps, float)
    order = np.argsort(ps, kind="stable")
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj.tolist()


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(c - h), float(c + h))


def union_keys(keys: pd.Series, pairs) -> pd.Series:
    """Merge incident keys linked by (key_a, key_b) pairs; new key = smallest member key."""
    parent = {k: k for k in set(keys)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return keys.map(find)


# ---------------------------------------------------------------- fitting (parallel, deterministic)

def _fit(m: str, Xtr, ytr, Xte, ttr, tte, cfg3: dict, seed: int) -> np.ndarray:
    if m == "text":
        return R3.fit_predict_text(cfg3, ttr, ytr, tte, seed)
    mdl = R3.make_model(m, Xtr.columns, seed)
    if m == "rf":
        mdl.set_params(m__n_jobs=1)
    mdl.fit(Xtr, ytr)
    return mdl.predict_proba(Xte)[:, 1]


def run_specs(specs: list[dict], cfg3: dict) -> None:
    """Each spec: idx, y, X, T, splits (list per repeat), models. Fills spec['reps'] in place."""
    seed = cfg3["splits"]["model_seed"]
    jobs, where = [], []
    for si, s in enumerate(specs):
        for r, splits in enumerate(s["splits"]):
            for k, (tr, te) in enumerate(splits):
                for m in s["models"]:
                    jobs.append(delayed(_fit)(m, s["X"].iloc[tr], s["y"][tr], s["X"].iloc[te],
                                              s["T"][tr], s["T"][te], cfg3, seed))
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


# ---------------------------------------------------------------- populations and specs

def task_frames(pop: dict, task: str, cfg3: dict):
    y_all = pop["labels"][task]
    known = y_all == y_all
    X_all = R3.feature_frame(pop["df"], pop["norm"], cfg3, task)
    return y_all, known, X_all


def make_spec(name, idx, pop, task, cfg3, X_all, y_all, split_kind, models, keys=None, n_reps=None):
    sp = cfg3["splits"]
    idx = pd.Index(sorted(idx))
    keys = pop["keys"] if keys is None else keys
    y = y_all.loc[idx].astype(int).to_numpy()
    groups = keys.loc[idx].to_numpy()
    comp = pop["company"].loc[idx].to_numpy()
    seeds = sp["repeat_seeds"] if n_reps is None else sp["repeat_seeds"][:n_reps]
    proto = {"row": "P_naive", "group": "P_clean", "company": "P_company"}[split_kind]
    if split_kind == "company":
        seeds = seeds[:1]
    splits = [R3.protocol_splits(proto, idx, y, groups, comp, rs, sp["folds"], 20) for rs in seeds]
    return {"name": name, "idx": idx, "y": y, "groups": groups, "company": comp,
            "X": X_all.loc[idx].reset_index(drop=True), "T": pop["text"].loc[idx].to_numpy(),
            "splits": splits, "models": models}


# ---------------------------------------------------------------- metrics

class Boot:
    """Incident bootstrap weights over a fixed key set (same construction as round 3)."""

    def __init__(self, keys_sorted, cfg):
        self.pos = {k: i for i, k in enumerate(keys_sorted)}
        rng = np.random.default_rng(cfg["seeds"]["bootstrap"])
        n = len(keys_sorted)
        self.W = np.array([np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
                           for _ in range(cfg["draws"]["bootstrap"])])

    def gi(self, groups):
        return np.array([self.pos[g] for g in groups])


def score(y, prob, pred, gi, boot: Boot) -> dict:
    ones = np.ones(len(y))
    bf = np.array([R3.w_macro_f1(y, pred, w[gi]) for w in boot.W])
    ba = np.array([R3.w_auroc(y, prob, w[gi]) for w in boot.W])
    return {"macro_f1": R3.w_macro_f1(y, pred, ones), "auroc": R3.w_auroc(y, prob, ones),
            "b_macro_f1": bf, "b_auroc": ba}


def ci(a):
    return float(np.nanquantile(a, .025)), float(np.nanquantile(a, .975))


def subset(spec, rows_idx, rep=0, model="rf"):
    """Positions of rows_idx inside spec idx, and the spec's y/prob/pred/groups there."""
    pos = np.searchsorted(spec["idx"].to_numpy(), rows_idx.to_numpy())
    assert (spec["idx"].to_numpy()[pos] == rows_idx.to_numpy()).all()
    rr = spec["reps"][rep]
    return spec["y"][pos], rr["prob"][model][pos], rr["pred"][model][pos], spec["groups"][pos]


def diff_row(a: dict, b: dict) -> dict:
    out = {}
    for met in METRICS:
        d = a["b_" + met] - b["b_" + met]
        lo, hi = ci(d)
        out.update({f"d_{met}": a[met] - b[met], f"d_{met}_lo": lo, f"d_{met}_hi": hi, f"p_{met}": boot_p(d),
                    f"d_{met}_bonf_lo": float(np.nanquantile(d, .025 / 16)),
                    f"d_{met}_bonf_hi": float(np.nanquantile(d, 1 - .025 / 16)),
                    f"sd_{met}": float(np.nanstd(d, ddof=1))})
    return out


def rep_mean(spec, rows_idx, model, met):
    vals = []
    for r in range(len(spec["reps"])):
        y, p, pr, _ = subset(spec, rows_idx, r, model)
        ones = np.ones(len(y))
        vals.append(R3.w_macro_f1(y, pr, ones) if met == "macro_f1" else R3.w_auroc(y, p, ones))
    return float(np.mean(vals))


# ---------------------------------------------------------------- M4: incident key validation

def component_checks(df: pd.DataFrame, keys: pd.Series) -> pd.DataFrame:
    last = df.loc[CS.latest_index(df)]
    rows = []
    vc = keys.value_counts()
    for key in sorted(vc.index):
        n = int(vc[key])
        sub = df.loc[keys[keys == key].index]
        nrep = sub["Report ID"].nunique()
        if n < 2 or (n == 2 and nrep < 2):
            continue
        mo = [month_index(v) for v in sub["Incident Date"]]
        mo = [x for x in mo if x == x]
        t = [minutes(v) for v in sub["Incident Time (24:00)"]]
        states = {known_text(v) for v in sub["State"]} - {""}
        cities = {known_text(v) for v in sub["City"]} - {""}
        svid = {v.strip() for v in sub["Same Vehicle ID"] if v.strip()}
        lsub = last[last["Report ID"].isin(sub["Report ID"].unique())]
        motor_all = all(motor_vehicle(v) for v in lsub["Crash With"])
        c_date = (max(mo) - min(mo) <= 1) if mo else True
        c_time = max_clock_spread(t) <= 60
        c_loc = len(states) <= 1 and len(cities) <= 1
        c_veh = len(svid) <= 1 or motor_all
        failed = [nm for nm, ok in (("date", c_date), ("time", c_time), ("location", c_loc), ("vehicle", c_veh))
                  if not ok]
        rows.append({"incident_key": key, "rows": n, "reports": nrep,
                     "entities": int(sub["Reporting Entity"].map(CS.entity_key).nunique()),
                     "tier": "3plus" if n >= 3 else "2rows_2reports",
                     "months": "|".join(sorted(set(sub["Incident Date"].str.strip()))),
                     "time_spread_min": max_clock_spread(t), "states": "|".join(sorted(states)),
                     "cities": "|".join(sorted(cities)), "same_vehicle_ids": len(svid),
                     "crash_with_latest": "|".join(sorted(set(lsub["Crash With"].str.strip()))),
                     "check_date": c_date, "check_time": c_time, "check_location": c_loc, "check_vehicle": c_veh,
                     "verdict_rule": "PASS" if not failed else "FLAG", "failed": "|".join(failed)})
    return pd.DataFrame(rows)


def flagged_rows(df: pd.DataFrame, keys: pd.Series, comp: pd.DataFrame) -> pd.DataFrame:
    fl = comp.loc[comp["verdict_rule"] == "FLAG", "incident_key"]
    cols = ["Report ID", "Report Version", "Reporting Entity", "Operating Entity", "Incident Date",
            "Incident Time (24:00)", "City", "State", "Same Vehicle ID", "Make", "Model", "Crash With",
            "Highest Injury Severity Alleged", "SV Pre-Crash Movement", "CP Pre-Crash Movement"]
    out = []
    for k in fl:
        sub = df.loc[keys[keys == k].index, cols].copy()
        sub.insert(0, "incident_key", k)
        sub["narrative_start"] = df.loc[sub.index, "Narrative"].str.slice(0, 160).str.replace(r"\s+", " ", regex=True)
        out.append(sub)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["incident_key"] + cols)


def missed_pairs(df: pd.DataFrame, keys: pd.Series, norm: pd.DataFrame, cfg3: dict) -> pd.DataFrame:
    from sklearn.feature_extraction.text import TfidfVectorizer
    last_idx = CS.latest_index(df)
    last = df.loc[last_idx]
    excl = {"Reporting Entity", "Operating Entity", "Incident Date", "Incident Time (24:00)", "City", "State",
            "Model", "Highest Injury Severity Alleged"}
    fcols = [c for c in norm.columns if c not in excl]
    N = norm.loc[last_idx, fcols].to_numpy()
    known = ~np.isin(N, list(L.NONVALUES))
    cbi = last["Narrative - CBI?"] if "Narrative - CBI?" in last.columns else pd.Series([""] * len(last), index=last.index)
    txt = [R3.clean_narrative(t, c) for t, c in zip(last["Narrative"], cbi)]
    v = cfg3["text_features"]["vectorizer"]
    vec = TfidfVectorizer(lowercase=v["lowercase"], ngram_range=(1, 1), min_df=v["min_df"],
                          max_features=v["max_features"], sublinear_tf=v["sublinear_tf"], token_pattern=v["token_pattern"])
    A = vec.fit_transform(txt)
    mo = np.array([month_index(x) for x in last["Incident Date"]])
    tm = np.array([minutes(x) for x in last["Incident Time (24:00)"]])
    st = np.array([known_text(x) for x in last["State"]])
    cy = np.array([known_text(x) for x in last["City"]])
    sv = np.array([x.strip() for x in last["Same Vehicle ID"]])
    kk = keys.loc[last_idx].to_numpy()
    rid = last["Report ID"].to_numpy()
    nonempty = np.array([t != "" for t in txt])
    blocks = pd.DataFrame({"mo": mo, "st": st}).reset_index(drop=True)
    out = []
    for (m_, s_), g in blocks.groupby(["mo", "st"], sort=True):
        if s_ == "" or m_ != m_:
            continue
        ii = g.index.to_numpy()
        for a_i, a in enumerate(ii):
            for b in ii[a_i + 1:]:
                if kk[a] == kk[b]:
                    continue
                tk = tm[a] == tm[a] and tm[b] == tm[b]
                td = clock_dist(tm[a], tm[b]) if tk else np.nan
                u1 = bool(sv[a] and sv[a] == sv[b] and tk and td <= 30)
                both = known[a] & known[b]
                nf = int(both.sum())
                agree = float((N[a][both] == N[b][both]).mean()) if nf else 0.0
                cos = float(A[a].multiply(A[b]).sum()) if (nonempty[a] and nonempty[b]) else np.nan
                u2 = bool(cy[a] and cy[a] == cy[b] and tk and td <= 15 and nf >= 20 and agree >= 0.90
                          and (cos != cos or cos >= 0.50))
                if u1 or u2:
                    out.append({"report_a": rid[a], "report_b": rid[b], "key_a": kk[a], "key_b": kk[b],
                                "month": last["Incident Date"].iloc[a].strip(), "state": s_, "city_a": cy[a],
                                "city_b": cy[b], "time_a": last["Incident Time (24:00)"].iloc[a],
                                "time_b": last["Incident Time (24:00)"].iloc[b], "time_diff_min": td,
                                "same_vehicle_id": bool(sv[a] and sv[a] == sv[b]),
                                "entity_a": last["Reporting Entity"].iloc[a], "entity_b": last["Reporting Entity"].iloc[b],
                                "fields_known_both": nf, "structured_agreement": agree, "narrative_cosine": cos,
                                "rule_U1": u1, "rule_U2": u2})
    return pd.DataFrame(out, columns=["report_a", "report_b", "key_a", "key_b", "month", "state", "city_a", "city_b",
                                      "time_a", "time_b", "time_diff_min", "same_vehicle_id", "entity_a", "entity_b",
                                      "fields_known_both", "structured_agreement", "narrative_cosine", "rule_U1",
                                      "rule_U2"])


def merged_rerun(pop, key_pairs, naive_specs, cfg, cfg3) -> dict:
    """Rebuild one row per incident after merging key pairs; rerun P_clean; compare with P_naive."""
    newkeys = union_keys(pop["keys"], key_pairs)
    pop2 = dict(pop)
    pop2["keys"] = newkeys
    pop2["clean"] = CS.clean_incidents(pop["df"], newkeys)
    out = {"pairs_merged": len(key_pairs), "incidents_after_merge": int(newkeys.nunique()), "tasks": {}}
    for task in TASKS:
        y_all, known, X_all = task_frames(pop2, task, cfg3)
        clean_idx = pd.Index([i for i in pop2["clean"].index if known.loc[i]])
        sp = make_spec("P_clean_merged", clean_idx, pop2, task, cfg3, X_all, y_all, "group", MODELS)
        run_specs([sp], cfg3)
        nv = naive_specs[task]
        boot = Boot(sorted(set(newkeys.loc[nv["idx"]])), cfg)
        nv_g = newkeys.loc[nv["idx"]].to_numpy()
        res = {}
        for m in MODELS:
            a = score(nv["y"], nv["reps"][0]["prob"][m], nv["reps"][0]["pred"][m], boot.gi(nv_g), boot)
            b = score(sp["y"], sp["reps"][0]["prob"][m], sp["reps"][0]["pred"][m], boot.gi(sp["groups"]), boot)
            res[m] = {"rows": len(sp["y"]), "macro_f1": b["macro_f1"], "auroc": b["auroc"],
                      "macro_f1_ci": list(ci(b["b_macro_f1"])), "auroc_ci": list(ci(b["b_auroc"])),
                      "naive_minus_merged": {k: v for k, v in diff_row(a, b).items() if not k.startswith("sd_")}}
        out["tasks"][task] = res
    return out


def read_verdicts(comp: pd.DataFrame) -> dict:
    fl = set(comp.loc[(comp["verdict_rule"] == "FLAG") & (comp["tier"] == "3plus"), "incident_key"])
    if not VERDICTS.exists():
        return {"status": "PENDING (results/r4_key_verdicts.csv not written yet)", "flagged_3plus": len(fl)}
    v = pd.read_csv(VERDICTS, dtype=str, keep_default_na=False)
    v3 = v[v["incident_key"].isin(fl)]
    if set(v3["incident_key"]) != fl:
        return {"status": "PENDING (verdict file does not cover every flagged 3+ component)", "flagged_3plus": len(fl)}
    n3 = int((comp["tier"] == "3plus").sum())
    cnt = v3["verdict"].value_counts().to_dict()
    diff = int(cnt.get("different crashes", 0))
    lo, hi = wilson(diff, n3)
    flo, fhi = wilson(len(fl), n3)
    v2 = v[~v["incident_key"].isin(fl)]
    return {"status": "DONE", "components_checked_3plus": n3, "flagged_3plus": len(fl),
            "flag_rate_3plus": len(fl) / n3, "flag_rate_wilson": [flo, fhi], "verdict_counts_3plus": cnt,
            "over_merge_components_3plus": diff, "over_merge_rate_3plus": diff / n3, "over_merge_wilson": [lo, hi],
            "verdict_counts_2row_flagged": v2["verdict"].value_counts().to_dict(),
            "verdict_source": "results/r4_key_verdicts.csv (written after the rule ran; see r4_key_verdicts.md)"}


# ---------------------------------------------------------------- main experiment per population and task

def m2_and_m3(pop, pname, task, cfg, cfg3, variants, with_company=True):
    y_all, known, X_all = task_frames(pop, task, cfg3)
    naive_idx = pop["df"].index[known.to_numpy()]
    clean_idx = pd.Index([i for i in pop["clean"].index if known.loc[i]])
    specs = {}
    for vname, drop in variants.items():
        Xv = X_all.drop(columns=drop)
        models = MODELS if vname == "A0_full" else STRUCT
        specs[(vname, "P_naive")] = make_spec("P_naive", naive_idx, pop, task, cfg3, Xv, y_all, "row", models)
        specs[(vname, "P_grouped_all")] = make_spec("P_grouped_all", naive_idx, pop, task, cfg3, Xv, y_all, "group", models)
        specs[(vname, "P_clean")] = make_spec("P_clean", clean_idx, pop, task, cfg3, Xv, y_all, "group", models)
        if with_company:
            specs[(vname, "P_company")] = make_spec("P_company", clean_idx, pop, task, cfg3, Xv, y_all, "company", models)
    run_specs(list(specs.values()), cfg3)
    return specs, naive_idx, clean_idx, X_all, y_all


def evaluate(specs, naive_idx, clean_idx, boot, pname, task, variants):
    m2_rows, metric_rows, gap_rows = [], [], []
    for vname in variants:
        models = MODELS if vname == "A0_full" else STRUCT
        for m in models:
            sc = {}
            nv, ga, cl = specs[(vname, "P_naive")], specs[(vname, "P_grouped_all")], specs[(vname, "P_clean")]
            for lab, spec, rows in (("P_naive@all", nv, naive_idx), ("P_naive@clean", nv, clean_idx),
                                    ("P_grouped_all@all", ga, naive_idx), ("P_grouped_all@clean", ga, clean_idx),
                                    ("P_clean", cl, clean_idx)):
                y, p, pr, g = subset(spec, rows, 0, m)
                sc[lab] = score(y, p, pr, boot.gi(g), boot)
                lo_f, hi_f = ci(sc[lab]["b_macro_f1"])
                lo_a, hi_a = ci(sc[lab]["b_auroc"])
                metric_rows.append({"population": pname, "task": task, "variant": vname, "model": m, "protocol_at": lab,
                                    "rows": len(y), "positives": int(y.sum()), "macro_f1": sc[lab]["macro_f1"],
                                    "macro_f1_lo": lo_f, "macro_f1_hi": hi_f,
                                    "macro_f1_rep_mean": rep_mean(spec, rows, m, "macro_f1"),
                                    "auroc": sc[lab]["auroc"], "auroc_lo": lo_a, "auroc_hi": hi_a,
                                    "auroc_rep_mean": rep_mean(spec, rows, m, "auroc")})
            if (vname, "P_company") in specs:
                co = specs[(vname, "P_company")]
                y, p, pr, g = subset(co, clean_idx, 0, m)
                sc["P_company"] = score(y, p, pr, boot.gi(g), boot)
                lo_f, hi_f = ci(sc["P_company"]["b_macro_f1"])
                lo_a, hi_a = ci(sc["P_company"]["b_auroc"])
                metric_rows.append({"population": pname, "task": task, "variant": vname, "model": m,
                                    "protocol_at": "P_company", "rows": len(y), "positives": int(y.sum()),
                                    "macro_f1": sc["P_company"]["macro_f1"], "macro_f1_lo": lo_f, "macro_f1_hi": hi_f,
                                    "macro_f1_rep_mean": sc["P_company"]["macro_f1"],
                                    "auroc": sc["P_company"]["auroc"], "auroc_lo": lo_a, "auroc_hi": hi_a,
                                    "auroc_rep_mean": sc["P_company"]["auroc"]})
            est = {"leakage": ("P_naive@clean", "P_grouped_all@clean"),
                   "naive_on_clean_vs_clean": ("P_naive@clean", "P_clean"),
                   "training_composition": ("P_grouped_all@clean", "P_clean"),
                   "test_composition": ("P_naive@all", "P_naive@clean"),
                   "reported_naive_vs_clean": ("P_naive@all", "P_clean")}
            if "P_company" in sc:
                est["company_drop"] = ("P_clean", "P_company")
            for e, (a, b) in est.items():
                row = {"population": pname, "task": task, "variant": vname, "model": m, "estimand": e,
                       "a": a, "b": b, **diff_row(sc[a], sc[b])}
                (m2_rows if vname == "A0_full" else gap_rows).append(row)
                if vname == "A0_full":
                    gap_rows.append(dict(row))
    return m2_rows, metric_rows, gap_rows


def m5_company(spec, boot, pname, task) -> tuple[list, list, dict]:
    comp = spec["company"]
    vc = pd.Series(comp).value_counts()
    grp = np.array([c if vc[c] >= 20 else "__pooled_small__" for c in comp])
    y = spec["y"]
    rr = spec["reps"][0]
    gi = boot.gi(spec["groups"])
    groups, mets = [], []
    n = len(y)
    pooled_members = sorted(set(c for c in comp if vc[c] < 20))
    for g in sorted(set(grp)):
        mask = grp == g
        groups.append({"population": pname, "task": task, "group": g, "incidents": int(mask.sum()),
                       "share": float(mask.mean()), "positives": int(y[mask].sum()),
                       "negatives": int((1 - y[mask]).sum()),
                       "companies_in_group": int(len(set(comp[mask])))})
        if y[mask].sum() >= 10 and (1 - y[mask]).sum() >= 10:
            for m in spec["models"]:
                s = score(y[mask], rr["prob"][m][mask], rr["pred"][m][mask], gi[mask], boot)
                mets.append({"population": pname, "task": task, "group": g, "model": m, "incidents": int(mask.sum()),
                             "positives": int(y[mask].sum()), "macro_f1": s["macro_f1"],
                             "macro_f1_lo": ci(s["b_macro_f1"])[0], "macro_f1_hi": ci(s["b_macro_f1"])[1],
                             "auroc": s["auroc"], "auroc_lo": ci(s["b_auroc"])[0], "auroc_hi": ci(s["b_auroc"])[1]})
    largest = vc.index[0]
    keep = comp != largest
    for m in spec["models"]:
        s = score(y[keep], rr["prob"][m][keep], rr["pred"][m][keep], gi[keep], boot)
        mets.append({"population": pname, "task": task, "group": f"pooled_without_{largest}", "model": m,
                     "incidents": int(keep.sum()), "positives": int(y[keep].sum()), "macro_f1": s["macro_f1"],
                     "macro_f1_lo": ci(s["b_macro_f1"])[0], "macro_f1_hi": ci(s["b_macro_f1"])[1],
                     "auroc": s["auroc"], "auroc_lo": ci(s["b_auroc"])[0], "auroc_hi": ci(s["b_auroc"])[1]})
    summ = {"companies": int(len(vc)), "held_out_groups": int(len(set(grp))),
            "companies_with_own_fold": int((vc >= 20).sum()), "pooled_small_members": pooled_members,
            "largest_company": largest, "largest_share": float(vc.iloc[0] / n), "incidents": int(n),
            "largest_positives": int(y[comp == largest].sum()), "positives": int(y.sum())}
    return groups, mets, summ


def residual_vectors(spec, model_list) -> dict:
    X = spec["X"]
    h = pd.util.hash_pandas_object(X, index=False).to_numpy()
    rr = spec["reps"][0]
    fold = rr["fold"]
    y = spec["y"]
    d = pd.DataFrame({"h": h, "f": fold, "y": y})
    nf = d.groupby("h")["f"].nunique()
    hit = d["h"].map(nf).to_numpy() > 1
    same_lab = np.zeros(len(d), bool)
    for i in np.flatnonzero(hit):
        same_lab[i] = bool(((d["h"] == h[i]) & (d["f"] != fold[i]) & (d["y"] == y[i])).any())
    out = {"test_rows": int(len(d)), "rows_with_identical_vector_other_incident_in_training": int(hit.sum()),
           "share": float(hit.mean()), "of_which_same_label_in_training": int(same_lab[hit].sum()),
           "by_model": {}}
    ones = lambda k: np.ones(int(k))  # noqa: E731
    for m in model_list:
        r = {}
        for nm, mask in (("identical", hit), ("rest", ~hit)):
            yy = y[mask]
            r[nm] = {"rows": int(mask.sum()), "positives": int(yy.sum()),
                     "macro_f1": R3.w_macro_f1(yy, rr["pred"][m][mask], ones(mask.sum())),
                     "auroc": R3.w_auroc(yy, rr["prob"][m][mask], ones(mask.sum()))}
        out["by_model"][m] = r
    return out


def minor_counts(pop: dict, cfg: dict) -> dict:
    df = pop["df"]
    last = df.loc[CS.latest_index(df)]
    sid = last["Same Incident ID"].map(L.basic_norm)
    inc = np.where(sid == "", "R:" + last["Report ID"], "S:" + sid)
    d = df.sort_values(["Report ID", "_ver", "_row"])
    first = d.groupby("Report ID").head(1).set_index("Report ID")
    lastv = d.groupby("Report ID").tail(1).set_index("Report ID")
    fc = first["Highest Injury Severity Alleged"].map(lambda v: L.severity_class(v, cfg))
    lc = lastv["Highest Injury Severity Alleged"].map(lambda v: L.severity_class(v, cfg)).loc[fc.index]
    ok = fc.isin(["fatal", "injury", "none"]) & lc.isin(["fatal", "injury", "none"])
    v = pd.read_csv(L.RESULTS / "validity_100.csv", dtype=str, keep_default_na=False)
    bad = v[v["correct"] != "True"].to_dict(orient="records")
    return {"m4_counts": {"incidents_union_find_key": int(pop["keys"].nunique()),
                         "incidents_latest_same_incident_id": int(pd.Series(inc).nunique()),
                         "reports": int(df["Report ID"].nunique()),
                         "reports_with_known_first_and_latest_class": int(ok.sum()),
                         "reports_dropped_unknown_first_or_latest": int((~ok).sum()),
                         "explanation": "union-find key also links IDs that change between versions (round 3); RQ3 used the latest version's Same Incident ID; 1,846 is the round 2 label-noise population of reports, not incidents"},
            "m5_validity_nonreproduced": bad,
            "m3_thresholds": {"bands": cfg["bands"], "rq3_S2": cfg["rq3"].get("S2")}}


def power_rows(m2_rows: list, nc: dict) -> list:
    share_a = nc["primary_archive_ADS"]
    share_r = nc["secondary_current_ADS"]
    out = []
    for r in m2_rows:
        if r["population"] != "replication_current_ADS" or r["estimand"] != "reported_naive_vs_clean":
            continue
        arch = next(x for x in m2_rows if x["population"] == "primary_archive_ADS" and x["task"] == r["task"]
                    and x["model"] == r["model"] and x["estimand"] == "reported_naive_vs_clean")
        ratio = share_r[r["task"]]["share_same_incident_in_training"] / share_a[r["task"]]["share_same_incident_in_training"]
        for met in METRICS:
            exp = arch[f"d_{met}"] * ratio
            mdd = 2.80 * r[f"sd_{met}"]
            out.append({"task": r["task"], "model": r["model"], "metric": met, "archive_gap": arch[f"d_{met}"],
                        "seen_share_ratio": ratio, "expected_gap_current": exp, "observed_gap_current": r[f"d_{met}"],
                        "bootstrap_sd_current": r[f"sd_{met}"], "mdd_80pct": mdd, "powered": bool(abs(exp) >= mdd)})
    return out


def check_reproduction(metric_rows) -> dict:
    r3 = pd.read_csv(L.RESULTS / "r3_metrics.csv")
    pmap = {"primary_archive_ADS": "primary_archive_ADS", "replication_current_ADS": "secondary_current_ADS"}
    worst = 0.0
    n = 0
    for r in metric_rows:
        if r["variant"] != "A0_full" or r["protocol_at"] not in ("P_naive@all", "P_clean", "P_company"):
            continue
        proto = r["protocol_at"].split("@")[0]
        q = r3[(r3.population == pmap[r["population"]]) & (r3.task == r["task"]) & (r3.protocol == proto)
               & (r3.model == r["model"])].iloc[0]
        tol = 1e-4 if r["model"] == "rf" else 1e-6
        for met in METRICS:
            dev = abs(r[met] - q[met])
            worst = max(worst, dev)
            n += 1
            if dev > tol:
                raise SystemExit(f"reproduction check failed: {r['population']} {r['task']} {proto} {r['model']} {met} {dev}")
    return {"compared_values": n, "max_abs_deviation": worst, "passed": True}


def main():
    cfg = L.load_config()
    cfg3 = R3.load_cfg3()
    cfg4 = load_cfg4()
    pops = {"primary_archive_ADS": cfg4["populations"]["primary"],
            "replication_current_ADS": cfg4["populations"]["replication"]}
    r3j = json.loads((L.RESULTS / "round3.json").read_text())
    summary = {"config_r4_sha256": FROZEN4, "design": "code/config_r4.json (frozen before results)",
               "M5": {}, "M4": {}}
    all_m2, all_met, all_gap, all_grp, all_cm = [], [], [], [], []
    for pname, spec in pops.items():
        pop = R3.build_population(spec["snapshot"], spec["kind"], cfg)
        primary = pname.startswith("primary")
        variants = VARIANTS if primary else {"A0_full": []}
        all_keys = sorted(set(pop["keys"]))
        if primary:
            summary["minor"] = minor_counts(pop, cfg)
        for task in TASKS:
            print(f"  {pname} {task}", flush=True)
            specs, naive_idx, clean_idx, X_all, y_all = m2_and_m3(pop, pname, task, cfg, cfg3, variants)
            keys_task = sorted(set(pop["keys"].loc[naive_idx]))
            boot = Boot(keys_task, cfg)
            m2r, metr, gapr = evaluate(specs, naive_idx, clean_idx, boot, pname, task, variants)
            all_m2 += m2r
            all_met += metr
            all_gap += gapr
            g, cm, s = m5_company(specs[("A0_full", "P_company")], boot, pname, task)
            all_grp += g
            all_cm += cm
            summary["M5"].setdefault(pname, {})[task] = s
            if primary:
                summary["M4"].setdefault("residual_identical_vectors_P_clean", {})[task] = \
                    residual_vectors(specs[("A0_full", "P_clean")], MODELS)
                summary["M4"].setdefault("_naive_spec", {})[task] = specs[("A0_full", "P_naive")]
        if primary:
            comp = component_checks(pop["df"], pop["keys"])
            L.write_csv(comp, "r4_key_components.csv")
            L.write_csv(flagged_rows(pop["df"], pop["keys"], comp), "r4_key_flagged_rows.csv")
            c3 = comp[comp["tier"] == "3plus"]
            c2 = comp[comp["tier"] != "3plus"]
            summary["M4"]["over_merge_rule"] = {
                "components_3plus": int(len(c3)), "rows_in_3plus": int(c3["rows"].sum()),
                "flag_3plus": int((c3["verdict_rule"] == "FLAG").sum()),
                "failed_checks_3plus": c3.loc[c3["verdict_rule"] == "FLAG", "failed"].value_counts().to_dict(),
                "components_2rows_2reports": int(len(c2)), "flag_2rows": int((c2["verdict_rule"] == "FLAG").sum()),
                "failed_checks_2rows": c2.loc[c2["verdict_rule"] == "FLAG", "failed"].value_counts().to_dict()}
            summary["M4"]["over_merge_verdicts"] = read_verdicts(comp)
            mp = missed_pairs(pop["df"], pop["keys"], pop["norm"], cfg3)
            L.write_csv(mp, "r4_missed_pairs.csv")
            inc_inv = set(mp["key_a"]) | set(mp["key_b"])
            summary["M4"]["under_merge"] = {
                "missed_pairs": int(len(mp)), "by_rule_U1": int(mp["rule_U1"].sum()), "by_rule_U2": int(mp["rule_U2"].sum()),
                "both_rules": int((mp["rule_U1"] & mp["rule_U2"]).sum()),
                "incidents_involved": int(len(inc_inv)), "incidents": int(len(all_keys)),
                "under_merge_rate": len(inc_inv) / len(all_keys),
                "under_merge_wilson": list(wilson(len(inc_inv), len(all_keys)))}
            # P_clean rerun with the missed pairs merged (frozen: all rule pairs)
            nvs = summary["M4"]["_naive_spec"]
            summary["M4"]["P_clean_merged"] = (merged_rerun(pop, list(zip(mp["key_a"], mp["key_b"])), nvs, cfg, cfg3)
                                               if len(mp) else "not run: no missed pair")
            # post-hoc sensitivity: merge only the pairs read as the same crash (r4_missed_pair_verdicts.csv)
            if PAIR_VERDICTS.exists() and len(mp):
                pv = pd.read_csv(PAIR_VERDICTS, dtype=str, keep_default_na=False)
                same = pv[pv["verdict"] == "same crash"]
                kmap = {(a, b): (ka, kb) for a, b, ka, kb in zip(mp["report_a"], mp["report_b"], mp["key_a"], mp["key_b"])}
                pairs = [kmap[(a, b)] for a, b in zip(same["report_a"], same["report_b"]) if (a, b) in kmap]
                summary["M4"]["missed_pair_reading_posthoc"] = {
                    "note": "post-hoc, not in the frozen design; verdicts written after the frozen rerun",
                    "verdict_counts": pv["verdict"].value_counts().to_dict(),
                    "covers_all_rule_pairs": bool(len(pv) == len(mp)),
                    "confirmed_pairs": len(pairs),
                    "incidents_in_confirmed_pairs": int(len({k for pr in pairs for k in pr})),
                    "confirmed_under_merge_rate": len({k for pr in pairs for k in pr}) / len(all_keys),
                    "P_clean_merged_confirmed": merged_rerun(pop, pairs, nvs, cfg, cfg3)}
            summary["M4"].pop("_naive_spec")
    repro = check_reproduction(all_met)
    summary["reproduction_check"] = repro
    # Holm within families (population x estimand), 16 tests each
    m2 = pd.DataFrame(all_m2)
    long = []
    for (p, e), g in m2.groupby(["population", "estimand"], sort=True):
        ps = list(g["p_macro_f1"]) + list(g["p_auroc"])
        adj = holm(ps)
        k = len(g)
        m2.loc[g.index, "p_macro_f1_holm"] = adj[:k]
        m2.loc[g.index, "p_auroc_holm"] = adj[k:]
        long.append({"population": p, "estimand": e, "tests": len(ps),
                     "significant_raw_05": int(sum(x < .05 for x in ps)),
                     "significant_holm_05": int(sum(x < .05 for x in adj))})
    sd_cols = [c for c in m2.columns if c.startswith("sd_")]
    L.write_csv(m2, "r4_m2_common_test.csv")
    L.write_csv(pd.DataFrame(all_met), "r4_metrics.csv")
    gap = pd.DataFrame(all_gap).drop(columns=sd_cols + [c for c in pd.DataFrame(all_gap).columns if "bonf" in c])
    L.write_csv(gap, "r4_ablation_gaps.csv")
    L.write_csv(pd.DataFrame(all_grp), "r4_company_groups.csv")
    L.write_csv(pd.DataFrame(all_cm), "r4_company_metrics.csv")
    # share of the A0 gap that remains under the ablations
    rem = []
    for (task, m, e), g in gap[gap.population == "primary_archive_ADS"].groupby(["task", "model", "estimand"]):
        a0 = g[g.variant == "A0_full"].iloc[0]
        for _, r in g[g.variant != "A0_full"].iterrows():
            for met in METRICS:
                excl0 = a0[f"d_{met}_lo"] > 0 or a0[f"d_{met}_hi"] < 0
                rem.append({"task": task, "model": m, "estimand": e, "variant": r["variant"], "metric": met,
                            "a0_gap": a0[f"d_{met}"], "variant_gap": r[f"d_{met}"],
                            "variant_gap_lo": r[f"d_{met}_lo"], "variant_gap_hi": r[f"d_{met}_hi"],
                            "share_remaining": (r[f"d_{met}"] / a0[f"d_{met}"]) if excl0 else None})
    L.write_csv(pd.DataFrame(rem), "r4_ablation_remaining.csv")
    summary["multiplicity"] = long
    summary["power_current_file"] = power_rows(all_m2, r3j["near_copy"])
    summary["m2_common_test"] = m2.drop(columns=sd_cols).to_dict(orient="records")
    summary["ablation_remaining"] = rem
    summary["company_groups"] = all_grp
    summary["company_metrics"] = all_cm
    L.write_json(summary, "round4.json")
    print("round 4 done")


if __name__ == "__main__":
    main()
