"""Leakage-free incident table and grouped folds for the NHTSA Standing General Order crash CSVs.

The public SGO incident-report CSVs hold every version of every report, and each company that
reports the same crash files its own report. Rows are therefore not independent crashes.
This module builds one row per crash (incident) and fold numbers that keep every row of an
incident in the same fold, so near-copies of a test crash never sit in the training data.

Depends only on numpy, pandas and scikit-learn.

Command line:
    python clean_split.py SGO-2021-01_Incident_Reports_ADS.csv [more.csv ...] \
        --out incidents.csv [--rows-out row_folds.csv] [--folds 5] [--seed 101]

  incidents.csv  one row per incident: the chosen report's latest version (all original columns)
                 plus incident_key, reports_in_incident, rows_in_incident, fold.
  row_folds.csv  every crash row of the input with its incident_key and the incident's fold, for
                 users who keep all rows but need grouped splits.

Rules:
  crash rows      drop Report Type 'No New or Updated Incident Reports' and 'Monthly - No Incident',
                  and rows with a blank Incident Date.
  incident key    connected components over Report ID and every non-blank Same Incident ID seen in
                  any version of any report (Same Incident ID can change between versions).
  latest version  highest Report Version per Report ID (ties: later file row).
  one per incident  the operator's report (Reporting Entity matches Operating Entity after removing
                  punctuation and company suffixes) first, then Reporting Entity, then Report ID.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

NO_INCIDENT_TYPES = ("No New or Updated Incident Reports", "Monthly - No Incident")
_SUFFIX = {"llc", "inc", "incorporated", "corp", "corporation", "co", "ltd", "company"}
_ws = re.compile(r"\s+")


def _norm(v: str) -> str:
    return _ws.sub(" ", (v or "").strip()).casefold()


def entity_key(name: str) -> str:
    toks = re.sub(r"[^a-z0-9 ]", " ", _norm(name)).split()
    return "".join(t for t in toks if t not in _SUFFIX)


def is_operator(reporting_entity: str, operating_entity: str) -> bool:
    r, o = entity_key(reporting_entity), entity_key(operating_entity)
    if not r or not o:
        return False
    return r == o or r.startswith(o) or o.startswith(r)


def read_sgo(path) -> pd.DataFrame:
    """Read one SGO CSV with every cell as a string."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="latin-1")
    df["_file"] = Path(path).name
    df["_row"] = np.arange(len(df))
    df["_ver"] = pd.to_numeric(df["Report Version"], errors="coerce").fillna(0).astype(int)
    return df


def crash_rows(df: pd.DataFrame) -> pd.DataFrame:
    keep = ~df["Report Type"].str.strip().isin(NO_INCIDENT_TYPES) & (df["Incident Date"].str.strip() != "")
    return df.loc[keep]


def incident_keys(df: pd.DataFrame) -> pd.Series:
    """Union-find over Report ID and non-blank Same Incident ID; key = smallest Report ID in the component."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    rids = ("R:" + df["Report ID"].str.strip()).tolist()
    sids = df["Same Incident ID"].map(_norm).tolist()
    for r, s in zip(rids, sids):
        find(r)
        if s:
            union(r, "S:" + s)
    comp: dict[str, list[str]] = {}
    for r in set(rids):
        comp.setdefault(find(r), []).append(r)
    label = {root: "I:" + min(members)[2:] for root, members in comp.items()}
    return pd.Series([label[find(r)] for r in rids], index=df.index, name="incident_key")


def latest_index(df: pd.DataFrame) -> pd.Index:
    d = df.sort_values(["Report ID", "_ver", "_row"])
    return d.groupby("Report ID", sort=True).tail(1).index


def clean_incidents(df: pd.DataFrame, keys: pd.Series | None = None) -> pd.DataFrame:
    """One row per incident (see module docstring). `df` must be crash rows from read_sgo."""
    keys = incident_keys(df) if keys is None else keys
    last = df.loc[latest_index(df)].copy()
    last["incident_key"] = keys.loc[last.index]
    last["_is_operator"] = [is_operator(r, o) for r, o in zip(last["Reporting Entity"], last["Operating Entity"])]
    last["_entity"] = last["Reporting Entity"].str.strip()
    last = last.sort_values(["incident_key", "_is_operator", "_entity", "Report ID"],
                            ascending=[True, False, True, True])
    reports = last.groupby("incident_key").size()
    rows = keys.value_counts()
    out = last.groupby("incident_key", sort=True).head(1).copy()
    out["reports_in_incident"] = out["incident_key"].map(reports).astype(int)
    out["rows_in_incident"] = out["incident_key"].map(rows).astype(int)
    return out.drop(columns=["_is_operator", "_entity"]).sort_values("incident_key")


def incident_folds(incident_keys_unique, n_folds: int = 5, seed: int = 101) -> dict:
    """Random assignment of incidents to folds of near-equal size (stratification is left to the caller)."""
    u = np.array(sorted(set(incident_keys_unique)))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(u))
    return {u[i]: int(k % n_folds) for k, i in enumerate(perm)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows-out")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=101)
    a = ap.parse_args(argv)
    df = pd.concat([crash_rows(read_sgo(p)) for p in a.csv], ignore_index=True)
    keys = incident_keys(df)
    inc = clean_incidents(df, keys)
    fold = incident_folds(inc["incident_key"], a.folds, a.seed)
    inc["fold"] = inc["incident_key"].map(fold)
    inc.drop(columns=["_row", "_ver"]).to_csv(a.out, index=False, lineterminator="\n")
    print(f"{len(df)} crash rows -> {len(inc)} incidents ({df['Report ID'].nunique()} reports) -> {a.out}")
    if a.rows_out:
        r = pd.DataFrame({"_file": df["_file"], "Report ID": df["Report ID"], "Report Version": df["Report Version"],
                          "incident_key": keys, "fold": keys.map(fold)})
        r.to_csv(a.rows_out, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
