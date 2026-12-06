"""Shared functions for the SGO report-version and co-reporter audit.

Everything here is deterministic. Random draws take an explicit numpy Generator.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
RAW = ROOT / "data" / "raw" / "sgo"
DERIVED = ROOT / "data" / "derived"
RESULTS = ROOT / "results"

MONTHS = {m: i + 1 for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}

# Normalised tokens for non-values.
MISSING = "<MISSING>"
UNKNOWN = "<UNKNOWN>"
REDACTED = "<REDACTED>"
NONVALUES = (MISSING, UNKNOWN, REDACTED)


# ---------------------------------------------------------------- config / io

def load_config() -> dict:
    with open(CODE / "config.json", encoding="utf-8") as fh:
        return json.load(fh)


def config_sha256() -> str:
    return hashlib.sha256((CODE / "config.json").read_bytes()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_path(snapshot: str, kind: str) -> Path:
    return RAW / snapshot / f"SGO-2021-01_Incident_Reports_{kind}.csv"


def read_raw(snapshot: str, kind: str) -> pd.DataFrame:
    """Read one SGO CSV with every cell as a string, nothing converted to NaN."""
    df = pd.read_csv(raw_path(snapshot, kind), dtype=str, keep_default_na=False,
                     encoding="latin-1")
    df["_file"] = f"{snapshot}_{kind}"
    df["_row"] = np.arange(len(df))
    df["_ver"] = pd.to_numeric(df["Report Version"], errors="coerce").astype("Int64")
    return df


def write_csv(df: pd.DataFrame, name: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / name, index=False, lineterminator="\n", float_format="%.6f")


def write_json(obj, name: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / name, "w", encoding="utf-8") as fh:
        json.dump(_clean(obj), fh, indent=2, sort_keys=True)
        fh.write("\n")


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, 6)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ---------------------------------------------------------------- dates

def month_index(s: str) -> float:
    """'MAY-2025' -> 2025*12 + 4; anything unparsable -> nan."""
    s = (s or "").strip().upper()
    m = re.fullmatch(r"([A-Z]{3})-(\d{4})", s)
    if not m or m.group(1) not in MONTHS:
        return float("nan")
    return int(m.group(2)) * 12 + MONTHS[m.group(1)] - 1


def month_label(idx: float) -> str:
    if idx != idx:
        return ""
    idx = int(idx)
    y, m = divmod(idx, 12)
    return f"{y:04d}-{m + 1:02d}"


# ---------------------------------------------------------------- population

def crash_rows(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """C2 population filter. Returns kept rows and a count of what was dropped."""
    pop = cfg["population"]
    rt = df["Report Type"].str.strip()
    no_inc = rt.isin(pop["drop_report_types"])
    no_date = df["Incident Date"].str.strip() == ""
    drop = no_inc | no_date
    info = {
        "rows_in": int(len(df)),
        "dropped_no_incident_report_type": int(no_inc.sum()),
        "dropped_blank_incident_date": int((no_date & ~no_inc).sum()),
        "rows_out": int((~drop).sum()),
    }
    return df.loc[~drop].copy(), info


# ---------------------------------------------------------------- normalisation

_ws = re.compile(r"\s+")


def basic_norm(v: str) -> str:
    """Trim, case-fold, collapse internal whitespace."""
    return _ws.sub(" ", (v or "").strip()).casefold()


def is_redaction_text(v: str) -> bool:
    n = basic_norm(v)
    return n.startswith("[redacted") or n.startswith("[may contain") or "[xxx]" in n


def norm_value(raw: str, ftype: str, unknown_flag: str = "", cbi_flag: str = "",
               unknown_tokens=("unknown", "unknown, see narrative", "unk")) -> str:
    """Normalise one raw cell to a comparable token.

    ftype 'flag': checkbox column, 'Y' -> 'y', blank -> 'n'.
    ftype 'value': free or coded value with Unknown / redaction handling.
    """
    if ftype == "flag":
        n = basic_norm(raw)
        return "y" if n == "y" else "n"
    if basic_norm(cbi_flag) == "y" or is_redaction_text(raw):
        return REDACTED
    n = basic_norm(raw)
    if basic_norm(unknown_flag) == "y" and n in ("",) + tuple(unknown_tokens):
        return UNKNOWN
    if n == "":
        return MISSING
    if n in unknown_tokens:
        return UNKNOWN
    return n


def normalise_frame(df: pd.DataFrame, fields: list[dict]) -> pd.DataFrame:
    """Return a frame of normalised tokens, one column per configured field."""
    out = {}
    for f in fields:
        col = f["column"]
        raw = df[col] if col in df.columns else pd.Series([""] * len(df), index=df.index)
        unk = df[f["unknown_flag"]] if f.get("unknown_flag") and f["unknown_flag"] in df.columns \
            else pd.Series([""] * len(df), index=df.index)
        cbi = df[f["cbi_flag"]] if f.get("cbi_flag") and f["cbi_flag"] in df.columns \
            else pd.Series([""] * len(df), index=df.index)
        out[col] = [norm_value(r, f["type"], u, c) for r, u, c in zip(raw, unk, cbi)]
    return pd.DataFrame(out, index=df.index)


def change_class(old: str, new: str, raw_old: str = None, raw_new: str = None) -> str:
    """Classify a first-to-last (or consecutive) change of one normalised field."""
    if old == new:
        if raw_old is not None and raw_new is not None and raw_old != raw_new:
            return "formatting_only"
        return "none"
    if old == REDACTED or new == REDACTED:
        return "redaction_change"
    old_nv = old in (MISSING, UNKNOWN)
    new_nv = new in (MISSING, UNKNOWN)
    if old_nv and new_nv:
        return "unknown_token_change"
    if old_nv:
        return "fill_in"
    if new_nv:
        return "retraction"
    return "correction"


REVISION_CLASSES = ("fill_in", "correction", "retraction", "redaction_change",
                    "unknown_token_change")


# ---------------------------------------------------------------- severity

SEV_ORDER = {"none": 0, "injury": 1, "fatal": 2}


def severity_class(raw: str, cfg: dict) -> str:
    """Four-level class: fatal, injury, none, unknown."""
    n = basic_norm(raw)
    if is_redaction_text(raw):
        return "unknown"
    for cls, values in cfg["severity_map"].items():
        if n in values:
            return cls
    return "unmapped"


def severity_move(first: str, last: str) -> str:
    if first == last:
        return "same"
    fk, lk = first in SEV_ORDER, last in SEV_ORDER
    if fk and lk:
        return "escalation" if SEV_ORDER[last] > SEV_ORDER[first] else "de_escalation"
    if not fk and lk:
        return "unknown_to_known"
    if fk and not lk:
        return "known_to_unknown"
    return "same"


# ---------------------------------------------------------------- version chains

def chains(df: pd.DataFrame) -> pd.DataFrame:
    """One row per Report ID: version list, completeness, first/last row index."""
    d = df.sort_values(["Report ID", "_ver", "_row"])
    rows = []
    for rid, g in d.groupby("Report ID", sort=True):
        vers = [int(v) for v in g["_ver"].dropna()]
        n = len(g)
        complete = sorted(vers) == list(range(1, n + 1))
        rows.append({
            "report_id": rid,
            "n_versions": n,
            "max_version": max(vers) if vers else None,
            "complete": complete,
            "first_idx": g.index[0],
            "last_idx": g.index[-1],
            "idx_list": list(g.index),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def cohen_kappa(a, b) -> float:
    a = np.asarray(a, dtype=object)
    b = np.asarray(b, dtype=object)
    n = len(a)
    if n == 0:
        return float("nan")
    cats = sorted(set(a) | set(b))
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in cats)
    if pe >= 1.0:
        return float("nan")
    return (po - pe) / (1 - pe)


def gwet_ac1(a, b) -> float:
    a = np.asarray(a, dtype=object)
    b = np.asarray(b, dtype=object)
    n = len(a)
    if n == 0:
        return float("nan")
    cats = sorted(set(a) | set(b))
    q = len(cats)
    po = float(np.mean(a == b))
    if q < 2:
        return float("nan")
    pe = sum(((np.sum(a == c) + np.sum(b == c)) / (2 * n)) *
             (1 - (np.sum(a == c) + np.sum(b == c)) / (2 * n)) for c in cats) / (q - 1)
    if pe >= 1.0:
        return float("nan")
    return (po - pe) / (1 - pe)


def bootstrap_ci(stat, n: int, rng: np.random.Generator, draws: int,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap over n units; stat(idx) -> float."""
    vals = []
    for _ in range(draws):
        idx = rng.integers(0, n, n)
        v = stat(idx)
        if v == v:
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))


def sign_test_p(k: int, n: int) -> float:
    """Exact two-sided binomial sign test, p = 0.5."""
    if n == 0:
        return float("nan")
    lo = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(0, lo + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# ---------------------------------------------------------------- entities

_SUFFIX = {"llc", "inc", "incorporated", "corp", "corporation", "co", "ltd", "company"}


def entity_key(name: str) -> str:
    toks = re.sub(r"[^a-z0-9 ]", " ", basic_norm(name)).split()
    toks = [t for t in toks if t not in _SUFFIX]
    return "".join(toks)


def is_operator(reporting_entity: str, operating_entity: str) -> bool:
    r, o = entity_key(reporting_entity), entity_key(operating_entity)
    if not r or not o:
        return False
    return r == o or r.startswith(o) or o.startswith(r)
