"""P5 validity gate: 100 seeded field-change records re-derived from the raw CSV by a second,
independent code path.

This file deliberately does not import sgo_lib or rq1_engine.
It reads the raw file with the standard csv module, re-implements the population filter,
the version ordering, the token normalisation and the change classes from the written
definitions in config.json, and compares the result with each sampled record.
"""
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "code" / "config.json").read_text(encoding="utf-8"))
RAW = ROOT / "data" / "raw" / "sgo" / "archive" / "SGO-2021-01_Incident_Reports_ADS.csv"
REC = ROOT / "data" / "derived" / "rq1_change_records.csv"
OUT = ROOT / "results"

REVISION = {"fill_in", "correction", "retraction", "redaction_change", "unknown_token_change"}


def squash(s):
    return " ".join((s or "").split()).lower()


def token(raw, kind, unk="", cbi=""):
    if kind == "flag":
        return "Y" if squash(raw) == "y" else "N"
    s = squash(raw)
    if squash(cbi) == "y" or any(s.startswith(m) or m in s for m in CFG["redaction_markers"]):
        return "#RED"
    if s == "" and squash(unk) == "y":
        return "#UNK"
    if s == "":
        return "#MISS"
    if s in CFG["unknown_tokens"]:
        return "#UNK"
    return s


def klass(a, b, ra, rb):
    if a == b:
        return "formatting_only" if ra != rb else "none"
    if "#RED" in (a, b):
        return "redaction_change"
    na, nb = a in ("#UNK", "#MISS"), b in ("#UNK", "#MISS")
    if na and nb:
        return "unknown_token_change"
    if na:
        return "fill_in"
    if nb:
        return "retraction"
    return "correction"


def main():
    with open(RAW, newline="", encoding="latin-1") as fh:
        rows = list(csv.DictReader(fh))
    drop = set(CFG["population"]["drop_report_types"])
    kept = [r for r in rows if r["Report Type"].strip() not in drop and r["Incident Date"].strip()]
    by_id = {}
    for r in kept:
        by_id.setdefault(r["Report ID"], []).append(r)
    for v in by_id.values():
        v.sort(key=lambda r: int(r["Report Version"]))
    fdef = {f["column"]: f for f in CFG["fields"]}

    with open(REC, newline="", encoding="utf-8") as fh:
        recs = [r for r in csv.DictReader(fh) if r["change_class"] in REVISION]
    rng = random.Random(CFG["seeds"]["validity_sample"])
    sample = rng.sample(recs, CFG["validity"]["sample_size"])
    full = [check(r, by_id, fdef) for r in recs]

    # Missed-change check: every multi-version chain and every field, recomputed independently;
    # anything the engine did not write to the change-record file counts as engine class "none".
    with open(REC, newline="", encoding="utf-8") as fh:
        engine = {(r["report_id"], r["field"]): r["change_class"] for r in csv.DictReader(fh)}
    missed = []
    n_cells = 0
    for rid, chain in sorted(by_id.items()):
        if len(chain) < 2:
            continue
        stub = {"report_id": rid, "from_version": chain[0]["Report Version"].strip(),
                "to_version": chain[-1]["Report Version"].strip()}
        for col in list(fdef) + ["Narrative"]:
            n_cells += 1
            rec = dict(stub, field=col, change_class=engine.get((rid, col), "none"),
                       raw_old=chain[0].get(col, ""), raw_new=chain[-1].get(col, ""))
            o = check(rec, by_id, fdef)
            if not o["correct"]:
                missed.append({"report_id": rid, "field": col, "engine_class": rec["change_class"],
                               "independent_class": o["independent_class"]})

    out = []
    for i, r in enumerate(sample, 1):
        o = check(r, by_id, fdef)
        out.append({**_head(i, r), **o})
    cols = ["sample_no", "report_id", "from_version", "to_version", "field", "raw_old", "raw_new",
            "recorded_class", "independent_old", "independent_new", "independent_class", "correct", "problems"]
    with open(OUT / "validity_100.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        for o in out:
            w.writerow({c: o.get(c, "") for c in cols})
    correct = sum(o["correct"] for o in out)
    res = {"sampled": len(out), "correct": correct, "threshold": CFG["validity"]["min_correct"],
           "pass": correct >= CFG["validity"]["min_correct"], "population_records": len(recs),
           "seed": CFG["seeds"]["validity_sample"],
           "all_cells_recomputed": {
               "report_field_cells": n_cells, "class_disagreements": len(missed),
               "revision_status_disagreements": sum((m["engine_class"] in REVISION) != (m["independent_class"] in REVISION)
                                                    for m in missed),
               "note": "the engine does not keep raw narrative strings, so it labels a narrative that differs only in "
                       "whitespace or case as 'none' where this path says 'formatting_only'; neither counts as a revision",
               "details": [m for m in missed
                           if (m["engine_class"] in REVISION) != (m["independent_class"] in REVISION)]},
           "full_population_agreement": {"records": len(full), "agree": sum(o["correct"] for o in full),
                                         "disagreements": [{"report_id": r["report_id"], "field": r["field"],
                                                            "recorded_class": r["change_class"],
                                                            "problems": o["problems"]}
                                                           for r, o in zip(recs, full) if not o["correct"]]},
           "method": "independent re-derivation from the raw CSV with the standard csv module; "
                     "no code shared with the diff engine"}
    with open(OUT / "validity_100.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(res)
    if not res["pass"]:
        raise SystemExit("validity gate failed: fix, re-run P4, draw a new sample")


def check(r, by_id, fdef):
    chain = by_id.get(r["report_id"], [])
    if len(chain) < 2:
        return {"independent_class": "", "correct": False, "problems": "report not multi-version in raw"}
    problems = []
    first, last = chain[0], chain[-1]
    if str(first["Report Version"]).strip() != r["from_version"] or str(last["Report Version"]).strip() != r["to_version"]:
        problems.append("first/last version mismatch")
    col = r["field"]
    if col == "Narrative":
        nc = CFG["narrative"]
        ra, rb = first[nc["column"]], last[nc["column"]]
        ta = token(ra, "value", "", first.get(nc["cbi_flag"], ""))
        tb = token(rb, "value", "", last.get(nc["cbi_flag"], ""))
    else:
        f = fdef[col]
        ra, rb = first.get(col, ""), last.get(col, "")
        if ra != r["raw_old"] or rb != r["raw_new"]:
            problems.append("raw value mismatch")
        ua, ub = first.get(f["unknown_flag"] or "", ""), last.get(f["unknown_flag"] or "", "")
        ca, cb = first.get(f["cbi_flag"] or "", ""), last.get(f["cbi_flag"] or "", "")
        ta, tb = token(ra, f["type"], ua, ca), token(rb, f["type"], ub, cb)
    k = klass(ta, tb, ra, rb)
    if k != r["change_class"]:
        problems.append(f"class mismatch ({k})")
    return {"independent_old": ta, "independent_new": tb, "independent_class": k,
            "correct": not problems, "problems": "; ".join(problems)}


def _head(i, r):
    return {"sample_no": i, "report_id": r["report_id"], "from_version": r["from_version"],
            "to_version": r["to_version"], "field": r["field"],
            "raw_old": r["raw_old"] if r["field"] != "Narrative" else "(narrative)",
            "raw_new": r["raw_new"] if r["field"] != "Narrative" else "(narrative)",
            "recorded_class": r["change_class"]}


if __name__ == "__main__":
    main()
