"""P9 figures (PDF, deterministic metadata). Reads results/ only."""
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sgo_lib as L  # noqa: E402

FIG = L.RESULTS / "figures"
LATEX = L.ROOT / "latex" / "figures"
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False})
META = {"CreationDate": None, "Creator": None, "Producer": None}
CLASS_COLORS = {"fill_in": "#4C78A8", "correction": "#E45756", "retraction": "#F58518",
                "redaction_change": "#9D755D", "unknown_token_change": "#BAB0AC"}
CLASS_LABEL = {"fill_in": "fill-in", "correction": "value change", "retraction": "retraction",
               "redaction_change": "redaction", "unknown_token_change": "blank/Unknown"}
# Short row labels so that 8 pt text fits one IEEE column at print size.
SHORT = {"Highest Injury Severity Alleged": "Injury severity", "Data availability (flags)": "Data availability flags",
         "SV Precrash Speed (MPH)": "Pre-crash speed", "SV Pre-Crash Movement": "SV pre-crash movement",
         "CP Pre-Crash Movement": "CP pre-crash movement", "Source of notice (flags)": "Source-of-notice flags",
         "Subject-vehicle contact area (flags)": "SV contact flags",
         "Crash-partner contact area (flags)": "CP contact flags", "Investigating Agency": "Investigating agency",
         "Incident Date": "Incident date", "Model Year": "Model year", "Crash With": "Crash with",
         "Operating Entity": "Operating entity", "Injury class (four-level)": "Injury class",
         "Weather (flags)": "Weather flags", "Incident Time (24:00)": "Incident time",
         "Driver / Operator Type": "Driver/operator type", "Automation System Engaged?": "Automation engaged?"}


FIG1_MIN_REVISED = 4


def save(fig, name):
    """Saved at the exact figure size (3.45 in wide), so 8 pt text stays 8 pt at one-column width."""
    FIG.mkdir(parents=True, exist_ok=True)
    LATEX.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, metadata=META)
    plt.close(fig)
    shutil.copyfile(FIG / name, LATEX / name)


def fig1():
    cfg = L.load_config()
    f = pd.read_csv(L.RESULTS / "rq1_field_rates.csv")
    f = f[f.split == "all"]
    g = pd.read_csv(L.RESULTS / "rq1_group_rates.csv")
    g = g[g.split == "all"].set_index("group")
    ftype = {x["column"]: x["type"] for x in cfg["fields"]}
    fgroup = {x["column"]: x["group"] for x in cfg["fields"]}
    f["ftype"] = f.field.map(ftype).fillna("narrative")
    f["grp"] = f.field.map(fgroup).fillna("Narrative")
    rows = []
    for grp, s in f.groupby("grp"):
        n = int(g.loc[grp, "n"])
        rec = {"label": grp, "n": n, "revised": int(g.loc[grp, "revised"]),
               "lo": g.loc[grp, "wilson_lo"], "hi": g.loc[grp, "wilson_hi"]}
        if (s.ftype == "flag").all():
            rec.update({c: 0 for c in CLASS_COLORS})
            rec["correction"] = rec["revised"]
        else:
            rec.update({c: int(s[c].sum()) for c in CLASS_COLORS})
        rows.append(rec)
    d = pd.DataFrame(rows)
    # Fields revised in fewer than FIG1_MIN_REVISED reports are listed in rq1_group_rates.csv, not drawn.
    d = d[d.revised >= FIG1_MIN_REVISED].sort_values("revised", ascending=True)
    noise = pd.read_csv(L.RESULTS / "rq1_noise_floor.csv").set_index("field").loc["ANY negative-control field"]
    fig, ax = plt.subplots(figsize=(3.45, 0.55 + 0.155 * len(d)), layout="constrained")
    y = np.arange(len(d))
    left = np.zeros(len(d))
    for c, col in CLASS_COLORS.items():
        w = d[c].to_numpy() / d.n.to_numpy() * 100
        ax.barh(y, w, left=left, color=col, height=0.7, label=CLASS_LABEL[c])
        left += w
    rate = d.revised / d.n * 100
    ax.errorbar(rate, y, xerr=[rate - d.lo * 100, d.hi * 100 - rate], fmt="none", ecolor="black",
                elinewidth=0.6, capsize=1.5)
    ax.axvline(noise.rate * 100, color="grey", ls="--", lw=0.8)
    ax.text(noise.rate * 100 + 0.25, 0.3, "noise floor", fontsize=8, color="dimgrey", va="center")
    ax.set_ylim(-0.6, len(d) - 0.4)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT.get(lbl, lbl) for lbl in d.label], fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("Reports revised (%)", fontsize=8)
    ax.legend(fontsize=8, frameon=False, loc="lower right", handlelength=1.0, labelspacing=0.2,
              borderaxespad=0.1)
    save(fig, "fig1_field_revision.pdf")


def fig2():
    cfg = L.load_config()
    r = pd.read_csv(L.RESULTS / "rq2_fields.csv")
    vals = [x["column"] for x in cfg["fields"] if x["type"] == "value" and x["column"] != "Reporting Entity"]
    vals = [v for v in vals if v != "Highest Injury Severity Alleged"] + ["Injury class (four-level)"]
    d = r[r.field.isin(vals)].copy()
    d = d.sort_values("agreement_both_valued", ascending=False)
    fig, ax = plt.subplots(figsize=(3.45, 1.3 + 0.155 * len(d)), layout="constrained")
    y = np.arange(len(d))
    n = d.incidents.to_numpy()
    parts = [("agree", "#54A24B", "agree"), ("disagree", "#E45756", "disagree"),
             ("unknown_or_redacted", "#BAB0AC", "Unknown/blank/redacted")]
    left = np.zeros(len(d))
    for col, colr, lab in parts:
        w = d[col].to_numpy() / n * 100
        ax.barh(y, w, left=left, color=colr, height=0.7, label=lab)
        left += w
    ax.scatter(d.null_p95 * d.both_valued / n * 100, y, marker="|", color="black", s=30, zorder=3,
               label="permutation 95th pct. x both-valued share")
    for yi, (ac1, nb) in enumerate(zip(d.ac1, d.both_valued)):
        txt = f"AC1 {ac1:.2f}" if nb >= cfg["rq2"]["min_both_valued_to_rank"] and ac1 == ac1 else "n<50"
        ax.text(101, yi, txt.replace("AC1 ", ""), va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT.get(v, v) for v in d.field], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of co-reported incidents (%)", fontsize=8)
    fig.legend(fontsize=8, frameon=False, loc="outside lower center", ncol=1, title="right margin: AC1", title_fontsize=8)
    save(fig, "fig2_coreporter_agreement.pdf")


if __name__ == "__main__":
    fig1()
    fig2()
    print("figures written")
