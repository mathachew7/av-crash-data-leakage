"""Round 3 figure: performance under four evaluation protocols (archive ADS). Reads results/r3_metrics.csv only.

Usage: python fig_r3.py   (writes results/figures/ and latex/figures/fig3_protocols.pdf)
"""
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import sgo_lib as L  # noqa: E402

FIG = L.RESULTS / "figures"
LATEX = L.ROOT / "latex" / "figures"
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False})
META = {"CreationDate": None, "Creator": None, "Producer": None}
PROTOCOLS = [("P_naive", "P-naive", "#D62728", "o"),
             ("P_version", "P-version", "#F58518", "s"),
             ("P_clean", "P-clean", "#1F77B4", "D"),
             ("P_company", "P-company", "#555555", "^")]
MODELS = [("lr", "LR"), ("rf", "RF"), ("hgb", "GB"), ("text", "Text")]
PANELS = [("any_injury", "macro_f1", "Any injury: macro-F1"), ("any_injury", "auroc", "Any injury: AUROC"),
          ("vulnerable_road_user", "macro_f1", "Vuln. road user: macro-F1"),
          ("vulnerable_road_user", "auroc", "Vuln. road user: AUROC")]


def main():
    m = pd.read_csv(L.RESULTS / "r3_metrics.csv")
    m = m[m["population"] == "primary_archive_ADS"]
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.05), sharey=True)
    off = [-0.27, -0.09, 0.09, 0.27]
    for ax, (task, metric, title) in zip(axes, PANELS):
        for (prot, label, color, marker), dx in zip(PROTOCOLS, off):
            for x, (model, _) in enumerate(MODELS):
                r = m[(m["task"] == task) & (m["protocol"] == prot) & (m["model"] == model)].iloc[0]
                v, lo, hi = r[metric], r[metric + "_lo"], r[metric + "_hi"]
                ax.errorbar(x + dx, v, yerr=[[v - lo], [hi - v]], fmt=marker, color=color, ms=3.6, lw=0.9,
                            capsize=1.6, label=label if x == 0 else None)
        for x in range(1, len(MODELS)):
            ax.axvline(x - 0.5, color="#DDDDDD", lw=0.6)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([lab for _, lab in MODELS])
        ax.set_xlim(-0.5, len(MODELS) - 0.5)
        ax.set_ylim(0.45, 1.0)
        ax.set_title(title, fontsize=8)
        ax.grid(axis="y", color="#EEEEEE", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Score")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8, handletextpad=0.3,
               columnspacing=2.5, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.065, right=0.995, top=0.9, bottom=0.25, wspace=0.08)
    FIG.mkdir(parents=True, exist_ok=True)
    LATEX.mkdir(parents=True, exist_ok=True)
    out = FIG / "fig3_protocols.pdf"
    fig.savefig(out, metadata=META)
    shutil.copyfile(out, LATEX / "fig3_protocols.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
