"""Draw the outside-support power figure from its saved numerical inputs.

Usage: python -B figure_4.py --output figure_4.pdf
Reads figure_4_data.json next to this script. Requires NumPy and Matplotlib.
Panel (a) shows the seed-wise reduction of outside-support power with PC relative to
Conventional; panel (b) shows the diagonal/low-rank composition for the Conventional-trained CNN.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FAMILY_LABELS = ("Point", "Line", "Arc", "Coherent\nline", "Coherent\narc", "Blade\nmixture", "All\nfamilies")
ORIGIN_LABELS = ("Conv.-trained CNN", "PC-trained CNN", "Deterministic")
ORIGIN_COLORS = ("#0072B2", "#D55E00", "#009E73")
REP_COLORS = {"legacy": "#b64d36", "power_coherence": "#246bb0"}
METADATA = {k: None for k in ("Title", "Author", "Subject", "Keywords", "Creator", "Producer", "CreationDate", "ModDate")}
RC = {"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
      "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.7,
      "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}


def draw(data: dict, output: Path) -> None:
    families, origins, values = data["families"], data["origins"], data["values"]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1.55, 1.0]})
        ax = axes[0]
        width, x = 0.26, np.arange(len(families))
        for k, (origin, label, color) in enumerate(zip(origins, ORIGIN_LABELS, ORIGIN_COLORS)):
            m = np.array([values[origin][f]["reduction"]["mean"] for f in families])
            lo = np.array([values[origin][f]["reduction"]["ci95"][0] for f in families])
            hi = np.array([values[origin][f]["reduction"]["ci95"][1] for f in families])
            ax.bar(x + (k - 1) * width, m, width, color=color, label=label, linewidth=0)
            ax.errorbar(x + (k - 1) * width, m, yerr=[m - lo, hi - m], fmt="none", ecolor="black",
                        elinewidth=0.6, capsize=1.6, capthick=0.6)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.axvline(len(families) - 1.5, color="#999999", linewidth=0.5, linestyle=":")
        ax.set_xticks(x)
        ax.set_xticklabels(FAMILY_LABELS)
        ax.set_ylabel("Outside-support power\nreduction (%)")
        ax.set_title("(a) PC relative to Conventional")
        ax.set_ylim(0, 85)
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3, handlelength=1.1, columnspacing=1.2)
        ax = axes[1]
        shown = ("coherent_line", "coherent_arc", "pooled")
        shown_labels = ("Coherent\nline", "Coherent\narc", "All\nfamilies")
        origin = "legacy_trained"
        x2, w2 = np.arange(len(shown)), 0.36
        for k, (rep, name) in enumerate((("legacy", "Conventional"), ("power_coherence", "PC"))):
            diag = np.array([values[origin][f][rep]["outside_diagonal"] for f in shown])
            low = np.array([values[origin][f][rep]["outside_lowrank"] for f in shown])
            pos = x2 + (k - 0.5) * w2
            ax.bar(pos, diag, w2, color=REP_COLORS[rep], linewidth=0, label=f"{name}: diagonal")
            ax.bar(pos, low, w2, bottom=diag, color=REP_COLORS[rep], alpha=0.45, hatch="////", edgecolor="white",
                   linewidth=0, label=f"{name}: low-rank")
            for xi, d, l in zip(pos, diag, low):
                ax.text(xi, d + l + 0.8, f"{d + l:.0f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(x2)
        ax.set_xticklabels(shown_labels)
        ax.set_ylabel("Power outside support (%)")
        ax.set_title("(b) Composition, Conv.-trained CNN")
        ax.set_ylim(0, 48)
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, handlelength=1.1,
                  columnspacing=1.0, fontsize=6.5)
        fig.tight_layout(w_pad=1.0, rect=(0, 0.0, 1, 1))
        fig.savefig(output, metadata=METADATA, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    draw(json.loads((here / "figure_4_data.json").read_text(encoding="utf-8")), args.output)
    print(args.output)
