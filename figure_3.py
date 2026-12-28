"""Draw the source-family spatial-gain figure from its saved numerical inputs.

Usage: python -B figure_3.py --output figure_3.pdf
Reads figure_3_data.json next to this script. Requires NumPy and Matplotlib.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FAMILY_LABELS = ("Point", "Line", "Arc", "Coherent\nline", "Coherent\narc", "Blade\nmixture")
ORIGIN_LABELS = ("Conv.-trained CNN", "PC-trained CNN", "Deterministic")
ORIGIN_COLORS = ("#0072B2", "#D55E00", "#009E73")
METADATA = {k: None for k in ("Title", "Author", "Subject", "Keywords", "Creator", "Producer", "CreationDate", "ModDate")}
RC = {"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
      "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.7,
      "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}


def draw(data: dict, output: Path) -> None:
    families, origins, values = data["families"], data["origins"], data["values"]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9))
        width, x = 0.26, np.arange(len(families))
        for ax, key, ci_key, ylabel in ((axes[0], "shape_mean", "shape_ci95", "Shape error reduction (%)"),
                                        (axes[1], "iou_mean_pp", "iou_ci95_pp", "IoU gain (pp)")):
            for k, (origin, label, color) in enumerate(zip(origins, ORIGIN_LABELS, ORIGIN_COLORS)):
                means = np.array([values[origin][f][key] for f in families])
                lo = np.array([values[origin][f][ci_key][0] for f in families])
                hi = np.array([values[origin][f][ci_key][1] for f in families])
                ax.bar(x + (k - 1) * width, means, width, color=color, label=label, linewidth=0)
                ax.errorbar(x + (k - 1) * width, means, yerr=[means - lo, hi - means], fmt="none",
                            ecolor="black", elinewidth=0.6, capsize=1.6, capthick=0.6)
            ax.axhline(0, color="black", linewidth=0.6)
            ax.set_xticks(x)
            ax.set_xticklabels(FAMILY_LABELS)
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", color="#dddddd", linewidth=0.5)
            ax.set_axisbelow(True)
        axes[0].set_title("(a) Shape-L1, PC relative to Conventional")
        axes[1].set_title("(b) IoU, PC minus Conventional")
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, frameon=False, loc="lower center", ncol=3, handlelength=1.2,
                   bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(w_pad=1.2, rect=(0, 0.07, 1, 1))
        fig.savefig(output, metadata=METADATA, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    draw(json.loads((here / "figure_3_data.json").read_text(encoding="utf-8")), args.output)
    print(args.output)
