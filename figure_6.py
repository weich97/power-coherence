"""Draw the anchored budget/optimizer/rate-sweep figure as one row of four panels.

Usage: python -B figure_6.py --output figure_6.pdf
Reads figure_6_data.json next to this script ('budget' and 'tuning' records). Requires NumPy and Matplotlib.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CONVENTIONAL, POWER_COHERENCE, ADAM, SGD = "#252525", "#0072B2", "#0072B2", "#D55E00"
METADATA = {k: None for k in ("Title", "Author", "Subject", "Keywords", "Creator", "Producer", "CreationDate", "ModDate")}
RC = {"font.family": "DejaVu Sans", "font.size": 6.6, "axes.titlesize": 7.0, "axes.labelsize": 6.6,
      "xtick.labelsize": 5.8, "ytick.labelsize": 5.8, "legend.fontsize": 5.8, "legend.frameon": False,
      "axes.linewidth": 0.6, "grid.color": "#D9D9D9", "grid.linewidth": 0.45, "lines.linewidth": 1.1,
      "lines.markersize": 3.0, "pdf.fonttype": 42}


def rows_for(budget: dict, optimizer: str) -> list:
    return [r for r in budget["fixed_update_summary"] if r["optimizer"] == optimizer]


def budget_panel(ax, rows: list, title: str) -> None:
    updates = np.asarray([r["updates"] for r in rows], dtype=float)
    ax.plot(updates, [r["legacy_objective_mean"] for r in rows], color=CONVENTIONAL, marker="o",
            markerfacecolor="white", markeredgewidth=0.8, label="Conventional")
    ax.plot(updates, [r["power_coherence_objective_mean"] for r in rows], color=POWER_COHERENCE, marker="s",
            label="Power–coherence")
    ax.set_xscale("log", base=2)
    ax.set_xticks(updates, [str(int(v)) for v in updates])
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel("Final objective")
    ax.set_title(title, loc="left", fontweight="bold", pad=3)
    ax.grid(axis="y")
    ax.spines[["top", "right"]].set_visible(False)


def reduction_panel(ax, budget: dict) -> None:
    for optimizer, color, marker, label in (("adam", ADAM, "o", "Adam"), ("sgd", SGD, "^", "SGD")):
        rows = rows_for(budget, optimizer)
        updates = np.asarray([r["updates"] for r in rows], dtype=float)
        means = 100.0 * np.asarray([r["relative_objective_reduction"]["mean"] for r in rows])
        ci = 100.0 * np.asarray([r["relative_objective_reduction"]["ci95"] for r in rows])
        ax.errorbar(updates, means, yerr=np.vstack([means - ci[:, 0], ci[:, 1] - means]), color=color,
                    marker=marker, capsize=1.6, elinewidth=0.7, label=label)
    equal = budget["equal_wall_clock_summary"]["relative_objective_reduction"]["mean"]
    ax.scatter([80], [100.0 * equal], s=26, marker="D", facecolor="white", edgecolor=ADAM, linewidth=0.9,
               zorder=4, label="Adam, equal time")
    ax.set_xscale("log", base=2)
    updates = np.asarray([20, 40, 80, 160, 320], dtype=float)
    ax.set_xticks(updates, [str(int(v)) for v in updates])
    ax.axhline(0.0, color="#4A4A4A", linewidth=0.5)
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel("Objective reduction (%)")
    ax.set_title("(c) Paired advantage", loc="left", fontweight="bold", pad=3)
    ax.set_ylim(-2, 48)
    ax.grid(axis="y")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", handlelength=1.4)


def rate_panel(ax, tuning: dict) -> None:
    candidates = np.asarray(tuning["step_size_candidates"], dtype=float)
    selected = tuning["selected_step_size"]
    for key, color, marker in (("legacy", CONVENTIONAL, "o"), ("power_coherence", POWER_COHERENCE, "s")):
        mapping = tuning["selection_summary"][key]["candidate_terminal_objective_mean"]
        values = np.asarray([mapping[f"{v:g}"] for v in candidates], dtype=float)
        ax.plot(candidates, values, color=color, marker=marker, markerfacecolor="white" if key == "legacy" else color,
                markeredgewidth=0.8)
        chosen = float(selected[key])
        ax.scatter([chosen], [float(mapping[f"{chosen:g}"])], s=46, facecolor="none", edgecolor=color, linewidth=1.0, zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(candidates, [".001", ".002", ".005", ".01", ".02", ".05", ".1", ".2"], rotation=40)
    ax.set_xlabel("Adam learning rate")
    ax.set_ylabel("Final objective")
    ax.set_title("(d) 80-update rate sweep", loc="left", fontweight="bold", pad=3)
    ax.grid(axis="y", which="both")
    ax.spines[["top", "right"]].set_visible(False)


def render(data: dict, output: Path, height: float = 1.65) -> None:
    budget, tuning = data["budget"], data["tuning"]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 4, figsize=(7.0, height))
        budget_panel(axes[0], rows_for(budget, "adam"), "(a) Adam")
        budget_panel(axes[1], rows_for(budget, "sgd"), "(b) Vanilla SGD")
        axes[0].legend(loc="upper right", handlelength=1.4)
        reduction_panel(axes[2], budget)
        rate_panel(axes[3], tuning)
        fig.subplots_adjust(left=0.07, right=0.995, bottom=0.26, top=0.88, wspace=0.5)
        fig.savefig(output, metadata=METADATA, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    render(json.loads((here / "figure_6_data.json").read_text(encoding="utf-8")), args.output)
    print(args.output)
