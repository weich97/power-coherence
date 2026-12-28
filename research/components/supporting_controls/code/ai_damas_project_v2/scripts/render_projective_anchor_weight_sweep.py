#!/usr/bin/env python
"""Render the anchor-weight sweep figure from its strict compact (post-processing only).

Panel (a): seed-wise relative reductions of the common objective, CSM term, shape-L1, and
FP-pix at 80 Adam updates versus the anchor weight, with two-sided 95% Student-t intervals.
Panel (b): mean CSM-term trajectories for lambda = 0 and the published lambda = 0.05 in both
coordinate systems.  Panel (c): mean relative Frobenius displacement of the unit-trace
covariance from the common initial state at the recorded updates.  Everything is read from
the compact; nothing is recomputed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parents[1]
ARXIV = PACKAGE / "arxiv_report"
if str(ARXIV) not in sys.path:
    sys.path.insert(0, str(ARXIV))

import render_extension_figures as ext  # noqa: E402

DEFAULT_COMPACT = PACKAGE / "evidence" / "projective_anchor_weight_sweep_compact.json"
DEFAULT_OUTPUTS = (
    PACKAGE / "paper" / "figures" / "projective_anchor_weight_sweep.pdf",
    PACKAGE / "arxiv_report" / "figures" / "projective_anchor_weight_sweep.pdf",
)
SERIES = (
    ("objective", "Common objective", "o"),
    ("csm_error", "CSM term", "s"),
    ("shape_l1", "Shape-L1", "^"),
    ("fp_m20", "FP-pix", "D"),
)


def render(compact: dict, output: Path) -> None:
    keys = list(compact["anchor_weight_keys"])
    positions = np.arange(len(keys))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), constrained_layout=True)

    axis = axes[0]
    colors = ["#222222", ext.POWER_COHERENCE, "#7f7f7f", "#b35806"]
    for (metric, label, marker), color in zip(SERIES, colors):
        means, lows, highs = [], [], []
        for key in keys:
            block = compact["summary"][key]["relative_reduction"][metric]
            means.append(100.0 * block["mean"])
            lows.append(100.0 * (block["mean"] - block["ci95_student_t"][0]))
            highs.append(100.0 * (block["ci95_student_t"][1] - block["mean"]))
        axis.errorbar(
            positions, means, yerr=[lows, highs], marker=marker, markersize=3.6, capsize=2.0,
            linewidth=1.0, color=color, label=label,
        )
    axis.axhline(0.0, color="black", linewidth=0.6)
    axis.set_xticks(positions, keys)
    axis.set_xlabel(r"Anchor weight $\lambda$")
    axis.set_ylabel("Reduction, conventional to PC (%)")
    axis.set_title("(a) Reductions at 80 updates", loc="left", fontsize=8.5, fontweight="bold")
    axis.legend(loc="upper right", fontsize=6.5, handlelength=1.4, frameon=False)
    axis.spines[["top", "right"]].set_visible(False)

    axis = axes[1]
    styles = {"legacy": ("Conventional", ext.CONVENTIONAL), "power_coherence": (r"Power–coherence", ext.POWER_COHERENCE)}
    for key, linestyle in (("0", "-"), ("0.05", "--")):
        for representation, (label, color) in styles.items():
            curve = np.asarray(compact["trajectories"][key][representation]["mean_curves"]["csm_error"], dtype=float)
            axis.plot(np.arange(curve.size), curve, linestyle=linestyle, color=color, linewidth=1.1,
                      label=f"{label}, $\\lambda={key}$")
    axis.set_yscale("log")
    axis.set_xlabel("Adam updates")
    axis.set_ylabel("Mean CSM term")
    axis.set_title("(b) CSM term", loc="left", fontsize=8.5, fontweight="bold")
    axis.legend(fontsize=6.0, handlelength=1.6, frameon=False)
    axis.spines[["top", "right"]].set_visible(False)

    axis = axes[2]
    for key, linestyle in (("0", "-"), ("0.05", "--")):
        for representation, (label, color) in styles.items():
            block = compact["trajectories"][key][representation]["mean_displacement"]
            steps = sorted(int(step) for step in block)
            values = [block[str(step)]["covariance_displacement_fro"] for step in steps]
            axis.plot(steps, values, linestyle=linestyle, marker="o", markersize=2.8, color=color, linewidth=1.0)
    axis.set_xscale("log", base=2)
    axis.set_xticks([1, 2, 5, 10, 20, 40, 80], ["1", "2", "5", "10", "20", "40", "80"])
    axis.set_xlabel("Adam updates")
    axis.set_ylabel(r"$\|S_t-S_0\|_F/\|S_0\|_F$")
    axis.set_title("(c) Displacement from $S_0$", loc="left", fontsize=8.5, fontweight="bold")
    axis.spines[["top", "right"]].set_visible(False)
    ext._save_metadata_free(fig, output)
    plt.close(fig)


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", type=Path, default=DEFAULT_COMPACT)
    parser.add_argument("--outputs", type=Path, nargs="*", default=list(DEFAULT_OUTPUTS))
    args = parser.parse_args(argv)
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    ext._style()
    compact = json.loads(args.compact.read_text(encoding="utf-8"))
    for output in args.outputs:
        output.parent.mkdir(parents=True, exist_ok=True)
        render(compact, output)
        print(output)
    return list(args.outputs)


if __name__ == "__main__":
    main()
