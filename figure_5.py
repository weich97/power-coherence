"""Draw the six-family matched source maps in landscape form from the saved maps.

Usage: python -B figure_5.py --output figure_5.pdf
Reads figure_5_data.npz next to this script (maps[family, method, y, x], x, y),
the same arrays as the portrait figure. Requires NumPy and Matplotlib.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FAMILY_LABELS = ("Point", "Line", "Arc", "Coherent line", "Coherent arc", "Blade-like mixture")
METHODS = ("Truth", "BF-DR", "Conventional", "PC")
METADATA = {k: None for k in ("Title", "Author", "Subject", "Keywords", "Creator", "Producer", "CreationDate", "ModDate")}


def render(maps: np.ndarray, x: np.ndarray, y: np.ndarray, output: Path, height: float = 2.55) -> None:
    assert maps.shape == (6, 4, len(y), len(x)) and np.isfinite(maps).all()
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(4, 6, figsize=(7.0, height), sharex=True, sharey=True, constrained_layout=True)
        for j, method in enumerate(METHODS):
            for i, family in enumerate(FAMILY_LABELS):
                ax, values = axes[j, i], maps[i, j]
                assert values.min() >= 0 and values.max() > 0
                db = np.maximum(10 * np.log10(np.maximum(values / values.max(), 1e-12)), -24)
                im = ax.imshow(db, origin="lower", extent=[x[0], x[-1], y[0], y[-1]], aspect="equal",
                               cmap="magma", vmin=-24, vmax=0, interpolation="nearest")
                if j == 0:
                    ax.set_title(family, fontsize=6.8, fontweight="semibold", pad=3)
                if i == 0:
                    ax.set_ylabel(method, fontsize=6.8, labelpad=3)
                    ax.set_yticks([-0.4, 0, 0.4])
                    ax.tick_params(axis="y", labelsize=5.4, length=1.8, width=0.5)
                else:
                    ax.tick_params(axis="y", left=False, labelleft=False)
                if j == 3:
                    ax.set_xticks([-0.5, 0, 0.5])
                    ax.tick_params(axis="x", labelsize=5.4, length=1.8, width=0.5)
                else:
                    ax.tick_params(axis="x", bottom=False, labelbottom=False)
                for spine in ax.spines.values():
                    spine.set_color("black")
                    spine.set_linewidth(0.45)
        colorbar = fig.colorbar(im, ax=axes, location="right", fraction=0.02, pad=0.01)
        colorbar.set_label("dB relative to panel maximum", fontsize=6.5)
        colorbar.set_ticks([-24, -18, -12, -6, 0])
        colorbar.ax.tick_params(labelsize=5.6, length=2, width=0.5)
        fig.supxlabel("$x$ (m)", fontsize=6.8)
        fig.supylabel("$y$ (m)", fontsize=6.8)
        fig.savefig(output, bbox_inches="tight", pad_inches=0.02, metadata=METADATA)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    with np.load(here / "figure_5_data.npz", allow_pickle=False) as data:
        render(data["maps"], data["x"], data["y"], args.output)
    print(args.output)
