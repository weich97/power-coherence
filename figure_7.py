"""Figure 7: Complex-source reference methods.

Redraw from the accompanying numerical input. No training or model inference.
Python 3.12, NumPy 2.4.6 and Matplotlib 3.11.0 reproduce the reference rendering.
Run: python -B figure_7.py --output /path/to/new_figure_7.pdf

Intervals use eight seed means and a Student-t multiplier. The historical SBL-CF data key denotes Reweighted-CF, not sparse Bayesian learning.
Displayed synthetic numerical data and the figure are licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), attribution: The Authors.

Plotting code license:
MIT License

Copyright (c) 2026 The Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
METADATA = {key: None for key in ('Title', 'Author', 'Subject', 'Keywords',
                                'Creator', 'Producer', 'CreationDate', 'ModDate')}
os.environ.setdefault('SOURCE_DATE_EPOCH', '0')


def read_data(name):
    return json.loads((ROOT / name).read_text(encoding='utf8'))


FAMILIES = ('coherent_line', 'coherent_arc', 'turbine_blade')
LABELS = ('Coherent line', 'Coherent arc', 'Blade mixture')
METHODS = ('BF', 'BF-DR', 'DAMAS-PGD', 'CLEAN-SC', 'Sparse-CF',
           'SBL-CF', 'LowRank-CF', 'Gridless-CF', 'Conventional', 'Power-coherence')
DISPLAY_NAMES = {'SBL-CF': 'Reweighted-CF'}
T7 = 2.3646242510102993

def interval(values):
    if len(values) != 8 or not all(math.isfinite(v) for v in values):
        raise ValueError("expected eight finite seed-level values")
    return T7 * statistics.stdev(values) / math.sqrt(8)

def draw(points, output):
    colors = ("#707070", "#aaa000", "#0072b2", "#cc79a7", "#009e73",
              "#56b4e9", "#a6761d", "#7a5195", "#333333", "#d55e00")
    markers = ("o", "s", "^", "v", "P", "X", "D", "<", "s", "*")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 14,
                         "axes.titlesize": 14, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), sharex=True, sharey=True)
        for i, (ax, family, title) in enumerate(zip(axes, FAMILIES, LABELS)):
            for method, color, marker in zip(METHODS, colors, markers):
                block = points[family][method]
                x, y = (statistics.fmean(block[k]) for k in ("shape_l1", "csm_rel_error"))
                ax.errorbar(x, y, xerr=interval(block["shape_l1"]),
                            yerr=interval(block["csm_rel_error"]), fmt=marker,
                            color=color, markersize=10 if method == METHODS[-1] else 6,
                            markerfacecolor=color if method in METHODS[-2:] else "white",
                            markeredgewidth=1.2, elinewidth=.7, capsize=2,
                            label=DISPLAY_NAMES.get(method, method), zorder=4 if method in METHODS[-2:] else 3)
            ax.set_title(f"({chr(97+i)}) {title}", loc="left")
            ax.set_yscale("log")
            ax.set_xlim(.5, 1.85)
            ax.set_ylim(.005, 1.05)
            ax.set_xticks([.6, 1.0, 1.4, 1.8])
            ax.set_xlabel("Shape L1 error")
            ax.grid(True, which="major", color="#dddddd", linewidth=.6)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Relative CSM error")
        handles, labels = axes[0].get_legend_handles_labels()
        legend = fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
                   columnspacing=.9, handletextpad=.3, fontsize=13,
                   bbox_to_anchor=(.52, -.008))
        fig.subplots_adjust(left=.10, right=.99, top=.88, bottom=.40, wspace=.12)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = fig.bbox
        legend_bounds = legend.get_window_extent(renderer)
        for ax in axes:
            artists = [ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]
            for artist in artists:
                if not artist.get_visible() or not artist.get_text():
                    continue
                box = artist.get_window_extent(renderer)
                if artist in ax.get_yticklabels() and not ax.bbox.y0 <= box.y0 <= ax.bbox.y1:
                    continue
                if not (bounds.contains(box.x0, box.y0) and bounds.contains(box.x1, box.y1)):
                    raise ValueError("figure label is outside the page")
            if ax.xaxis.label.get_window_extent(renderer).overlaps(legend_bounds):
                raise ValueError("legend overlaps an axis label")
        fig.savefig(output, metadata={"Creator": None, "Producer": None, "CreationDate": None})
        plt.close(fig)

def render(output):
    points = read_data('figure_7_data.json')['seed_values']
    assert tuple(points) == FAMILIES
    for methods in points.values():
        assert tuple(methods) == METHODS
        for block in methods.values():
            for values in block.values():
                interval(values)
    draw(points, output)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError('Choose a new output path.')
    output.parent.mkdir(parents=True, exist_ok=True)
    render(output)
    print(output)
