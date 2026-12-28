"""Figure 9: Measured objective sensitivity.

Redraw from the accompanying numerical input. No training or model inference.
Python 3.12, NumPy 2.4.6 and Matplotlib 3.11.0 reproduce the reference rendering.
Run: python -B figure_9.py --output /path/to/new_figure_9.pdf

These are aggregate proxy-CSM objective reductions, not measured source-location ground truth.
Displayed measurement-derived aggregates and the figure are supplied for scholarly review and reproduction only. No rights in the underlying third-party measurements are granted.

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


OBJECTIVES = ('measured_full', 'csm_only')

def render(output):
    data=read_data('figure_9_data.json')
    eps=data['epsilon']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42})
    colors={'measured_full':'#0072B2','csm_only':'#D55E00'}
    labels={'measured_full':'CSM + spatial regularization','csm_only':'CSM only'}
    fig,axes=plt.subplots(1,3,figsize=(7.0,2.30),sharey=True)
    reductions=[]
    for axis,step,letter in zip(axes,(20,80,320),'abc'):
        axis.axhline(0,color='0.55',lw=.7)
        for objective in OBJECTIVES:
            values=data['curves'][objective][str(step)]
            axis.plot(eps,values,marker='o' if objective=='measured_full' else 's',ms=3,lw=1.2,color=colors[objective],label=labels[objective])
            reductions.extend(dict(epsilon=e,objective=objective,updates=step,reduction_percent=v) for e,v in zip(eps,values))
        axis.set_xscale('log');axis.set_xticks(eps,[str(e) for e in eps]);axis.grid(alpha=.15)
        axis.set_xlabel(r'Incoherent fraction $\epsilon$')
        axis.text(.5,-.68,f'({letter}) {step} updates',ha='center',transform=axis.transAxes)
    axes[0].set_ylabel('Objective reduction with PC (%)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
    fig.subplots_adjust(top=.79,bottom=.35,wspace=.16,left=.09,right=.99)
    metadata={'Creator':None,'Producer':None,'CreationDate':None,'ModDate':None}
    fig.savefig(output,metadata=metadata)
    plt.close(fig)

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
