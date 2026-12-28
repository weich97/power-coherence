"""Figure 2: Learning-rate response.

Redraw from the accompanying numerical input. No training or model inference.
Python 3.12, NumPy 2.4.6 and Matplotlib 3.11.0 reproduce the reference rendering.
Run: python -B figure_2.py --output /path/to/new_figure_2.pdf

The shared rate is shared by the power and factor variables within one method. All 169 development rate pairs per method are retained.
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


from matplotlib.colors import LogNorm

def render(output):
    data=read_data('figure_2_data.json')
    grid=data['grid']
    selection=data
    sensitivity=data['sensitivity']
    matrices={rep:np.asarray(stats['matrix']) for rep,stats in sensitivity.items()}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,
        'axes.linewidth':0.7,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.25),gridspec_kw={'width_ratios':[1,1,1.1]})
    colors=['#b64d36','#246bb0']
    norm=LogNorm(vmin=.01,vmax=max(np.nanmax(m) for m in matrices.values()))
    for i,(rep,name) in enumerate([('legacy','Conventional'),('power_coherence','PC')]):
        ax=axes[i]
        im=ax.imshow(matrices[rep],origin='lower',cmap='viridis_r',norm=norm,aspect='equal')
        ax.set_xticks([0,3,6,9,12],['0.0001','0.001','0.01','0.1','1'])
        ax.set_yticks([0,3,6,9,12],['0.0001','0.001','0.01','0.1','1'])
        ax.set_xlabel('Factor learning rate')
        ax.set_ylabel('Power learning rate')
        for policy,mark,edge in [('scalar','o','white'),('two_block','D','black')]:
            r=selection['selected'][rep][policy]
            ax.scatter(grid.index(r['factor_lr']),grid.index(r['power_lr']),marker=mark,
                s=47,facecolors='none',edgecolors=edge,linewidths=1.5)
        ax.text(.5,-.31,f'({chr(97+i)}) {name}',ha='center',transform=ax.transAxes)
    fig.subplots_adjust(left=.055,right=.97,top=.97,bottom=.27,wspace=.48)
    cax=fig.add_axes([.623,.30,.011,.62])
    # Move the shared colorbar into the gap before the third panel.
    fig.colorbar(im,cax=cax)
    axes[2].set_position([.755,.27,.215,.69])
    for color,(rep,name) in zip(colors,[('legacy','Conventional'),('power_coherence','PC')]):
        axes[2].loglog(grid,np.diag(matrices[rep]),'-o',color=color,markersize=3,label=name)
        axes[2].axhline(sensitivity[rep]['best_two_rate'],color=color,linestyle='--',linewidth=1)
    axes[2].set_xlabel('Shared learning rate')
    axes[2].set_ylabel('Development CSM error')
    axes[2].grid(True,alpha=.15)
    axes[2].legend(fontsize=8,frameon=True,facecolor='white',framealpha=.95,edgecolor='none',loc='upper right')
    axes[2].text(.5,-.31,'(c) One-rate search',ha='center',transform=axes[2].transAxes)
    target=output
    fig.savefig(target,metadata={k:None for k in ['Title','Author','Subject','Keywords','Creator','Producer','CreationDate','ModDate']})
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
