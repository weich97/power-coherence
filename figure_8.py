"""Figure 8: Acoular reconstruction maps.

Redraw from the accompanying numerical input. No training or model inference.
Python 3.12, NumPy 2.4.6 and Matplotlib 3.11.0 reproduce the reference rendering.
Run: python -B figure_8.py --output /path/to/new_figure_8.pdf

The two scenes retain the prescribed nearest-median PC shape-error selection in the first evaluation seed. The initializer is the analytic Conventional-trained CNN for both refiners. No comparative re-selection is performed here.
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


def render(output):
    with np.load(ROOT/'figure_8_data.npz', allow_pickle=False) as data:
        maps=data['maps']
    assert maps.shape == (2, 4, 357) and np.isfinite(maps).all()
    chosen=[{'family':family,'values':values} for family,values in zip(('points3','coherent_pair'),maps)]
    count=len(chosen)
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':7,'pdf.fonttype':42}):
        fig,axes=plt.subplots(count,4,figsize=(7.1,1.62*count+.35),sharex=True,sharey=True)
        fig.subplots_adjust(left=.080,right=.91,bottom=.16 if count==2 else .05,top=.91 if count==2 else .965,hspace=.80,wspace=.16)
        for i,panel in enumerate(chosen):
            truth=np.maximum(panel['values'][0],0);truth=truth/max(truth.sum(),1e-12)
            for j,value in enumerate(panel['values']):
                v=np.maximum(value,0);v=v/max(v.sum(),1e-12)
                db=10*np.log10(np.maximum(v/max(truth.max(),1e-12),1e-3))
                ax=axes[i,j]
                mesh=ax.imshow(db.reshape(17,21),origin='lower',extent=[-.6,.6,-.45,.45],vmin=-30,vmax=0,cmap='viridis',interpolation='nearest',aspect='equal')
                ax.set_xticks([-.6,0,.6]);ax.set_yticks([-.45,0,.45]);ax.tick_params(pad=1,length=2)
                if i==0:ax.set_title(['Truth','DAMAS-FISTA-Net','Conventional','PC'][j],pad=5,fontsize=7)
                if j==0:ax.set_ylabel('y (m)',labelpad=2)
                if count==2 or i==count-1:ax.set_xlabel('x (m)',labelpad=1)
                if count==2:ax.tick_params(labelbottom=True)
            label={'points3':'Three independent points','coherent_pair':'Coherent pair and independent point'}.get(panel['family'],panel['family'].replace('_',' ').capitalize())
            y=axes[i,0].get_position().y0-.115 if count==2 else axes[i,0].get_position().y0-.025
            fig.text(.485,y,f'({chr(97+i)}) {label}',ha='center',va='top',fontsize=8)
        color=fig.add_axes([.935,.30,.016,.41 if count==2 else .40])
        fig.colorbar(mesh,cax=color,ticks=[-30,-20,-10,0])
        color.set_title('dB',fontsize=7,pad=5)
        fig.savefig(output,metadata=METADATA)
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
