"""Render verified 4D PRE visualization data, without fitting or rollouts.

Requires an artifact-rendering Python with matplotlib; project dependencies and
the simulation environment are unchanged. Export both PDF and PNG.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def render(path, output):
    data = json.loads(path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
        'savefig.dpi':300,'savefig.bbox':'tight'})
    labels=['Rx−','Rx+','Ry−','Ry+']
    best=next(o for o in data['observations'] if o['query']==data['best_query'])
    tensor=np.array(data['predictions']).reshape(*data['shape'],3)
    indices=[a.index(v) for a,v in zip(data['axes'],data['anchor'])]
    fig, axes=plt.subplots(2,3,figsize=(11,6.9),layout='constrained')
    low,high=np.min(tensor[...,0]),np.max(tensor[...,0])
    for ax,(a,b) in zip(axes.flat,combinations(range(4),2)):
        values=np.empty((data['shape'][b],data['shape'][a]))
        for j in range(data['shape'][b]):
            for i in range(data['shape'][a]):
                at=indices.copy();at[a]=i;at[b]=j
                values[j,i]=tensor[tuple(at)][0]
        image=ax.pcolormesh(data['axes'][a],data['axes'][b],values,shading='nearest',cmap='viridis_r',vmin=low,vmax=high,rasterized=True)
        other=[j for j in range(4) if j not in (a,b)]
        ax.set_title(', '.join(f'{labels[j]}={data["anchor"][j]:.2f}°' for j in other),fontsize=10)
        ax.set_xlabel(f'{labels[a]} upper bound (°)');ax.set_ylabel(f'{labels[b]} upper bound (°)')
        ax.set_xticks([0,10,20,30]);ax.set_yticks([0,10,20,30])
        ax.scatter(best['caps'][a],best['caps'][b],marker='*',s=70,c='#D55E00',edgecolors='white',linewidths=.7,zorder=4)
    fig.colorbar(image,ax=axes,shrink=.85,label='Predicted mean velocity (rad/s); lower is better')
    fig.suptitle('Lying cylinder → white region / seed 0 — conditional GP slices\nPOST Rx−=10.5865°; other POST directions=0°. 26 observations, NOT ground truth.',fontsize=12)
    for ext in ('png','pdf'): fig.savefig(output/f'pre4d_gp_slices.{ext}')
    plt.close(fig)
    fig,(ax,trace)=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
    velocities=[o['speed'] for o in data['observations'] if o['speed'] is not None]
    vlo,vhi=min(velocities),max(velocities)
    rows=sorted(data['observations'],key=lambda o:o['query']==data['best_query'])
    for o in rows:
        color='#0072B2' if o['qualified'] else '#E69F00'
        vals=o['caps']+[30*(o['speed']-vlo)/(vhi-vlo)] if o['speed'] is not None else o['caps']
        ax.plot(range(len(vals)),vals,color=color,alpha=1 if o['query']==data['best_query'] else .75 if o['qualified'] else .25,
                linewidth=2.2 if o['query']==data['best_query'] else .8,linestyle='-' if o['qualified'] else '--')
        if o['speed'] is not None:
            trace.scatter(o['query'],o['speed'],color=color,marker='o' if o['qualified'] else 'x',s=25)
    ax.set_xticks(range(5),labels+[f'V\n{vlo:.3f}–{vhi:.3f} rad/s']);ax.set_ylim(0,31)
    ax.set_ylabel('Upper bound (°); V separately normalized');ax.set_title('All observed 4D boxes (no interpolation)')
    trace.axvline(data['initial_queries']+.5,color='.65',linewidth=.8)
    running=[]; incumbent=float('inf')
    for o in data['observations']:
        if o['qualified']:incumbent=min(incumbent,o['speed'])
        running.append(incumbent)
    trace.step([o['query'] for o in data['observations']],running,where='post',color='#0072B2',label='Best qualified')
    trace.set_xlabel('Evaluation # (first 10 = initialization)');trace.set_ylabel('Full trajectory velocity (rad/s)')
    trace.set_title('Blue ● qualified; orange × clearance <5 mm');trace.legend(frameon=False)
    fig.suptitle('All 26 trajectories solved completely; only 4 satisfy table clearance ≥5 mm.',fontsize=12)
    for ext in ('png','pdf'):fig.savefig(output/f'pre4d_observations.{ext}')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    render(args.data,args.output or args.data.parent)
