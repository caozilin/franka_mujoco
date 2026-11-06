"""3-degree exhaustive PRE slices, frozen POST/hidden axes and frozen BO model.

All measurements reuse the existing selected-surface scheduler and public
counterfactual backend. Grid feedback never enters the original Bayesian model.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import unpack
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_seed_pre_grid_prior import code_fingerprint
import benchmark_selected_pre_surface as surface
from benchmark_stage_joint_search import digest, read, sha
from visualize_pre_bo_replay import verify_custom_plot_source, verify_archived_plot_source

SOURCE=Path('analysis_results/custom_upright01_03_sequential_t1_extra16_20261020')
OUTPUT=Path('analysis_results/custom_upright01_03_pre_truth_3deg_20261020')
PLOTS={name:Path(f'analysis_results/pre_bo_replay_custom_upright{name}_20261020') for name in ('01','03')}
_CONTEXTS={}


def grid_levels(step):
    n=round(30/step)
    if not np.isfinite(step) or step<=0 or abs(n*step-30)>1e-10:
        raise ValueError('Step must divide 30 degrees exactly')
    return [float(i*step) for i in range(n+1)]


def grid_box(fixed,main,axes,index):
    result=list(fixed)
    for dimension,axis,i in zip(main,axes,index):result[dimension]=axis[i]
    return result


def sample_frozen_model(frame,axes):
    """Exact cached posterior values, not refitting on new truth observations."""
    indices=[[frame['axes'][d].index(v) for v in axis] for d,axis in enumerate(axes)]
    ny=len(frame['axes'][1])
    flat=[i*ny+j for i,j in product(*indices)]
    result=dict(frame,axes=axes)
    for key in ('mean','solver_probability','clearance_mean_mm','clearance_sd_mm'):
        result[key]=[frame[key][i] for i in flat]
    return result


def prepare(source,output,step,case_plots=None):
    source,output=source.resolve(),output.resolve()
    original=read(source/'manifest.json')
    custom=original.get('kind')=='custom_layout_sequential_t1'
    context_audit=(verify_custom_plot_source if custom else verify_archived_plot_source)(original)
    summary=read(source/'summary.json')
    if not summary['complete']:raise ValueError('Require completed source searches')
    code_paths=(__file__,'benchmark_selected_pre_surface.py','benchmark_joint_pre_post_t1_60.py',
        'benchmark_peak_label_robustness.py','benchmark_sequential_continuous_t1_60.py')
    code={p:sha(p) for p in code_paths};backend=code_fingerprint();cases=[]
    if case_plots is not None:
        available={r['case'] for r in summary['cases']}
        if not case_plots or not set(case_plots).issubset(available):
            raise ValueError('Require existing source cases for every plot')
    for report in summary['cases']:
        if case_plots is not None and report['case'] not in case_plots:continue
        case=next(c for c in original['cases'] if c['case']==report['case'])
        if case_plots is None:
            if not custom:raise ValueError('Non-custom cohorts require explicit case plots')
            name=report['layout_name'].rsplit('_',1)[-1]
            plot=PLOTS[name]/'data.json'
        else:plot=Path(case_plots[report['case']])/'data.json'
        data=read(plot)
        if data['case']!=case['case']:raise ValueError('Plot and source case differ')
        checkpoint=Path(report['pre']['search_path'])
        if (sha(checkpoint)!=report['pre']['search_sha256'] or
                data['original_checkpoint_sha256']!=sha(checkpoint) or not data['exact_original_replay']):
            raise ValueError('Changed original search/posterior')
        fixed=report['best']['pre_caps_deg'];post=report['best']['post_caps_deg']
        if data['final']['anchor']!=fixed:raise ValueError('Wrong posterior conditional slice')
        axes=[grid_levels(step),grid_levels(step)];borrowed={}
        rows=unpack(read(checkpoint)['state'])['observations']
        for row in rows:
            if sha(row['raw_trial_path'])!=row['raw_trial_sha256']:raise ValueError('Changed source feedback')
            pair=row['actual_pre_caps_deg']+row['actual_post_caps_deg']
            borrowed[digest(pair)]=dict(path=row['raw_trial_path'],sha256=row['raw_trial_sha256'])
        nominal=read(source/'cases'/case['case']/'nominal.json')
        local=dict(selected=dict(case=case['case'],main=data['main'],small=data['hidden']),
            source_case=dict(case,source_domain_randomization=nominal['metadata']),
            fixed_pre_caps_deg=fixed,fixed_post_caps_deg=post,axes=axes,grid_shape=[len(a) for a in axes],
            planned_points=len(axes[0])*len(axes[1]),borrowed=borrowed,
            nominal_sha256=nominal['sha256'],backend_sha256=backend,ema_weight=original['settings']['ema_weight'],
            case=case['case'],title=data['title'],labels=data['labels'],main=data['main'],hidden=data['hidden'],
            nominal_speed=data['nominal_speed'],source_best=report['best'],
            source_plot_path=str(plot.resolve()),source_plot_sha256=sha(plot),
            source_search_path=str(checkpoint.resolve()),source_search_sha256=sha(checkpoint),
            prediction=sample_frozen_model(data['final'],axes),bo_observations=data['observations'])
        cases.append(local)
    manifest=dict(source=str(source),source_summary_sha256=sha(source/'summary.json'),
        cases=cases,step_deg=step,backend_sha256=backend,code_sha256=code,
        policy='exact 3-degree grid only; fixed original best hidden PRE caps and selected POST',
        model_policy='frozen original final26 GP; no truth feedback/refitting',
        source_context_audit=context_audit,shutdown=False)
    path=output/'manifest.json'
    if path.exists() and read(path)!=manifest:raise ValueError('Changed grid resume configuration')
    immutable_json(path,manifest)
    return manifest


def evaluate_job(job):
    manifest,output,index=job;case=manifest['case']
    if case not in _CONTEXTS:
        surface.initialize_worker(manifest,output)
        _CONTEXTS[case]=surface._CONTEXT
    surface._CONTEXT=_CONTEXTS[case]
    point=surface.evaluate_point(index)
    raw=read(point['raw_trial_path'])
    point['observed_velocity_rad_s']=raw['row']['observed_velocity_rad_s']
    if not point['trajectory_complete'] and point['observed_velocity_rad_s'] is not None:
        raise ValueError('Incomplete trajectory cannot have full speed')
    return case,point


def finish_case(case,points,output):
    points=sorted(points,key=lambda p:p['grid_index'])
    expected=list(product(range(case['grid_shape'][0]),range(case['grid_shape'][1])))
    if [tuple(p['grid_index']) for p in points]!=expected:raise ValueError('Incomplete exhaustive grid')
    for p in points:
        if (p['pre_caps_deg']!=grid_box(case['fixed_pre_caps_deg'],case['main'],case['axes'],p['grid_index'])
                or p['post_caps_deg']!=case['fixed_post_caps_deg']
                or sha(p['raw_trial_path'])!=p['raw_trial_sha256']):
            raise ValueError('Grid point disagrees with exact frozen slice')
    complete=[(i,p) for i,p in enumerate(points) if p['trajectory_complete']]
    good=[p for p in points if p['success']]
    prediction=case['prediction']
    metrics=dict(solver_accuracy_at_half=float(np.mean([
        (p['trajectory_complete']==(prediction['solver_probability'][i]>=.5)) for i,p in enumerate(points)])),
        solver_brier=float(np.mean([(prediction['solver_probability'][i]-float(p['trajectory_complete']))**2 for i,p in enumerate(points)])),
        velocity_mae_rad_s=float(np.mean([abs(prediction['mean'][i]-p['observed_velocity_rad_s']) for i,p in complete])) if complete else None,
        clearance_mae_mm=float(np.mean([abs(prediction['clearance_mean_mm'][i]-1000*p['clearance_m']) for i,p in complete])) if complete else None)
    result=dict(complete=True,case=case['case'],points=points,qualified=len(good),
        trajectory_complete=len(complete),total=len(points),borrowed=sum(p['borrowed'] for p in points),
        best=min(good,key=lambda p:p['velocity_rad_s']) if good else None,
        source_best=case['source_best'],prediction_errors=metrics,
        fixed_pre_caps_deg=case['fixed_pre_caps_deg'],fixed_post_caps_deg=case['fixed_post_caps_deg'],
        main=case['main'],axes=case['axes'])
    write_json(output/'cases'/case['case']/'summary.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--step',type=float,default=3.)
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--case-plot',action='append',default=None,
        help='Repeat CASE=PLOT_DIRECTORY to select archived random-seed cases')
    args=parser.parse_args();os.environ.update(_THREAD_ENV)
    if args.workers<1:parser.error('Require positive workers')
    plots=None
    if args.case_plot is not None:
        pairs=[v.split('=',1) for v in args.case_plot]
        if any(len(p)!=2 for p in pairs):parser.error('Use CASE=PLOT_DIRECTORY')
        plots=dict(pairs)
        if len(plots)!=len(pairs):parser.error('Duplicate case selection')
    manifest=prepare(args.source,args.output,args.step,plots);start=time.monotonic();done={c['case']:[] for c in manifest['cases']}
    jobs=[(c,str((args.output/'cases'/c['case']).resolve()),(i,j)) for c in manifest['cases']
        for i,j in product(range(c['grid_shape'][0]),range(c['grid_shape'][1]))]
    print(json.dumps(dict(event='start',cases=len(done),points=len(jobs),workers=args.workers)),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(evaluate_job,j) for j in jobs]
        for n,f in enumerate(as_completed(futures),1):
            case,point=f.result();done[case].append(point)
            write_json(args.output/'cases'/case/'progress.json',dict(points=done[case],complete=False))
            if n%20==0 or n==len(jobs):print(json.dumps(dict(event='progress',done=n,total=len(jobs),
                per_case={k:len(v) for k,v in done.items()})),flush=True)
    reports=[finish_case(c,done[c['case']],args.output) for c in manifest['cases']]
    # Neither search feedback nor frozen posterior may change while sampling.
    for c in manifest['cases']:
        if sha(c['source_plot_path'])!=c['source_plot_sha256'] or sha(c['source_search_path'])!=c['source_search_sha256']:
            raise ValueError('Original BO data/model changed during grid sampling')
    write_json(args.output/'summary.json',dict(complete=True,cases=reports,seconds=time.monotonic()-start,
        manifest_sha256=sha(args.output/'manifest.json'),original_bo_unchanged=True))
    print(json.dumps(dict(event='complete',seconds=time.monotonic()-start,
        cases=[dict(case=r['case'],qualified=r['qualified'],total=r['total']) for r in reports])),flush=True)


if __name__=='__main__':main()
