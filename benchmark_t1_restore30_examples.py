"""Three-task one-coordinate 30-degree restoration around frozen T1 labels.

This is a small diagnostic experiment, not another BO search. Every trial uses
the existing run_trial entry point and formal shared execution backend.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import math
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import write_json
from benchmark_continuous_t1_60 import point_config
from benchmark_custom_layout_pre_grid import run_trial,DIRECTIONS
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_post_then_pre_clearance import immutable_json,trial_file
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import read,sha,digest

SOURCE = Path('analysis_results/continuous_t1_60_extra16_20261013')
OUTPUT = Path('analysis_results/t1_restore30_three_tasks_20261013')
PROTOCOL = Path('experiment_records/2026-10-13_t1_restore30_three_tasks/protocol_zh.md')
METRICS = ('velocity_rad_s','acceleration_rad_s2','mY','sigma_min')


def contracted_indices(caps,peaks,epsilon_deg=1e-3):
    return [i for i,(cap,peak) in enumerate(zip(caps,peaks)) if peak>0 and cap<peak-epsilon_deg]


def select_three(cases,selections,epsilon_deg=1e-3):
    ranked=[]
    for case in cases:
        if case['design'].get('baseline_complete') is not True:
            continue  # An incomplete full30 replay supplies only a prefix peak.
        selected=selections[case['case']]
        caps=selected['pre_caps_deg'];peaks=case['design']['measured_peak_directional_deg']
        reduced=contracted_indices(caps,peaks,epsilon_deg)
        if len(reduced)>=2:
            score=sum((peaks[i]-caps[i])/peaks[i] for i in reduced)
            ranked.append((-len(reduced),-score,case['case'],case,reduced))
    result=[];tasks=set()
    for _,_,_,case,reduced in sorted(ranked):
        if case['task_id'] in tasks:continue
        result.append(dict(case,contracted_indices=reduced));tasks.add(case['task_id'])
        if len(result)==3:return result
    raise ValueError('Need three different tasks with at least two contracted directions')


def restoration_requests(caps,mask):
    requests=[]
    for i in range(6):
        if mask[i//2] and caps[i]<30:
            candidate=list(caps);candidate[i]=30.
            requests.append(dict(direction_index=i,direction=DIRECTIONS[i],caps=candidate))
    return requests


def summarize_raw(raw,reference_peaks,epsilon_deg):
    payload=raw['rollout'];evaluation=payload['counterfactual_result']['evaluation']
    if payload['execution_mode']!='kinematic' or payload['physics_steps']!=0:
        raise ValueError('Require maintained pure-kinematic backend')
    complete=bool(raw['trajectory_complete'])
    if complete!=bool(evaluation['trajectory_complete']):
        raise ValueError('Conflicting completion evidence')
    minimum=payload['robot_table_clearance']['distribution']['minimum_m']
    if complete and (minimum is None or not math.isfinite(minimum)):
        raise ValueError('Missing full-trajectory clearance')
    if raw['success'] and (not complete or minimum<.005):
        raise ValueError('Unsafe qualified trajectory')
    standard=payload['standard_metrics']
    metrics={key:standard.get(key) if complete else None for key in METRICS}
    # sigma_min is absent from the current FK summary. Keep it missing, never
    # invent it from manipulability or a partial trajectory.
    peaks=payload['release_statistics']['pregrasp']['peak_directional_deg']
    exceeded=[dict(direction_index=i,direction=DIRECTIONS[i],
        original_peak_deg=reference_peaks[i],actual_peak_deg=peaks[i],
        excess_deg=peaks[i]-reference_peaks[i])
        for i in range(6) if peaks[i]>reference_peaks[i]+epsilon_deg]
    return dict(success=raw['success'],reason=raw['reason'],trajectory_complete=complete,
        kinematic_feasible_without_table=evaluation['kinematic_feasible_without_table'],
        clearance_pass=minimum>=.005 if complete else None,minimum_clearance_mm=minimum*1000 if minimum is not None else None,
        metrics=metrics,prefix_metrics=standard if not complete else None,
        missing_metrics=[key for key in METRICS if metrics[key] is None],
        actual_pre_peak_deg=peaks,actual_pre_peak_scope='full PRE' if complete else 'executed prefix only',
        exceeded_original_peaks=exceeded,
        exceeded_interpretation='observed exceedance; non-exceedance on an incomplete prefix is inconclusive')


def prepare(source,output,epsilon_deg=1e-3):
    source,output=source.resolve(),output.resolve()
    original,done=read(source/'manifest.json'),read(source/'completion.json')
    if (not done['complete'] or done['cases']!=60 or done['manifest_sha256']!=sha(source/'manifest.json')
            or done['comparison_sha256']!=sha(source/'comparison.json')
            or original['backend_code_sha256']!=code_fingerprint()):
        raise ValueError('Require completed unmodified T1 results and same formal backend')
    selections={c['case']:read(Path(c['config']['root']).parent/'selection.json') for c in original['cases']}
    selected=select_three(original['cases'],selections,epsilon_deg)
    cases=[]
    for old in selected:
        label=selections[old['case']]
        if sha(label['raw_trial_path'])!=label['raw_trial_sha256'] or sha(label['search_path'])!=label['search_sha256']:
            raise ValueError('Changed selected T1 evidence')
        probe=Path(old['source_discrete_result']['search_path']).parents[1]/'trials/baseline_30.json'
        raw_probe=read(probe)
        if (raw_probe['rollout']['release_statistics']['pregrasp']['peak_directional_deg']!=old['design']['measured_peak_directional_deg']
                or raw_probe['post_caps_deg']!=label['post_caps_deg']):
            raise ValueError('Different initial full30 peak context')
        config=dict(old['config'],root=str(output/'cases'/old['case']))
        config.pop('config_sha256');config['config_sha256']=digest(config)
        immutable_json(Path(config['root'])/'base_config.json',config)
        cases.append(dict(case=old['case'],task_id=old['task_id'],seed=old['seed'],config=config,
            source_label=label,source_full30_path=str(probe),source_full30_sha256=sha(probe),
            initial_peak_deg=old['design']['measured_peak_directional_deg'],
            contracted_indices=old['contracted_indices'],
            requests=restoration_requests(label['pre_caps_deg'],config['stage_mask'])))
    manifest=dict(cases=cases,source=str(source),source_completion_sha256=sha(source/'completion.json'),
        backend_code_sha256=code_fingerprint(),code_sha256={p:sha(p) for p in
            (__file__,'benchmark_continuous_t1_60.py','benchmark_custom_layout_pre_grid.py')},
        protocol_sha256=sha(PROTOCOL),exceedance_epsilon_deg=epsilon_deg,
        selection='rank by contracted direction count, then summed relative contraction; one per task',
        scope='fresh source-label and full30 checks plus independent single-direction restoration',
        planned_trials=sum(2+len(c['requests']) for c in cases),clearance_m=.005,shutdown=False)
    immutable_json(output/'manifest.json',manifest)
    return manifest


def evaluate(case,caps,manifest):
    config=point_config(case['config'],caps)
    immutable_json(Path(config['root'])/'base_config.json',config)
    raw=run_trial(config,caps,retry_runtime_errors=True)
    if raw['runtime_error']:raise RuntimeError(raw['error'])
    if (raw['config_sha256']!=config['config_sha256'] or raw['pre_caps_deg']!=caps
            or raw['post_caps_deg']!=case['config']['fixed_post_caps_deg']):
        raise ValueError('Wrong actual restoration bounds')
    original=read(case['source_label']['raw_trial_path'])
    if raw['rollout']['counterfactual_result']['domain_randomization']!=original['rollout']['counterfactual_result']['domain_randomization']:
        raise ValueError('Changed initialization or nominal branch')
    path=trial_file(config,caps)
    return dict(pre_caps_deg=caps,post_caps_deg=raw['post_caps_deg'],raw_trial_path=str(path.resolve()),
        raw_trial_sha256=sha(path),**summarize_raw(raw,case['initial_peak_deg'],manifest['exceedance_epsilon_deg']))


def run_case(job):
    case,manifest=job
    if code_fingerprint()!=manifest['backend_code_sha256'] or any(sha(p)!=h for p,h in manifest['code_sha256'].items()):
        raise ValueError('Frozen execution code changed')
    selected=case['source_label'];old=read(selected['raw_trial_path'])
    baseline=evaluate(case,selected['pre_caps_deg'],manifest)
    if not baseline['success']:raise ValueError('Fresh baseline did not reproduce qualified T1')
    for key,value in old['rollout']['standard_metrics'].items():
        if key in baseline['metrics'] and value is not None and abs(baseline['metrics'][key]-value)>1e-10:
            raise ValueError('Fresh baseline metrics differ from original T1')
    if baseline['actual_pre_peak_deg']!=old['rollout']['release_statistics']['pregrasp']['peak_directional_deg']:
        raise ValueError('Fresh baseline release differs')
    full_caps=[30. if case['config']['stage_mask'][i//2] else 0. for i in range(6)]
    full=evaluate(case,full_caps,manifest)
    if any(abs(a-b)>1e-9 for a,b in zip(full['actual_pre_peak_deg'],case['initial_peak_deg'])):
        raise ValueError('Fresh full30 probe differs from source peak reference')
    results=[]
    for request in case['requests']:
        row=evaluate(case,request['caps'],manifest)
        row.update(direction=request['direction'],direction_index=request['direction_index'],
            restored_originally_contracted=request['direction_index'] in case['contracted_indices'])
        row['metric_change_vs_t1']={key:(row['metrics'][key]-baseline['metrics'][key]
            if row['metrics'][key] is not None and baseline['metrics'][key] is not None else None) for key in METRICS}
        v=row['metrics']['velocity_rad_s'];ref=baseline['metrics']['velocity_rad_s']
        row['velocity_improvement_pct']=100*(1-v/ref) if v is not None else None
        row['qualified_and_within_0_1pct_velocity']=bool(row['success'] and v<=ref*1.001)
        results.append(row)
        write_json(Path(case['config']['root'])/'progress.json',dict(case=case['case'],completed=len(results),total=len(case['requests'])))
        print(dict(case=case['case'],direction=request['direction'],success=row['success'],
                   velocity_improvement_pct=row['velocity_improvement_pct'],exceeded=row['exceeded_original_peaks']),flush=True)
    report=dict(case=case['case'],task_id=case['task_id'],seed=case['seed'],baseline=baseline,full30=full,
        initial_peak_deg=case['initial_peak_deg'],contracted_directions=[DIRECTIONS[i] for i in case['contracted_indices']],
        restorations=results,complete=True,trial_count=2+len(results))
    write_json(Path(case['config']['root'])/'report.json',report)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=3);parser.add_argument('--exceedance-epsilon-deg',type=float,default=1e-3)
    parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args(argv)
    if args.workers<1 or not math.isfinite(args.exceedance_epsilon_deg) or args.exceedance_epsilon_deg<=0:
        parser.error('Positive worker count and finite positive comparison epsilon required')
    os.environ.update(_THREAD_ENV);output=args.output.resolve()
    manifest=prepare(args.source,output,args.exceedance_epsilon_deg)
    print(dict(cases=[c['case'] for c in manifest['cases']],planned_trials=manifest['planned_trials']),flush=True)
    if args.prepare_only:return
    started=time.monotonic();reports=[];errors=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_case,(c,manifest)):c for c in manifest['cases']}
        for future in as_completed(futures):
            case=futures[future]
            try:reports.append(future.result())
            except Exception as error:
                entry=dict(case=case['case'],error=f'{type(error).__name__}: {error}');errors.append(entry)
                write_json(Path(case['config']['root'])/'runtime_error.json',entry)
    reports.sort(key=lambda r:r['case'])
    result=dict(complete=len(reports)==3 and not errors,cases=reports,errors=errors,
                elapsed_seconds=time.monotonic()-started,exceedance_epsilon_deg=args.exceedance_epsilon_deg,
                metrics_direction=dict(velocity_rad_s='lower is better',acceleration_rad_s2='lower is better',mY='higher is better',sigma_min='not available in maintained FK summary'))
    write_json(output/'summary.json',result)
    if not result['complete']:raise RuntimeError('Incomplete restoration experiment; checkpoints/raw saved')
    write_json(output/'completion.json',dict(complete=True,cases=3,trials=manifest['planned_trials'],
        manifest_sha256=sha(output/'manifest.json'),summary_sha256=sha(output/'summary.json'),shutdown=False,physics_steps=0))


if __name__=='__main__':main()
