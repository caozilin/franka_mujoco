"""Replay frozen successful T1 points; test true SO(3) release joint labels.

No BO rerun. A deterministic ten-case small calibration, one per task. Original
records remain immutable; all executions call run_trial / the formal backend.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import math
import os
from pathlib import Path
import time

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_continuous_t1_60 import point_config
from benchmark_custom_layout_pre_grid import run_trial
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_post_then_pre_clearance import immutable_json,trial_file
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import read,sha,digest
from tasktol.tolerance.metrics import joint_tolerance_score

SOURCE=Path('analysis_results/continuous_t1_60_extra16_20261013')
TRADEOFF=Path('analysis_results/t1_actual_release_tradeoffs_20261013/analysis.json')
OUTPUT=Path('analysis_results/so3_release_joint_small_20261013')
PROTOCOL=Path('experiment_records/2026-10-13_so3_release_joint_small/protocol_zh.md')
WEIGHTS=(0.,.003,.01,.02,.03,.05,.1)


def choose_cases(cases,tradeoffs):
    lookup={c['case']:c for c in tradeoffs};chosen=[]
    for task in sorted({c['task_id'] for c in cases}):
        candidates=[c for c in cases if c['task_id']==task]
        def key(case):
            pair=lookup[case['case']]['comparisons']['pre_plus_post']['gap_0.5pct_reduction_20pct']
            if pair:return (0,-pair['release_saved_deg'],-pair['release_reduction_pct'],case['case'])
            return (1,-case['design']['effective_dimensions'],-case['design']['grid_point_count'],case['case'])
        chosen.append(min(candidates,key=key))
    return chosen


def select_score(points,weight,reference,release_key='release_deg'):
    eligible=[p for p in points if p['success'] and p['trajectory_complete']]
    if not eligible:raise ValueError('No complete successful candidates')
    return min(eligible,key=lambda p:(joint_tolerance_score(p['velocity_rad_s'],p[release_key],
        velocity_reference_rad_s=reference,release_weight=weight),p[release_key],p['velocity_rad_s'],p['index']))


def prepare(source,output):
    source,output=source.resolve(),output.resolve();original=read(source/'manifest.json')
    done=read(source/'completion.json')
    if (not done['complete'] or sha(source/'manifest.json')!=done['manifest_sha256']
            or sha(source/'comparison.json')!=done['comparison_sha256']):
        raise ValueError('Changed historical T1 source')
    analysis=read(TRADEOFF)
    if analysis['sources']['continuous60']['source_manifest_sha256']!=sha(source/'manifest.json'):
        raise ValueError('Wrong tradeoff source')
    selected=choose_cases(original['cases'],analysis['sources']['continuous60']['cases']);cases=[]
    for old in selected:
        label=read(Path(old['config']['root']).parent/'selection.json')
        if sha(label['search_path'])!=label['search_sha256']:raise ValueError('Changed historical checkpoint')
        rows=read(label['search_path'])['state']['observations'];successful=[r for r in rows if r['success']]
        if not successful:raise ValueError('Missing successful source points')
        for row in rows:
            if sha(row['raw_trial_path'])!=row['raw_trial_sha256']:raise ValueError('Changed original raw')
        strict=[r for r in rows if r['pre_caps_deg']==[0]*6 and r['trajectory_complete']]
        reference_row=strict[0] if strict else min(successful,key=lambda r:r['index'])
        raw_reference=read(reference_row['raw_trial_path'])
        reference=raw_reference['rollout']['standard_metrics']['velocity_rad_s']
        if reference is None or not math.isfinite(reference) or reference<=0:raise ValueError('Invalid fixed velocity scale')
        config=dict(old['config'],root=str(output/'cases'/old['case']),code_sha256=code_fingerprint())
        config.pop('config_sha256');config['config_sha256']=digest(config)
        immutable_json(Path(config['root'])/'base_config.json',config)
        cases.append(dict(case=old['case'],task_id=old['task_id'],seed=old['seed'],config=config,
            source_search_path=label['search_path'],source_search_sha256=label['search_sha256'],
            rows=successful,source_queries=len(rows),reference_velocity_rad_s=reference,
            reference_index=reference_row['index'],reference_raw_sha256=reference_row['raw_trial_sha256'],
            reference_policy='complete PRE-zero replay with fixed POST; otherwise first qualified historical observation'))
    manifest=dict(source=str(source),source_manifest_sha256=sha(source/'manifest.json'),
        source_completion_sha256=sha(source/'completion.json'),tradeoff_sha256=sha(TRADEOFF),
        original_backend_sha256=original['backend_code_sha256'],new_backend_sha256=code_fingerprint(),
        code_sha256={p:sha(p) for p in (__file__,'tasktol/tolerance/metrics.py','tasktol/counterfactual/runner.py')},
        protocol_sha256=sha(PROTOCOL),cases=cases,weights=list(WEIGHTS),release_scale_deg=30.,
        selection='one/task; largest old 0.5% near-best release saving, otherwise highest effective dimension/domain',
        scope='small outcome-enriched calibration on all successful historical points; no BO or held-out validation',
        planned_trials=sum(len(c['rows']) for c in cases),shutdown=False)
    immutable_json(output/'manifest.json',manifest)
    return manifest


def run_case(job):
    case,manifest=job
    if code_fingerprint()!=manifest['new_backend_sha256']:raise ValueError('Changed replay backend')
    points=[]
    for row in case['rows']:
        config=point_config(case['config'],row['pre_caps_deg'])
        immutable_json(Path(config['root'])/'base_config.json',config)
        raw=run_trial(config,row['pre_caps_deg'],retry_runtime_errors=True)
        if raw['runtime_error']:raise RuntimeError(raw['error'])
        old=read(row['raw_trial_path']);payload=raw['rollout'];old_payload=old['rollout']
        if (raw['success']!=old['success'] or raw['pre_caps_deg']!=old['pre_caps_deg']
                or raw['post_caps_deg']!=old['post_caps_deg']
                or payload['counterfactual_result']['domain_randomization']!=old_payload['counterfactual_result']['domain_randomization']):
            raise ValueError('Changed trajectory acceptance / context')
        if payload['execution_mode']!='kinematic' or payload['physics_steps']!=0:raise ValueError('Wrong backend')
        for key,value in old_payload['standard_metrics'].items():
            if abs(payload['standard_metrics'][key]-value)>1e-10:raise ValueError('Changed historical kinematic metric')
        if payload['release_statistics']!=old_payload['release_statistics']:
            raise ValueError('Changed legacy directional release evidence')
        clearance=payload['robot_table_clearance']['distribution']['minimum_m']
        if not raw['trajectory_complete'] or not raw['success'] or clearance<.005:raise ValueError('Unsafe source replay')
        angular=payload['rotation_release']
        if angular is None or angular['whole_episode_release_deg'] is None:
            raise ValueError('No full geometric release metric')
        if angular['sampling_stride']!=1:raise ValueError('Sparse metric is not a formal label')
        path=trial_file(config,row['pre_caps_deg'])
        points.append(dict(index=row['index'],success=raw['success'],trajectory_complete=raw['trajectory_complete'],
            velocity_rad_s=raw['velocity_rad_s'],metrics=payload['standard_metrics'],
            minimum_clearance_mm=clearance*1000,pre_caps_deg=raw['pre_caps_deg'],post_caps_deg=raw['post_caps_deg'],
            release_deg=angular['whole_episode_release_deg'],stage_rotation_release=angular['subtasks'],
            envelope_release_deg=sum(sum(payload['release_statistics'][s]['peak_directional_deg']) for s in ('pregrasp','postgrasp')),
            raw_trial_path=str(path.resolve()),raw_trial_sha256=sha(path),
            source_raw_trial_path=row['raw_trial_path'],source_raw_trial_sha256=row['raw_trial_sha256']))
        write_json(Path(case['config']['root'])/'progress.json',dict(completed=len(points),total=len(case['rows'])))
    reference=case['reference_velocity_rad_s'];best=select_score(points,0,reference);curves=[]
    for weight in WEIGHTS:
        selected=select_score(points,weight,reference)
        old_selected=select_score(points,weight,reference,'envelope_release_deg')
        saved=best['release_deg']-selected['release_deg']
        curves.append(dict(weight=weight,selected_index=selected['index'],legacy_selected_index=old_selected['index'],
            metric_changes_selection=selected['index']!=old_selected['index'],
            selected_joint_score=joint_tolerance_score(selected['velocity_rad_s'],selected['release_deg'],
                velocity_reference_rad_s=reference,release_weight=weight),
            velocity_degradation_pct=100*(selected['velocity_rad_s']/best['velocity_rad_s']-1),
            release_saved_deg=saved,release_reduction_pct=100*saved/best['release_deg'] if best['release_deg']>.001 else None,
            selected=selected))
    result=dict(case=case['case'],task_id=case['task_id'],seed=case['seed'],complete=True,points=points,
        best_velocity=best,reference_velocity_rad_s=reference,curves=curves)
    write_json(Path(case['config']['root'])/'report.json',result)
    print(dict(case=case['case'],replayed=len(points),best_release_deg=best['release_deg']),flush=True)
    return result


def summarize(results):
    summary=[]
    for weight in WEIGHTS:
        rows=[next(r for r in c['curves'] if r['weight']==weight) for c in results]
        gaps=[r['velocity_degradation_pct'] for r in rows]
        reductions=[r['release_reduction_pct'] for r in rows if r['release_reduction_pct'] is not None]
        summary.append(dict(weight=weight,changed_labels=sum(r['selected_index']!=c['best_velocity']['index'] for r,c in zip(rows,results)),
            changed_by_metric=sum(r['metric_changes_selection'] for r in rows),
            mean_velocity_degradation_pct=float(np.mean(gaps)),p95_velocity_degradation_pct=float(np.percentile(gaps,95)),
            max_velocity_degradation_pct=max(gaps),mean_release_reduction_pct=float(np.mean(reductions)) if reductions else None,
            mean_absolute_release_saved_deg=float(np.mean([r['release_saved_deg'] for r in rows])),
            meaningful_release_reductions=sum(r['release_saved_deg']>=1 and r['release_reduction_pct'] is not None and r['release_reduction_pct']>=20 for r in rows),
            calibration_acceptable=max(gaps)<=1. and float(np.percentile(gaps,95))<=.5))
    accepted=[r for r in summary if r['calibration_acceptable'] and r['weight']>0]
    recommendation=max(accepted,key=lambda r:r['weight'])['weight'] if accepted else 0.
    return dict(curves=summary,provisional_release_weight=recommendation,
        weight_selection='largest tested weight with p95 speed loss <=0.5% and max <=1%; calibration only')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=5);args=parser.parse_args(argv)
    if args.workers<1:parser.error('Positive workers required')
    os.environ.update(_THREAD_ENV);output=args.output.resolve();manifest=prepare(args.source,output)
    print(dict(cases=[c['case'] for c in manifest['cases']],trials=manifest['planned_trials']),flush=True)
    started=time.monotonic();results=[];errors=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_case,(case,manifest)):case for case in manifest['cases']}
        for future in as_completed(futures):
            case=futures[future]
            try:results.append(future.result())
            except Exception as error:
                entry=dict(case=case['case'],error=f'{type(error).__name__}: {error}');errors.append(entry)
                write_json(Path(case['config']['root'])/'runtime_error.json',entry)
    results.sort(key=lambda c:c['case']);complete=len(results)==10 and not errors
    result=dict(complete=complete,errors=errors,cases=results,elapsed_seconds=time.monotonic()-started,
        **(summarize(results) if complete else {}))
    write_json(output/'summary.json',result)
    if not complete:raise RuntimeError('Incomplete calibration; raw checkpoints saved')
    write_json(output/'completion.json',dict(complete=True,cases=10,trials=manifest['planned_trials'],
        manifest_sha256=sha(output/'manifest.json'),summary_sha256=sha(output/'summary.json'),physics_steps=0,shutdown=False))
    print({k:v for k,v in result.items() if k!='cases'},flush=True)


if __name__=='__main__':main()
