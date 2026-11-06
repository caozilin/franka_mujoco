"""Fifth BO arm T2 versus T1 on held-out cases from the frozen 60-seed cohort.

Paired unrounded continuous domains, endpoint initials and 16 adaptive queries.
All evaluations use the shared formal pure-kinematic backend, not a new loop.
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
from benchmark_paper_cbo import environment_manifest,pack,unpack
from benchmark_post_then_pre_clearance import immutable_json,trial_file
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_clearance_compare import rich_row
from benchmark_stage_joint_search import read,sha,digest
from benchmark_three_model_cbo import solver_outcome
from benchmark_three_model_uncensored import full_table_failure
from continuous_joint_t1_search import ContinuousJointT1Search
from continuous_t1_search import ContinuousT1Search,CONTINUOUS_CACHE
from continuous_tolerance_design import continuous_initial_design
from tasktol.tolerance.metrics import joint_tolerance_score

SOURCE=Path('analysis_results/continuous_t1_60_extra16_20261013')
CALIBRATION=Path('analysis_results/so3_release_joint_small_20261013')
OUTPUT=Path('analysis_results/joint_t1_fifth_heldout10_extra16_20261013')
PROTOCOL=Path('experiment_records/2026-10-13_joint_t1_fifth/protocol_zh.md')
ARMS=('t1','t2')
BUDGETS=(0,4,8,12,16)
CODE_PATHS=(__file__,'continuous_joint_t1_search.py','continuous_t1_search.py',
    'continuous_tolerance_design.py','benchmark_paper_cbo.py','benchmark_paper_cbo_clearance_only.py',
    'benchmark_paper_cbo_ablation.py','benchmark_three_model_cbo.py','benchmark_three_model_uncensored.py',
    'tasktol/tolerance/metrics.py','benchmark_custom_layout_pre_grid.py')


def select_cases(cases,excluded,cohort='heldout10'):
    if cohort=='all60':return sorted(cases,key=lambda c:c['case'])
    chosen=[]
    for task in sorted({c['task_id'] for c in cases}):
        available=[c for c in cases if c['task_id']==task and c['case'] not in excluded]
        if not available:raise ValueError('No weight-calibration holdout for task')
        chosen.append(min(available,key=lambda c:(-c['design']['effective_dimensions'],
            -c['design']['grid_point_count'],c['case'])))
    return chosen


def add_joint_score(row,reference,weight):
    if row['trajectory_complete']:
        score=joint_tolerance_score(row['observed_velocity_rad_s'],row['rotation_release_deg'],
            velocity_reference_rad_s=reference,release_weight=weight)
    else:score=None
    return dict(row,observed_joint_score=score,joint_score=score if row['success'] else None)


def prepare(source,output,cohort,budget,weight):
    source,output=source.resolve(),output.resolve()
    old=read(source/'manifest.json');done=read(source/'completion.json')
    if (not done['complete'] or done['cases']!=60 or done['manifest_sha256']!=sha(source/'manifest.json')
            or done['comparison_sha256']!=sha(source/'comparison.json')):
        raise ValueError('Changed/incomplete 60-case T1 source')
    calibrated=read(CALIBRATION/'manifest.json');cal_done=read(CALIBRATION/'completion.json')
    if (not cal_done['complete'] or cal_done['manifest_sha256']!=sha(CALIBRATION/'manifest.json')
            or cal_done['summary_sha256']!=sha(CALIBRATION/'summary.json')):
        raise ValueError('Changed calibration source')
    excluded={c['case'] for c in calibrated['cases']}
    chosen=select_cases(old['cases'],excluded,cohort);cases=[]
    for case in chosen:
        label=read(Path(case['config']['root']).parent/'selection.json')
        if sha(label['search_path'])!=label['search_sha256']:raise ValueError('Changed historical trace')
        state=read(label['search_path'])['state'];zero=state['observations'][0]
        if sha(zero['raw_trial_path'])!=zero['raw_trial_sha256']:raise ValueError('Changed initial scene witness')
        config=dict(case['config'],root=str(output/'cases'/case['case']/'oracle'),code_sha256=code_fingerprint())
        config.pop('config_sha256');config['config_sha256']=digest(config)
        immutable_json(Path(config['root'])/'base_config.json',config)
        cases.append(dict(case=case['case'],task_id=case['task_id'],seed=case['seed'],group=case['group'],
            config=config,design=continuous_initial_design(case['design']['measured_peak_directional_deg'],config['stage_mask']),
            search_seed=case['search_seed'],calibration_case=case['case'] in excluded,
            source_search_path=label['search_path'],source_search_sha256=label['search_sha256'],
            scene_witness_path=zero['raw_trial_path'],scene_witness_sha256=zero['raw_trial_sha256']))
    settings=dict(old['settings'],additional_budget=budget,release_weight=weight,release_scale_deg=30.)
    manifest=dict(cases=cases,cohort=cohort,source=str(source),source_manifest_sha256=sha(source/'manifest.json'),
        source_completion_sha256=sha(source/'completion.json'),calibration_completion_sha256=sha(CALIBRATION/'completion.json'),
        settings=settings,backend_code_sha256=code_fingerprint(),code_sha256={p:sha(p) for p in CODE_PATHS},
        protocol_sha256=sha(PROTOCOL),environment=environment_manifest(CONTINUOUS_CACHE),
        arms=dict(t1='original velocity GP + kinematic solvability + continuous clearance',
            t2='fifth arm: joint V+SO3 GP + unchanged T1 constraints/retained full-table objectives'),
        boundary='raw full30 peaks, no ceil, capped at30; paired fresh T1 baseline',
        initial='same 0/max/single-max/single-zero corners; no adaptive historical warmstart',
        reference='complete common PRE-zero velocity; else earliest complete common initial velocity; frozen before BO',
        shutdown=False)
    immutable_json(output/'manifest.json',manifest)
    return manifest


def observe(case,caps):
    config=point_config(case['config'],caps)
    immutable_json(Path(config['root'])/'base_config.json',config)
    path=trial_file(config,caps);hit=path.exists();start=time.monotonic()
    raw=run_trial(config,caps,retry_runtime_errors=True);seconds=time.monotonic()-start
    if raw['runtime_error']:raise RuntimeError(raw['error'])
    if (raw['config_sha256']!=config['config_sha256'] or raw['pre_caps_deg']!=caps
            or raw['post_caps_deg']!=case['config']['fixed_post_caps_deg']):raise ValueError('Wrong oracle context')
    scene=read(case['scene_witness_path'])['rollout']['counterfactual_result']['domain_randomization']
    payload=raw['rollout']
    if payload['counterfactual_result']['domain_randomization']!=scene:raise ValueError('Changed initialization/nominal branch')
    keys=('point_key','pre_caps_deg','post_caps_deg','success','task_success','reason','velocity_rad_s','trajectory_complete')
    row=solver_outcome(rich_row({k:raw[k] for k in keys},raw),raw)
    angular=payload['rotation_release'];release=angular['whole_episode_release_deg']
    if angular['sampling_stride']!=1 or (release is not None)!=row['trajectory_complete']:
        raise ValueError('Partial or sparse SO3 trajectory entered joint objective')
    if row['trajectory_complete'] and (not math.isfinite(release) or release<0):raise ValueError('Invalid geometric release')
    row.update(rotation_release_deg=release,stage_rotation_release=angular['subtasks'],
        raw_trial_path=str(path.resolve()),raw_trial_sha256=sha(path),point_config_sha256=config['config_sha256'])
    return row,dict(feedback_seconds=seconds,cache_hit=hit)


def common_initials(case,settings):
    path=Path(case['config']['root']).parent/'common_initials.json'
    if path.exists():
        initial=read(path)
        if initial['design_sha256']!=digest(case['design']):raise ValueError('Changed common initial design')
        for row in initial['observations']:
            if sha(row['raw_trial_path'])!=row['raw_trial_sha256']:raise ValueError('Changed common initial raw')
        return initial
    rows=[];timings=[]
    for caps in case['design']['initial_caps_deg']:
        row,timing=observe(case,caps);rows.append(row);timings.append(timing)
    complete=[(i,r) for i,r in enumerate(rows) if r['trajectory_complete'] and r['observed_velocity_rad_s']>0]
    if not complete:raise ValueError('No complete initial velocity reference')
    reference_index,reference_row=complete[0];reference=reference_row['observed_velocity_rad_s']
    initial=dict(design_sha256=digest(case['design']),reference_velocity_rad_s=reference,
        reference_initial_index=reference_index,reference_pre_caps_deg=reference_row['pre_caps_deg'],
        observations=[add_joint_score(r,reference,settings['release_weight']) for r in rows],timings=timings)
    immutable_json(path,initial)
    return initial


def audit(case,arm,state,initial,manifest):
    observations=state['observations'];n0=len(initial['observations'])
    if len(observations)!=n0+manifest['settings']['additional_budget']:
        raise ValueError('Wrong logical query budget')
    if [o['pre_caps_deg'] for o in observations[:n0]]!=case['design']['initial_caps_deg']:
        raise ValueError('Changed paired initial sequence')
    for row in observations:
        if sha(row['raw_trial_path'])!=row['raw_trial_sha256']:raise ValueError('Changed observation raw')
        raw=read(row['raw_trial_path']);physical=raw['rollout']
        expected=add_joint_score(dict(row),initial['reference_velocity_rad_s'],manifest['settings']['release_weight'])
        if any(row[k]!=expected[k] for k in ('joint_score','observed_joint_score')):
            raise ValueError('Joint score disagrees with frozen parameters')
        if (raw['pre_caps_deg']!=row['pre_caps_deg'] or raw['post_caps_deg']!=row['post_caps_deg']
                or raw['success']!=row['success'] or raw['velocity_rad_s']!=row['velocity_rad_s']
                or row['rotation_release_deg']!=physical['rotation_release']['whole_episode_release_deg']):
            raise ValueError('Wrong oracle record')
        if row['success'] and (not row['trajectory_complete'] or row['minimum_clearance_m']<.005):
            raise ValueError('Unsafe label')
        if any(not 0<=v<=m<=30 for v,m in zip(row['pre_caps_deg'],case['design']['maximum_caps_deg'])):
            raise ValueError('Search exceeded raw fixed domain')
    for d in state['diagnostics']:
        prefix=observations[:d['after_queries']]
        allowed={r['index'] for r in prefix if r['success'] or full_table_failure(r)}
        if (set(d['objective_indices'])!=allowed or
                set(d['clearance_indices'])!={r['index'] for r in prefix if r['trajectory_complete']} or
                set(d['solver_indices'])!={r['index'] for r in prefix if r['solver_pass'] is not None}):
            raise ValueError('Future or partial observations entered GP')
        key='joint_score' if arm=='t2' else 'velocity_rad_s'
        incumbent=min((r[key] for r in prefix if r['success']),default=None)
        if d['qualified_incumbent']!=incumbent or d['objective_name']!=key:
            raise ValueError('Wrong EI objective or unsafe incumbent')


def run_arm(case,arm,initial,manifest):
    settings=manifest['settings'];root=Path(case['config']['root']).parent/arm
    path=root/'search.json';reference=initial['reference_velocity_rad_s']
    identity=dict(arm=arm,case=case['case'],settings=settings,design_sha256=digest(case['design']),
        initial_sha256=digest(initial),source_search_sha256=case['source_search_sha256'],
        backend_code_sha256=manifest['backend_code_sha256'],code_sha256=manifest['code_sha256'])
    state=None;timings=[]
    if path.exists():
        saved=read(path)
        if saved['configuration_sha256']!=digest(identity):raise ValueError('Changed search checkpoint')
        state=unpack(saved['state']);timings=saved['query_timings']
        for row in state['observations']:
            if sha(row['raw_trial_path'])!=row['raw_trial_sha256']:raise ValueError('Changed cached observed raw')
    cls=ContinuousJointT1Search if arm=='t2' else ContinuousT1Search
    extra=dict(velocity_reference_rad_s=reference,release_weight=settings['release_weight']) if arm=='t2' else {}
    search=cls(case['design']['maximum_caps_deg'],case['search_seed'],
        initial_caps=case['design']['initial_caps_deg'],state=state,cache=Path(settings['cache']),
        burnin=settings['burnin'],mcmc_iters=settings['mcmc_iters'],sobol_points=settings['sobol_points'],
        restarts=settings['restarts'],optimizer_maxiter=settings['optimizer_maxiter'],
        duplicate_tolerance=settings['duplicate_tolerance'],**extra)
    n0=len(initial['observations']);budget=n0+settings['additional_budget']
    while len(search.state['observations'])<budget:
        caps=search.ask();count=len(search.state['observations'])
        if count<n0:
            row=dict(initial['observations'][count]);timing=dict(feedback_seconds=0.,cache_hit=True,source='common_initial')
        else:
            raw_row,timing=observe(case,caps)
            row=add_joint_score(raw_row,reference,settings['release_weight'])
        search.tell_outcome(caps,row)
        search.state['observations'][-1].update({k:v for k,v in row.items() if k!='index'})
        timings.append(dict(query=count+1,**search.last_timing,**timing))
        write_json(path,dict(configuration=identity,configuration_sha256=digest(identity),
            state=pack(search.state),query_timings=timings))
        if count>=n0 and (count-n0+1)%4==0:
            print(dict(case=case['case'],arm=arm,adaptive=count-n0+1),flush=True)
    audit(case,arm,search.state,initial,manifest)
    points=search.state['observations'];qualified=[r for r in points if r['success']]
    if not qualified:raise ValueError('No qualified search result')
    best_velocity=min(qualified,key=lambda r:(r['velocity_rad_s'],r['rotation_release_deg'],r['index']))
    best_joint=min(qualified,key=lambda r:(r['joint_score'],r['rotation_release_deg'],r['velocity_rad_s'],r['index']))
    result=dict(case=case['case'],arm=arm,initial_queries=n0,adaptive_queries=settings['additional_budget'],
        queries=len(points),failed_queries=sum(not r['success'] for r in points),
        best_velocity=best_velocity,best_joint=best_joint,
        selected=best_joint if arm=='t2' else best_velocity,
        search_path=str(path.resolve()),search_sha256=sha(path),
        fit_seconds=sum(t['fit_seconds'] for t in timings),acquisition_seconds=sum(t['acquisition_seconds'] for t in timings),
        objective_failure_indices=sorted({i for d in search.state['diagnostics'] for i in d['added_clearance_indices']}))
    write_json(root/'selection.json',result)
    return result


def compare_case(case,arms,initial):
    histories={arm:unpack(read(result['search_path'])['state']) for arm,result in arms.items()}
    n0=len(initial['observations']);curves=[]
    for budget in BUDGETS:
        chosen={}
        for arm,state in histories.items():
            rows=[r for r in state['observations'][:n0+budget] if r['success']]
            chosen[arm]=min(rows,key=lambda r:(r['joint_score'],r['rotation_release_deg'],r['index']))
        a,b=chosen['t1'],chosen['t2']
        curves.append(dict(extra_budget=budget,t1_joint_score=a['joint_score'],t2_joint_score=b['joint_score'],
            t2_joint_improvement_pct=100*(1-b['joint_score']/a['joint_score'])))
    speed=arms['t1']['best_velocity'];posthoc=arms['t1']['best_joint'];new=arms['t2']['best_joint']
    return dict(case=case['case'],task_id=case['task_id'],seed=case['seed'],calibration_case=case['calibration_case'],
        reference_velocity_rad_s=initial['reference_velocity_rad_s'],curves=curves,arms=arms,
        t2_joint_improvement_vs_posthoc_pct=100*(1-new['joint_score']/posthoc['joint_score']),
        t2_joint_improvement_vs_speed_selection_pct=100*(1-new['joint_score']/speed['joint_score']),
        t2_velocity_change_vs_t1_speed_pct=100*(new['velocity_rad_s']/speed['velocity_rad_s']-1),
        t2_release_reduction_vs_t1_speed_pct=100*(1-new['rotation_release_deg']/speed['rotation_release_deg']) if speed['rotation_release_deg']>.001 else None,
        t2_absolute_release_saved_deg=speed['rotation_release_deg']-new['rotation_release_deg'])


def run_case(job):
    case,manifest=job
    if (code_fingerprint()!=manifest['backend_code_sha256']
            or any(sha(p)!=h for p,h in manifest['code_sha256'].items())):raise ValueError('Frozen code changed')
    initial=common_initials(case,manifest['settings'])
    arms={arm:run_arm(case,arm,initial,manifest) for arm in ARMS}
    left=unpack(read(arms['t1']['search_path'])['state']);right=unpack(read(arms['t2']['search_path'])['state'])
    if left['clearance_normalization']!=right['clearance_normalization']:
        raise ValueError('Unpaired clearance anchors')
    report=compare_case(case,arms,initial)
    write_json(Path(case['config']['root']).parent/'report.json',report)
    print(dict(case=case['case'],complete=True,joint_improvement_pct=report['t2_joint_improvement_vs_posthoc_pct']),flush=True)
    return report


def summarize(cases):
    eps=1e-9;improvements=[c['t2_joint_improvement_vs_posthoc_pct'] for c in cases]
    return dict(joint_vs_t1_posthoc=dict(wins=sum(v>eps for v in improvements),ties=sum(abs(v)<=eps for v in improvements),
        losses=sum(v<-eps for v in improvements),mean_improvement_pct=float(np.mean(improvements))),
        joint_vs_t1_speed_mean_improvement_pct=float(np.mean([c['t2_joint_improvement_vs_speed_selection_pct'] for c in cases])),
        mean_velocity_change_vs_t1_speed_pct=float(np.mean([c['t2_velocity_change_vs_t1_speed_pct'] for c in cases])),
        max_velocity_degradation_vs_t1_speed_pct=max(c['t2_velocity_change_vs_t1_speed_pct'] for c in cases),
        mean_absolute_release_saved_deg=float(np.mean([c['t2_absolute_release_saved_deg'] for c in cases])),
        mean_release_reduction_pct=float(np.mean([c['t2_release_reduction_vs_t1_speed_pct'] for c in cases if c['t2_release_reduction_vs_t1_speed_pct'] is not None])),
        total_queries={arm:sum(c['arms'][arm]['queries'] for c in cases) for arm in ARMS},
        total_failed_queries={arm:sum(c['arms'][arm]['failed_queries'] for c in cases) for arm in ARMS})


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--cohort',choices=('heldout10','all60'),default='heldout10')
    parser.add_argument('--workers',type=int,default=5);parser.add_argument('--extra-budget',type=int,default=16)
    parser.add_argument('--release-weight',type=float,default=.03);args=parser.parse_args(argv)
    if args.workers<1 or args.extra_budget!=16 or not math.isfinite(args.release_weight) or args.release_weight<0:
        parser.error('Positive workers, fixed paired extra16 and nonnegative finite weight required')
    os.environ.update(_THREAD_ENV);output=args.output.resolve()
    manifest=prepare(args.source,output,args.cohort,args.extra_budget,args.release_weight)
    print(dict(cases=[c['case'] for c in manifest['cases']],arms=list(ARMS),extra_budget=16),flush=True)
    started=time.monotonic();cases=[];errors=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_case,(c,manifest)):c for c in manifest['cases']}
        for future in as_completed(futures):
            case=futures[future]
            try:cases.append(future.result())
            except Exception as error:
                entry=dict(case=case['case'],error=f'{type(error).__name__}: {error}');errors.append(entry)
                write_json(Path(case['config']['root']).parent/'runtime_error.json',entry)
    cases.sort(key=lambda c:c['case']);complete=len(cases)==len(manifest['cases']) and not errors
    result=dict(complete=complete,cases=cases,errors=errors,elapsed_seconds=time.monotonic()-started,
        **(summarize(cases) if complete else {}))
    write_json(output/'summary.json',result)
    if not complete:raise RuntimeError('Incomplete fifth-arm experiment; checkpoints saved')
    write_json(output/'completion.json',dict(complete=True,cases=len(cases),runs=2*len(cases),
        manifest_sha256=sha(output/'manifest.json'),summary_sha256=sha(output/'summary.json'),physics_steps=0,shutdown=False))
    print({k:v for k,v in result.items() if k!='cases'},flush=True)


if __name__=='__main__':main()
