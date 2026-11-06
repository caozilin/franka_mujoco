"""Fifth formulation: V/R composite constrained EI on the frozen full30 PRE60."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
from statistics import mean
import time

from tasktol.data.annotation_io import write_json
from benchmark_full30_pre_joint60 import comparison, improvement_counts
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_t1_small import add_joint_score, observe
from benchmark_paper_cbo import environment_manifest, pack, unpack
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import digest, read, sha
from benchmark_three_model_uncensored import full_table_failure
from continuous_split_joint_t1_search import ContinuousSplitJointT1Search, pre_post_peaks

SOURCE = Path('analysis_results/full30_pre_joint60_extra16_20261014')
OUTPUT = Path('analysis_results/split_V_R_pre60_extra16_20261014')
PROTOCOL = Path('experiment_records/2026-10-14_split_V_R_pre60/protocol_zh.md')
BUDGETS = (0,4,8,12,16)


def scored(row, reference, weight):
    if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
        raise ValueError('Changed source/raw trajectory')
    raw = read(row['raw_trial_path']); payload = raw['rollout']
    if payload['execution_mode'] != 'kinematic' or payload['physics_steps'] != 0:
        raise ValueError('Require existing formal pure-kinematic trajectory')
    peaks = pre_post_peaks(payload['rotation_release'], row['trajectory_complete'])
    return add_joint_score(dict(row, **peaks), reference, weight)


def prepare(source, output):
    source, output = source.resolve(),output.resolve()
    old, done = read(source/'manifest.json'),read(source/'completion.json')
    if (not done['complete'] or done['cases']!=60 or
        done['manifest_sha256']!=sha(source/'manifest.json') or
        done['summary_sha256']!=sha(source/'summary.json') or
        old['backend_code_sha256']!=code_fingerprint() or
        any(sha(p)!=h for p,h in old['code_sha256'].items())):
        raise ValueError('Require frozen completed direct-J full30 experiment')
    reports = {r['case']:r for r in read(source/'summary.json')['cases']}; cases = []
    for original in old['cases']:
        report = reports[original['case']]
        if sha(report['search']['search_path'])!=report['search']['search_sha256']:
            raise ValueError('Changed direct-J search')
        if original['config']['semantic_subtask_count']!=1:
            raise ValueError('This paired cohort must have one semantic subtask')
        config = dict(original['config'],root=str(output/'cases'/original['case']/'oracle'))
        config.pop('config_sha256'); config['config_sha256'] = digest(config)
        immutable_json(Path(config['root'])/'base_config.json',config)
        initial_path = Path(original['config']['root']).parent/'common_initials.json'
        initial = read(initial_path)
        rows = [scored(r,report['reference_velocity_rad_s'],old['settings']['release_weight'])
            for r in initial['observations']]
        for a,b in zip(rows,initial['observations']):
            if a['rotation_release_deg'] is not None and abs(a['rotation_release_deg']-b['rotation_release_deg'])>1e-12:
                raise ValueError('Paired release definition changed beyond floating precision')
        initial = dict(initial,observations=rows,release_definition='max over PRE + max over POST actual SO3 angle')
        immutable_json(output/'cases'/original['case']/'common_initials.json',initial)
        cases.append(dict(original,config=config,source_initial_path=str(initial_path.resolve()),
            source_initial_sha256=sha(initial_path),source_direct_result=report,
            source_search_path=report['search']['search_path'],source_search_sha256=report['search']['search_sha256']))
    paths = set(old['code_sha256'])|{__file__,'continuous_split_joint_t1_search.py'}
    manifest = dict(cases=cases,settings=old['settings'],source=str(source),
        source_manifest_sha256=sha(source/'manifest.json'),source_summary_sha256=sha(source/'summary.json'),
        source_completion_sha256=sha(source/'completion.json'),backend_code_sha256=code_fingerprint(),
        code_sha256={p:sha(p) for p in sorted(paths)},protocol_sha256=sha(PROTOCOL),
        environment=environment_manifest(Path(old['settings']['cache'])),
        method='T5_split_V_R',models=['velocity GP','release GP','kinematic classifier','clearance GP'],
        scope='same PRE full30 domain, POST, initials, search seed, extra16 as direct-J baseline',
        objective='CEI of V/V_ref + .03*(PRE maximum actual SO3 angle + POST maximum actual SO3 angle)/30deg',
        inference='independent V/R outputs; exact conditional Gaussian scalarization; author hyperstate averaging',
        initial_queries=old['initial_queries'],adaptive_queries=old['adaptive_queries'],shutdown=False)
    immutable_json(output/'manifest.json',manifest)
    return manifest


def audit(case,state,initial,manifest):
    rows = state['observations']; n0 = len(initial['observations'])
    if len(rows)!=n0+16 or [r['pre_caps_deg'] for r in rows[:n0]]!=case['design']['initial_caps_deg']:
        raise ValueError('Changed initial sequence or extra16 budget')
    witness = read(case['scene_witness_path'])['rollout']['counterfactual_result']['domain_randomization']
    for row in rows:
        expected = scored(row,initial['reference_velocity_rad_s'],manifest['settings']['release_weight'])
        if any(row[k]!=expected[k] for k in ('rotation_release_deg','pre_peak_release_deg',
                'post_peak_release_deg','joint_score','observed_joint_score')):
            raise ValueError('Wrong physical release/scalar objective')
        raw = read(row['raw_trial_path'])
        if (raw['pre_caps_deg']!=row['pre_caps_deg'] or raw['post_caps_deg']!=case['config']['fixed_post_caps_deg'] or
            raw['success']!=row['success'] or raw['rollout']['counterfactual_result']['domain_randomization']!=witness or
            any(not 0<=v<=u<=30 for v,u in zip(row['pre_caps_deg'],case['design']['maximum_caps_deg']))):
            raise ValueError('Wrong trajectory, scene, or search bounds')
        if row['success'] and (not row['trajectory_complete'] or row['minimum_clearance_m']<.005):
            raise ValueError('Unsafe selected point')
    for d in state['diagnostics']:
        prefix = rows[:d['after_queries']]
        expected = {r['index'] for r in prefix if r['success'] or full_table_failure(r)}
        if (set(d['objective_indices'])!=expected or set(d['velocity_indices'])!=expected or
            set(d['release_indices'])!=expected or
            set(d['clearance_indices'])!={r['index'] for r in prefix if r['trajectory_complete']} or
            set(d['solver_indices'])!={r['index'] for r in prefix if r['solver_pass'] is not None} or
            d['qualified_incumbent']!=min((r['joint_score'] for r in prefix if r['success']),default=None)):
            raise ValueError('Invalid composite acquisition training/target')


def run_case(job):
    case,manifest = job; settings = manifest['settings']; root = Path(case['config']['root']).parent
    initial = read(root/'common_initials.json'); identity = digest(dict(case=case,settings=settings,
        code=manifest['code_sha256'],initial=digest(initial)))
    if (code_fingerprint()!=manifest['backend_code_sha256'] or
        any(sha(p)!=h for p,h in manifest['code_sha256'].items()) or
        sha(case['source_search_path'])!=case['source_search_sha256'] or
        sha(case['source_initial_path'])!=case['source_initial_sha256']):
        raise ValueError('Changed frozen code/source')
    path = root/'search.json'
    if (root/'report.json').exists():
        saved = read(root/'report.json')
        if saved['configuration_sha256']!=identity or saved['search_sha256']!=sha(path):
            raise ValueError('Changed completed split search')
        audit(case,unpack(read(path)['state']),initial,manifest); return saved
    state = None; timings = []
    if path.exists():
        saved = read(path)
        if saved['configuration_sha256']!=identity: raise ValueError('Changed split checkpoint')
        state,timings = unpack(saved['state']),saved['query_timings']
        for row in state['observations']: scored(row,initial['reference_velocity_rad_s'],settings['release_weight'])
    search = ContinuousSplitJointT1Search(case['design']['maximum_caps_deg'],case['search_seed'],
        initial_caps=case['design']['initial_caps_deg'],state=state,cache=Path(settings['cache']),
        burnin=settings['burnin'],mcmc_iters=settings['mcmc_iters'],sobol_points=settings['sobol_points'],
        restarts=settings['restarts'],optimizer_maxiter=settings['optimizer_maxiter'],
        duplicate_tolerance=settings['duplicate_tolerance'],velocity_reference_rad_s=initial['reference_velocity_rad_s'],
        release_weight=settings['release_weight'])
    n0 = len(initial['observations'])
    while len(search.state['observations'])<n0+16:
        caps = search.ask(); count = len(search.state['observations'])
        if count<n0: row,timing = dict(initial['observations'][count]),dict(feedback_seconds=0.,cache_hit=True)
        else:
            row,timing = observe(case,caps)
            row = scored(row,initial['reference_velocity_rad_s'],settings['release_weight'])
        search.tell_outcome(caps,row)
        search.state['observations'][-1].update({k:v for k,v in row.items() if k!='index'})
        timings.append(dict(query=count+1,**search.last_timing,**timing))
        write_json(path,dict(configuration_sha256=identity,state=pack(search.state),query_timings=timings))
        if count>=n0 and (count-n0+1)%4==0: print(dict(case=case['case'],extra=count-n0+1),flush=True)
    audit(case,search.state,initial,manifest)
    old = [scored(r,initial['reference_velocity_rad_s'],settings['release_weight'])
        for r in unpack(read(case['source_search_path'])['state'])['observations']]
    curves = []
    for budget in BUDGETS:
        choose = lambda rows:min((r for r in rows if r['success']),key=lambda r:(r['joint_score'],r['rotation_release_deg'],r['index']))
        new_best,old_best = choose(search.state['observations'][:n0+budget]),choose(old[:n0+budget])
        curves.append(dict(extra_budget=budget,best=new_best,direct_J_best=old_best,**comparison(new_best,old_best)))
    report = dict(case=case['case'],task_id=case['task_id'],seed=case['seed'],complete=True,
        configuration_sha256=identity,search_path=str(path.resolve()),search_sha256=sha(path),
        initial_queries=n0,adaptive_queries=16,queries=n0+16,
        failed_queries=sum(not r['success'] for r in search.state['observations']),
        failure_reasons=dict(Counter(r['reason'] for r in search.state['observations'] if not r['success'])),
        curves=curves,best_after=curves[-1]['best'],direct_J_best=curves[-1]['direct_J_best'],
        fit_seconds=sum(t['fit_seconds'] for t in timings),acquisition_seconds=sum(t['acquisition_seconds'] for t in timings),
        feedback_seconds=sum(t['feedback_seconds'] for t in timings),**comparison(curves[-1]['best'],curves[-1]['direct_J_best']))
    write_json(root/'report.json',report)
    print(dict(case=case['case'],complete=True,J_gain=report['J_improvement_pct']),flush=True); return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=10);parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args(argv)
    if args.workers<1: parser.error('Positive worker count required')
    os.environ.update(_THREAD_ENV);output = args.output.resolve();manifest = prepare(args.source,output)
    if args.prepare_only: return
    if (output/'completion.json').exists():
        done = read(output/'completion.json')
        if done['manifest_sha256']!=sha(output/'manifest.json') or done['summary_sha256']!=sha(output/'summary.json'):
            raise ValueError('Changed completed summary')
        for c in manifest['cases']: run_case((c,manifest))
        print(dict(complete=True,resumed_without_new_replays=True),flush=True);return
    start = time.monotonic();reports = [];errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_case,(c,manifest)):c for c in manifest['cases']}
        for future in as_completed(jobs):
            try: reports.append(future.result())
            except Exception as error:
                entry = dict(case=jobs[future]['case'],error=f'{type(error).__name__}: {error}')
                errors.append(entry);print(entry,flush=True)
            write_json(output/'progress.json',dict(completed=len(reports),total=60,errors=errors,
                elapsed_seconds=time.monotonic()-start))
    complete = len(reports)==60 and not errors;reports.sort(key=lambda r:r['case'])
    result = dict(complete=complete,cases=reports,errors=errors,elapsed_seconds=time.monotonic()-start)
    if complete:
        result.update(comparison=improvement_counts([r['J_improvement_pct'] for r in reports]),
            mean_velocity_improvement_pct=mean(r['velocity_improvement_pct'] for r in reports),
            mean_release_change_deg=mean(r['release_change_deg'] for r in reports),
            total_queries=sum(r['queries'] for r in reports),failed_queries=sum(r['failed_queries'] for r in reports),
            fit_seconds=sum(r['fit_seconds'] for r in reports),acquisition_seconds=sum(r['acquisition_seconds'] for r in reports),
            tasks=[dict(task_id=task,**improvement_counts([r['J_improvement_pct'] for r in reports if r['task_id']==task]))
                for task in sorted({r['task_id'] for r in reports})],
            curves=[dict(extra_budget=b,**improvement_counts([r['curves'][i]['J_improvement_pct'] for r in reports]))
                for i,b in enumerate(BUDGETS)])
    write_json(output/'summary.json',result)
    if not complete:raise RuntimeError('Incomplete split experiment; checkpoints saved')
    write_json(output/'completion.json',dict(complete=True,cases=60,manifest_sha256=sha(output/'manifest.json'),
        summary_sha256=sha(output/'summary.json'),physics_steps=0,shutdown=False))
    print({k:v for k,v in result.items() if k not in ('cases','tasks')},flush=True)


if __name__=='__main__':main()
