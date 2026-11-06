"""Paired continuous/discrete T1 PRE search on 60 frozen cohort cases.

All fresh evaluations call run_trial -> maintained formal backend. The old
discrete adaptive trace is a comparator, never a continuous-model warm start.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
import hashlib
import math
import os
from pathlib import Path
import random
from statistics import mean
import time

from tasktol.data.annotation_io import write_json
from benchmark_custom_layout_pre_grid import run_trial
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import environment_manifest, pack, unpack, stable_seed
from benchmark_post_then_pre_clearance import immutable_json, best_observation, trial_file
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_clearance_compare import rich_row
from benchmark_stage_joint_search import read, sha, digest
from benchmark_three_model_cbo import solver_outcome
from benchmark_three_model_uncensored import full_table_failure
from continuous_t1_search import ContinuousT1Search, CONTINUOUS_CACHE
from continuous_tolerance_design import continuous_initial_design,match_initial_observations
from prepare_spearmint_reference import DEFAULT_CACHE, prepare_gradient_cache
from tasktol.tolerance.labeling import label_from_observation

SOURCE = Path('analysis_results/tolerance_cohort_pre_four_cbo_extra16_20261012')
OUTPUT = Path('analysis_results/continuous_t1_raw_peak_60_extra16_20261013')
PROTOCOL = Path('experiment_records/2026-10-13_continuous_raw_peak/protocol_zh.md')
BUDGETS = (0,4,8,12,16)
HARD = 'full30_failed_or_velocity_worse'
SOFT = 'full30_success_better_than_zero_but_not_optimal'


def select_cases(cases, designs, selection_seed=20261013):
    tasks = defaultdict(list)
    for case in cases:
        tasks[case['task_id']].append(case)
    if len(tasks)!=10:
        raise ValueError('Require ten source tasks')
    selected = []
    for task,rows in sorted(tasks.items()):
        hard = [r for r in rows if r['group']==HARD]
        soft = sorted((r for r in rows if r['group']==SOFT),key=lambda r:r['seed'])
        if len(hard)!=25 or len(soft)!=5:
            raise ValueError('Require 25 hard + 5 improvable per task')
        hard.sort(key=lambda r:(designs[r['case']]['grid_point_count'],
                              designs[r['case']]['effective_dimensions'],r['seed']))
        for band in range(5):
            rng = random.Random(stable_seed(selection_seed,task,'hard_domain_band',band))
            chosen = rng.choice(hard[band*5:(band+1)*5])
            selected.append(dict(chosen,selection_stratum=f'hard_domain_quintile_{band+1}'))
        rng = random.Random(stable_seed(selection_seed,task,'improvable'))
        selected.append(dict(rng.choice(soft),selection_stratum='improvable'))
    if len({r['case'] for r in selected})!=60:
        raise ValueError('Duplicate or incomplete selection')
    return selected


def prepare(source,output,*,sobol_points=1024,restarts=8,optimizer_maxiter=100):
    source,output = source.resolve(),output.resolve()
    old,summary,audit,completed = [read(source/p) for p in
        ('manifest.json','summary.json','audit.json','completion.json')]
    if (not summary['complete'] or summary['completed_cases']!=300 or summary['completed_runs']!=1200
            or not audit['complete'] or completed['audit_sha256']!=sha(source/'audit.json')
            or audit['summary_sha256']!=sha(source/'summary.json')
            or audit['labels_sha256']!=sha(source/'pre_labels.json')
            or audit['manifest_sha256']!=sha(source/'manifest.json')
            or old['backend_code_sha256']!=code_fingerprint()):
        raise ValueError('Require unchanged audited 300-case source and backend')
    runtime_code = old['code_sha256']
    if 'resume_patch_path' in audit:
        if sha(audit['resume_patch_path'])!=audit['resume_patch_sha256']:
            raise ValueError('Changed source resume provenance')
        runtime_code = read(audit['resume_patch_path'])['runtime_code_sha256']
    if any(sha(p)!=h for p,h in runtime_code.items()):
        raise ValueError('Changed source search implementation')
    if not (CONTINUOUS_CACHE/'provenance.json').exists():
        prepare_gradient_cache(CONTINUOUS_CACHE,DEFAULT_CACHE)
    designs = {c['case']:read(Path(c['config']['root'])/'initial_design.json') for c in old['cases']}
    results = {r['case']:r for r in summary['results'] if r['arm']=='t1'}
    chosen = select_cases(old['cases'],designs)
    cases = []
    for case in chosen:
        result = results[case['case']]
        if sha(result['search_path'])!=result['search_sha256']:
            raise ValueError('Changed source discrete trace')
        original = read(result['search_path'])
        initial = original['state']['observations'][:result['initial_queries']]
        previous_design = designs[case['case']]
        if [o['pre_caps_deg'] for o in initial]!=previous_design['initial_caps_deg']:
            raise ValueError('Different source initial order')
        for row in initial:
            if sha(row['raw_trial_path'])!=row['raw_trial_sha256']:
                raise ValueError('Changed common initial trial')
        design = continuous_initial_design(previous_design['measured_peak_directional_deg'],case['config']['stage_mask'])
        for key in ('stage','baseline_success','baseline_reason','baseline_complete','baseline_stage_samples'):
            if key in previous_design:
                design[key] = previous_design[key]
        design['reference_grid_point_count'] = previous_design['grid_point_count']
        initial,initial_timings = match_initial_observations(design,initial,
            original['query_timings'][:result['initial_queries']])
        config = dict(case['config'],root=str(output/'cases'/case['case']/'continuous'))
        config.pop('config_sha256')
        config['config_sha256'] = digest(config)
        immutable_json(Path(config['root'])/'base_config.json',config)
        cases.append(dict(case=case['case'],task_id=case['task_id'],seed=case['seed'],group=case['group'],
            selection_stratum=case['selection_stratum'],config=config,design=design,
            source_discrete_result=result,source_search_config_sha256=original['config_sha256'],
            search_seed=original['config']['search_seed'],initial_observations=initial,
            source_query_timings=initial_timings))
    settings = dict(old['settings'],cache=str(CONTINUOUS_CACHE.resolve()),additional_budget=16,sobol_points=sobol_points,restarts=restarts,
        optimizer_maxiter=optimizer_maxiter,duplicate_tolerance=1e-8)
    code_paths = set(runtime_code)|{__file__,'continuous_t1_search.py','prepare_spearmint_reference.py','continuous_tolerance_design.py'}
    manifest = dict(cases=cases,settings=settings,source=str(source),
        source_completion_sha256=sha(source/'completion.json'),source_summary_sha256=sha(source/'summary.json'),
        backend_code_sha256=code_fingerprint(),code_sha256={p:sha(p) for p in sorted(code_paths)},
        protocol_sha256=sha(PROTOCOL),environment=environment_manifest(CONTINUOUS_CACHE),
        scope='T1 PRE only; fixed original POST; unrounded peak box/initials; extra16; one search repeat',
        selection='six per task: five hard domain quintiles + one improvable; seed20261013; no BO outcome ranking',
        comparator='original discrete T1 trace, capped at each budget or grid exhaustion',
        initial_policy='unrounded corners; reuse exact matches only; evaluate changed corners; no adaptive warm start',
        bounds_policy='raw_peak_cap30_no_rounding',
        comparator_scope='historical discrete comparator has different bounds/initials; not a paired-domain ablation',
        cache_policy='per-point float64 hex SHA256 directories; exact raw bounds validation',
        shutdown=False)
    immutable_json(output/'manifest.json',manifest)
    return manifest


def point_config(base,caps):
    values = [float(v) for v in caps]
    if len(values)!=6 or any(not math.isfinite(v) or not 0<=v<=30 for v in values):
        raise ValueError('Invalid continuous physical coordinate')
    # Canonical positive zero; no angular quantization. The existing :g trial
    # basename remains local to a collision-free exact-coordinate directory.
    hexadecimal = [(0. if v==0 else v).hex() for v in values]
    key = hashlib.sha256(('|'.join(hexadecimal)).encode()).hexdigest()
    config = dict(base,root=str(Path(base['root'])/'points'/key),
                  continuous_caps_float64_hex=hexadecimal,source_base_config_sha256=base['config_sha256'])
    config.pop('config_sha256')
    config['config_sha256'] = digest(config)
    return config


def observe_continuous(base,caps,randomized):
    config = point_config(base,caps)
    root = Path(config['root'])
    immutable_json(root/'base_config.json',config)
    path = trial_file(config,caps)
    hit = path.exists()
    started = time.monotonic()
    raw = run_trial(config,caps,retry_runtime_errors=True)
    elapsed = time.monotonic()-started
    if raw['runtime_error']:
        raise RuntimeError(raw['error'])
    if (raw['config_sha256']!=config['config_sha256'] or raw['pre_caps_deg']!=caps
            or raw['post_caps_deg']!=base['fixed_post_caps_deg']):
        raise ValueError('Cached continuous trial disagrees with exact physical coordinate')
    keys = ('point_key','pre_caps_deg','post_caps_deg','success','task_success','reason',
            'velocity_rad_s','trajectory_complete')
    row = solver_outcome(rich_row({k:raw[k] for k in keys},raw),raw)
    if (raw['rollout']['counterfactual_result']['domain_randomization']!=randomized
            or row['solver_pass'] is None):
        raise ValueError('Changed initialization/nominal branch or censored table trajectory')
    row.update(raw_trial_path=str(path.resolve()),raw_trial_sha256=sha(path),
        observation_source='continuous_backend',point_config_path=str((root/'base_config.json').resolve()),
        point_config_sha256=config['config_sha256'])
    timing_path = root/'feedback_timing.json'
    if not timing_path.exists():
        write_json(timing_path,dict(raw_trial_sha256=row['raw_trial_sha256'],
            first_feedback_seconds=None if hit else elapsed,
            cache_hit_before_timing_record=hit))
    first = read(timing_path)
    if first['raw_trial_sha256']!=row['raw_trial_sha256']:
        raise ValueError('Changed previously timed continuous raw trial')
    return row,dict(feedback_seconds=elapsed,cache_hit=hit,
                   first_feedback_seconds=first['first_feedback_seconds'],source='continuous_backend')


def validate_state(case,state):
    obs = state['observations']
    n0 = len(case['initial_observations'])
    if len(obs)!=n0+16 or len({o['index'] for o in obs})!=len(obs):
        raise ValueError('Incomplete/repeated continuous queries')
    if [o['pre_caps_deg'] for o in obs[:n0]]!=case['design']['initial_caps_deg']:
        raise ValueError('Changed common initial order')
    maximum = case['design']['aligned_maximum_deg']
    randomized = read(case['initial_observations'][0]['raw_trial_path'])['rollout']['counterfactual_result']['domain_randomization']
    for i,row in enumerate(obs):
        if sha(row['raw_trial_path'])!=row['raw_trial_sha256']:
            raise ValueError('Changed observed raw trial')
        raw = read(row['raw_trial_path'])
        if (row['post_caps_deg']!=case['config']['fixed_post_caps_deg']
                or raw['pre_caps_deg']!=row['pre_caps_deg'] or raw['post_caps_deg']!=row['post_caps_deg']
                or raw['success']!=row['success'] or raw['velocity_rad_s']!=row['velocity_rad_s']
                or raw['rollout']['counterfactual_result']['domain_randomization']!=randomized
                or any(not 0<=v<=u<=30 for v,u in zip(row['pre_caps_deg'],maximum))):
            raise ValueError('Changed trial coordinates, acceptance or scene')
        reused = i<n0 and case['initial_observations'][i] is not None
        if reused and row['raw_trial_sha256']!=case['initial_observations'][i]['raw_trial_sha256']:
            raise ValueError('Unpaired initial observation')
        if not reused:
            cfg = point_config(case['config'],row['pre_caps_deg'])
            if row['point_config_sha256']!=cfg['config_sha256'] or raw['config_sha256']!=cfg['config_sha256']:
                raise ValueError('Wrong exact-coordinate oracle configuration')
        if row['success'] and (not row['trajectory_complete'] or row['minimum_clearance_m']<.005):
            raise ValueError('Unsafe qualified observation')
    for d in state['diagnostics']:
        prefix = obs[:d['after_queries']]
        allowed = {o['index'] for o in prefix if o['success'] or full_table_failure(o)}
        if (set(d['objective_indices'])!=allowed
                or set(d['clearance_indices'])!={o['index'] for o in prefix if o['trajectory_complete']}
                or set(d['solver_indices'])!={o['index'] for o in prefix if o['solver_pass'] is not None}):
            raise ValueError('Future/invalid data entered continuous GP')
    if case['design'].get('bounds_policy')=='raw_peak_cap30_no_rounding':
        return  # New initial values define a new frozen normalization anchor.
    old = read(case['source_discrete_result']['search_path'])['state']
    for key in ('objective_normalization','clearance_normalization'):
        # Registrations differ, but all normalization values and anchor indices
        # in continuous space must correspond to the same physical initial data.
        left,right = dict(state[key]),dict(old[key])
        for k in ('indices','anchor_indices','feasible_anchor_indices'):
            left.pop(k,None);right.pop(k,None)
        if left!=right:
            raise ValueError('Changed paired frozen normalization')


def run_case(job):
    case,manifest = job
    if (code_fingerprint()!=manifest['backend_code_sha256'] or
            any(sha(p)!=h for p,h in manifest['code_sha256'].items())):
        raise ValueError('Changed frozen code')
    source = case['source_discrete_result']
    if sha(source['search_path'])!=source['search_sha256']:
        raise ValueError('Changed comparator trace')
    root = Path(case['config']['root'])
    target = root/'search.json'
    identity = dict(case=case['case'],config_sha256=case['config']['config_sha256'],
        source_search_sha256=source['search_sha256'],settings=manifest['settings'],
        code_sha256=manifest['code_sha256'],design_sha256=digest(case['design']))
    state,timings = None,[]
    if target.exists():
        saved = read(target)
        if saved['configuration_sha256']!=digest(identity):
            raise ValueError('Changed continuous checkpoint conditions')
        state,timings = unpack(saved['state']),saved['query_timings']
        for row in state['observations']:
            if sha(row['raw_trial_path'])!=row['raw_trial_sha256']:
                raise ValueError('Changed previously queried trajectory')
    settings = manifest['settings']
    search = ContinuousT1Search(case['design']['aligned_maximum_deg'],case['search_seed'],
        initial_caps=case['design']['initial_caps_deg'],state=state,cache=Path(settings['cache']),
        burnin=settings['burnin'],mcmc_iters=settings['mcmc_iters'],
        sobol_points=settings['sobol_points'],restarts=settings['restarts'],
        optimizer_maxiter=settings['optimizer_maxiter'],duplicate_tolerance=settings['duplicate_tolerance'])
    n0 = len(case['initial_observations'])
    randomized = read(case['initial_observations'][0]['raw_trial_path'])['rollout']['counterfactual_result']['domain_randomization']
    while len(search.state['observations'])<n0+16:
        caps = search.ask()
        count = len(search.state['observations'])
        if count<n0 and case['initial_observations'][count] is not None:
            row = dict(case['initial_observations'][count],observation_source='common_initial')
            if row['pre_caps_deg']!=caps:
                raise ValueError('Different requested initial point')
            timing = dict(feedback_seconds=0.,cache_hit=True,source='common_initial',
                first_feedback_seconds=case['source_query_timings'][count]['shared_first_feedback_seconds'])
        else:
            row,timing = observe_continuous(case['config'],caps,randomized)
        started = time.monotonic()
        search.tell_outcome(caps,row)
        search.state['observations'][-1].update({k:v for k,v in row.items() if k!='index'})
        timings.append(dict(query=count+1,**search.last_timing,**timing,
                            tell_seconds=time.monotonic()-started))
        write_json(target,dict(configuration=identity,configuration_sha256=digest(identity),
            state=pack(search.state),query_timings=timings))
    validate_state(case,search.state)
    best = best_observation(search.state['observations'])
    result = dict(case=case['case'],task_id=case['task_id'],seed=case['seed'],group=case['group'],
        selection_stratum=case['selection_stratum'],status='selected',
        pre_caps_deg=best['pre_caps_deg'],post_caps_deg=case['config']['fixed_post_caps_deg'],
        velocity_rad_s=best['velocity_rad_s'],raw_trial_path=best['raw_trial_path'],raw_trial_sha256=best['raw_trial_sha256'],
        initial_queries=n0,adaptive_queries=16,queries=n0+16,
        search_path=str(target.resolve()),search_sha256=sha(target),
        source_discrete_search_sha256=source['search_sha256'],audited=True)
    result['tolerance_annotation'] = label_from_observation(best)
    write_json(root.parent/'selection.json',result)
    return result


def compare(case,continuous_result):
    continuous = read(continuous_result['search_path'])
    discrete = read(case['source_discrete_result']['search_path'])
    n0 = len(case['initial_observations'])
    curves = []
    for budget in BUDGETS:
        cs = continuous['state']['observations'][:n0+budget]
        ds = discrete['state']['observations'][:case['source_discrete_result']['initial_queries']+budget]
        cv,dv = (min(o['velocity_rad_s'] for o in rows if o['success']) for rows in (cs,ds))
        ct,dt = continuous['query_timings'][:len(cs)],discrete['query_timings'][:len(ds)]
        feedback = [t['first_feedback_seconds'] for t in ct]
        curves.append(dict(extra_budget=budget,continuous_queries=len(cs),discrete_queries=len(ds),
            continuous_velocity_rad_s=cv,discrete_velocity_rad_s=dv,
            improvement_pct=100*(1-cv/dv),
            continuous_failure_queries=sum(not o['success'] for o in cs),
            discrete_failure_queries=sum(not o['success'] for o in ds),
            continuous_model_fit_seconds=sum(t['fit_seconds'] for t in ct),
            continuous_acquisition_seconds=sum(t['acquisition_seconds'] for t in ct),
            continuous_tell_seconds=sum(t['tell_seconds'] for t in ct),
            discrete_model_and_acquisition_seconds=sum(t['ask_seconds']+t['tell_seconds'] for t in dt),
            continuous_actual_feedback_seconds=sum(t['feedback_seconds'] for t in ct),
            continuous_standalone_feedback_estimate_seconds=sum(feedback) if all(v is not None for v in feedback) else None,
            discrete_standalone_feedback_estimate_seconds=sum(t['shared_first_feedback_seconds'] for t in dt),
            timing_scope='source cached initial/feedback latencies are estimates, not fresh independent wall times'))
    return dict(case=case['case'],group=case['group'],task_id=case['task_id'],
        domain_size=case['design']['grid_point_count'],effective_dimensions=case['design']['effective_dimensions'],
        curves=curves,comparator_scope=('different initial boxes; historical reference only'
            if case['design'].get('bounds_policy') else 'paired box and initials'),
        discrete_final_box=case['source_discrete_result']['pre_caps_deg'],
        continuous_final_box=continuous_result['pre_caps_deg'])


def summarize(output,manifest,errors):
    comparisons = []
    for case in manifest['cases']:
        path = Path(case['config']['root']).parent/'selection.json'
        if path.exists():
            comparisons.append(compare(case,read(path)))
    metrics = {}
    for budget in BUDGETS:
        rows = [next(r for r in c['curves'] if r['extra_budget']==budget) for c in comparisons]
        if rows:
            gains = [r['improvement_pct'] for r in rows]
            metrics[str(budget)] = dict(better=sum(v>1e-8 for v in gains),worse=sum(v< -1e-8 for v in gains),
                tied=sum(abs(v)<=1e-8 for v in gains),mean_improvement_pct=mean(gains),
                improved_over_0_1pct=sum(v>.1+1e-8 for v in gains),
                worsened_over_0_1pct=sum(v< -.1-1e-8 for v in gains),
                continuous_queries=sum(r['continuous_queries'] for r in rows),
                discrete_queries=sum(r['discrete_queries'] for r in rows))
    result = dict(complete=len(comparisons)==60 and not errors,completed_cases=len(comparisons),total_cases=60,
        errors=errors,metrics=metrics,cases=comparisons,
        interpretation='paired observed speed and time; neither discrete nor continuous global optimum is assumed')
    write_json(output/'comparison.json',result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--additional-budget',type=int,choices=(16,),default=16,
                        help='This paired small experiment fixes the extra budget at 16')
    parser.add_argument('--sobol-points',type=int,default=1024)
    parser.add_argument('--restarts',type=int,default=8)
    parser.add_argument('--optimizer-maxiter',type=int,default=100)
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args(argv)
    if (args.workers<1 or args.sobol_points<2 or args.sobol_points & (args.sobol_points-1)
            or not 1<=args.restarts<=args.sobol_points or args.optimizer_maxiter<1):
        parser.error('Invalid worker/acquisition configuration')
    os.environ.update(_THREAD_ENV)
    output = args.output.resolve()
    manifest = prepare(args.source,output,sobol_points=args.sobol_points,
                       restarts=args.restarts,optimizer_maxiter=args.optimizer_maxiter)
    print(dict(prepared_cases=60,method='T1',stage='PRE',additional_budget=16,
               initial_queries=sum(len(c['initial_observations']) for c in manifest['cases']),
               shutdown=False),flush=True)
    if args.prepare_only:
        return
    started,errors = time.monotonic(),[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(run_case,(c,manifest)):c for c in manifest['cases']}
        while pending:
            done,_ = wait(pending,timeout=30,return_when=FIRST_COMPLETED)
            for future in done:
                case = pending.pop(future)
                try:
                    future.result()
                except Exception as error:
                    record = dict(case=case['case'],error=f'{type(error).__name__}: {error}')
                    errors.append(record)
                    write_json(Path(case['config']['root']).parent/'runtime_error.json',record)
            result = summarize(output,manifest,errors)
            progress = dict(completed_cases=result['completed_cases'],total_cases=60,
                            errors=errors,elapsed_seconds=time.monotonic()-started)
            write_json(output/'progress.json',progress)
            print(progress,flush=True)
    result = summarize(output,manifest,errors)
    if not result['complete']:
        raise RuntimeError('Incomplete comparison; checkpoints saved; rerun same command')
    write_json(output/'completion.json',dict(complete=True,cases=60,
        comparison_sha256=sha(output/'comparison.json'),manifest_sha256=sha(output/'manifest.json'),
        elapsed_seconds=time.monotonic()-started,physics_steps=0,shutdown=False))


if __name__=='__main__':
    main()
