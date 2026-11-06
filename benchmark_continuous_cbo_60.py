"""Ordinary continuous CBO vs completed T1 on exactly the same 60 cases.

No distance/failure-speed model. All real trials use the existing observe_
continuous -> run_trial -> formal backend path. No automatic shutdown.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor,FIRST_COMPLETED,wait
import os
from pathlib import Path
from statistics import mean,median
import time

from tasktol.data.annotation_io import write_json
from benchmark_continuous_t1_60 import observe_continuous,point_config,BUDGETS
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import pack,unpack,environment_manifest
from benchmark_post_then_pre_clearance import immutable_json,best_observation
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import read,sha,digest
from continuous_cbo_search import ContinuousCBOSearch
from continuous_t1_search import CONTINUOUS_CACHE
from tasktol.tolerance.labeling import label_from_observation

SOURCE = Path('analysis_results/continuous_t1_raw_peak_60_extra16_20261013')
OUTPUT = Path('analysis_results/continuous_cbo_raw_peak_60_extra16_20261013')
PROTOCOL = Path('experiment_records/2026-10-13_continuous_raw_peak/protocol_zh.md')


def prepare(source,output):
    source,output = source.resolve(),output.resolve()
    previous,done = read(source/'manifest.json'),read(source/'completion.json')
    if (not done['complete'] or done['cases']!=60 or done['manifest_sha256']!=sha(source/'manifest.json')
            or done['comparison_sha256']!=sha(source/'comparison.json')
            or previous['backend_code_sha256']!=code_fingerprint()
            or any(sha(p)!=h for p,h in previous['code_sha256'].items())):
        raise ValueError('Require unchanged completed continuous T1 source')
    cases = []
    for old in previous['cases']:
        root = Path(old['config']['root']).parent
        reference = read(root/'selection.json')
        if sha(reference['search_path'])!=reference['search_sha256'] or not reference['audited']:
            raise ValueError('Changed continuous T1 comparator')
        config = dict(old['config'],root=str(output/'cases'/old['case']/'ordinary'))
        config.pop('config_sha256')
        config['config_sha256'] = digest(config)
        immutable_json(Path(config['root'])/'base_config.json',config)
        saved = read(reference['search_path'])
        n0 = reference['initial_queries']
        initial = saved['state']['observations'][:n0]
        initial_timings = [dict(shared_first_feedback_seconds=t['first_feedback_seconds'])
                           for t in saved['query_timings'][:n0]]
        cases.append(dict(old,config=config,t1_reference=reference,
                          initial_observations=initial,source_query_timings=initial_timings))
    paths = set(previous['code_sha256'])|{__file__,'continuous_cbo_search.py'}
    manifest = dict(cases=cases,settings=previous['settings'],source=str(source),
        source_completion_sha256=sha(source/'completion.json'),backend_code_sha256=code_fingerprint(),
        code_sha256={p:sha(p) for p in sorted(paths)},protocol_sha256=sha(PROTOCOL),
        environment=environment_manifest(CONTINUOUS_CACHE),method='ordinary continuous CBO (A)',
        acquisition='EI(qualified velocity) * P(final success)',
        pairing='same 60 cases/POST/box/initials/seed/optimizer/extra16 as T1; no adaptive warm start',
        clearance='5mm is used only for backend acceptance and reporting, never as GP input',shutdown=False)
    manifest['bounds_policy'] = previous.get('bounds_policy','historical_source_box')
    immutable_json(output/'manifest.json',manifest)
    return manifest


def validate(case,state):
    rows = state['observations'];n0=len(case['initial_observations'])
    if len(rows)!=n0+16 or len({o['index'] for o in rows})!=len(rows):
        raise ValueError('Incomplete/duplicated ordinary query sequence')
    if [o['pre_caps_deg'] for o in rows[:n0]]!=case['design']['initial_caps_deg']:
        raise ValueError('Changed common initialization')
    randomized = read(case['initial_observations'][0]['raw_trial_path'])['rollout']['counterfactual_result']['domain_randomization']
    for i,row in enumerate(rows):
        if sha(row['raw_trial_path'])!=row['raw_trial_sha256']:
            raise ValueError('Changed observed raw')
        raw = read(row['raw_trial_path'])
        if (raw['pre_caps_deg']!=row['pre_caps_deg'] or raw['post_caps_deg']!=case['config']['fixed_post_caps_deg']
                or raw['success']!=row['success'] or raw['velocity_rad_s']!=row['velocity_rad_s']
                or raw['rollout']['counterfactual_result']['domain_randomization']!=randomized
                or any(not 0<=v<=u<=30 for v,u in zip(row['pre_caps_deg'],case['design']['aligned_maximum_deg']))):
            raise ValueError('Changed bounds, outcome or initialization')
        if i<n0 and row['raw_trial_sha256']!=case['initial_observations'][i]['raw_trial_sha256']:
            raise ValueError('Unpaired initial data')
        if i>=n0 and raw['config_sha256']!=point_config(case['config'],row['pre_caps_deg'])['config_sha256']:
            raise ValueError('Wrong exact-coordinate configuration')
        if row['success'] and (not row['trajectory_complete'] or row['minimum_clearance_m']<.005):
            raise ValueError('Unsafe qualified point')
    for d in state['diagnostics']:
        prefix = rows[:d['after_queries']]
        if (set(d['objective_indices'])!={o['index'] for o in prefix if o['success']}
                or set(d['constraint_indices'])!={o['index'] for o in prefix}
                or d['clearance_indices'] or d['solver_indices'] or d['added_clearance_indices']):
            raise ValueError('Distance, failure speed or future data entered ordinary models')
    if state.get('clearance_hypers') is not None:
        raise ValueError('Ordinary CBO unexpectedly fitted a distance GP')
    t1 = read(case['t1_reference']['search_path'])['state']['objective_normalization']
    a,b = dict(state['objective_normalization']),dict(t1)
    for key in ('anchor_indices','feasible_anchor_indices'):
        a.pop(key,None);b.pop(key,None)
    if a!=b:
        raise ValueError('Changed paired velocity normalization')


def run_case(job):
    case,manifest = job
    if (code_fingerprint()!=manifest['backend_code_sha256']
            or any(sha(p)!=h for p,h in manifest['code_sha256'].items())):
        raise ValueError('Frozen code changed')
    reference = case['t1_reference']
    if sha(reference['search_path'])!=reference['search_sha256']:
        raise ValueError('Changed T1 comparator')
    root = Path(case['config']['root']);target=root/'search.json'
    identity = dict(config_sha256=case['config']['config_sha256'],settings=manifest['settings'],
        code_sha256=manifest['code_sha256'],source_t1_sha256=reference['search_sha256'])
    state,timings = None,[]
    if target.exists():
        saved = read(target)
        if saved['configuration_sha256']!=digest(identity):
            raise ValueError('Changed ordinary checkpoint conditions')
        state,timings = unpack(saved['state']),saved['query_timings']
        for row in state['observations']:
            if sha(row['raw_trial_path'])!=row['raw_trial_sha256']:
                raise ValueError('Changed checkpoint raw observation')
    settings = manifest['settings']
    search = ContinuousCBOSearch(case['design']['aligned_maximum_deg'],case['search_seed'],
        initial_caps=case['design']['initial_caps_deg'],state=state,cache=Path(settings['cache']),
        burnin=settings['burnin'],mcmc_iters=settings['mcmc_iters'],sobol_points=settings['sobol_points'],
        restarts=settings['restarts'],optimizer_maxiter=settings['optimizer_maxiter'],
        duplicate_tolerance=settings['duplicate_tolerance'])
    n0 = len(case['initial_observations'])
    randomized = read(case['initial_observations'][0]['raw_trial_path'])['rollout']['counterfactual_result']['domain_randomization']
    while len(search.state['observations'])<n0+16:
        caps = search.ask();count=len(search.state['observations'])
        if count<n0:
            row = dict(case['initial_observations'][count],observation_source='common_initial')
            if caps!=row['pre_caps_deg']:
                raise ValueError('Changed initial query')
            timing = dict(feedback_seconds=0.,cache_hit=True,source='common_initial',
                first_feedback_seconds=case['source_query_timings'][count]['shared_first_feedback_seconds'])
        else:
            row,timing = observe_continuous(case['config'],caps,randomized)
        started=time.monotonic();search.tell_outcome(caps,row)
        search.state['observations'][-1].update({k:v for k,v in row.items() if k!='index'})
        timings.append(dict(query=count+1,**search.last_timing,**timing,tell_seconds=time.monotonic()-started))
        write_json(target,dict(configuration=identity,configuration_sha256=digest(identity),
                              state=pack(search.state),query_timings=timings))
    validate(case,search.state)
    best=best_observation(search.state['observations'])
    result = dict(case=case['case'],status='selected',velocity_rad_s=best['velocity_rad_s'],
        pre_caps_deg=best['pre_caps_deg'],post_caps_deg=case['config']['fixed_post_caps_deg'],
        minimum_clearance_m=best['minimum_clearance_m'],raw_trial_path=best['raw_trial_path'],
        raw_trial_sha256=best['raw_trial_sha256'],search_path=str(target.resolve()),search_sha256=sha(target),
        initial_queries=n0,adaptive_queries=16,audited=True)
    result['tolerance_annotation'] = label_from_observation(best)
    write_json(root.parent/'selection.json',result)
    return result


def comparison(case,result):
    ordinary=read(result['search_path']);t1=read(case['t1_reference']['search_path']);n0=len(case['initial_observations'])
    curves=[]
    for budget in BUDGETS:
        left,right=ordinary['state']['observations'][:n0+budget],t1['state']['observations'][:n0+budget]
        a,b=best_observation(left),best_observation(right)
        curves.append(dict(extra_budget=budget,ordinary_velocity_rad_s=a['velocity_rad_s'],
            t1_velocity_rad_s=b['velocity_rad_s'],t1_improvement_pct=100*(1-b['velocity_rad_s']/a['velocity_rad_s']),
            ordinary_clearance_mm=a['minimum_clearance_m']*1000,t1_clearance_mm=b['minimum_clearance_m']*1000,
            ordinary_failure_queries=sum(not o['success'] for o in left),t1_failure_queries=sum(not o['success'] for o in right),
            ordinary_model_seconds=sum(t['fit_seconds']+t['acquisition_seconds']+t['tell_seconds'] for t in ordinary['query_timings'][:n0+budget]),
            t1_model_seconds=sum(t['fit_seconds']+t['acquisition_seconds']+t['tell_seconds'] for t in t1['query_timings'][:n0+budget]),
            ordinary_actual_feedback_seconds=sum(t['feedback_seconds'] for t in ordinary['query_timings'][:n0+budget]),
            t1_actual_feedback_seconds=sum(t['feedback_seconds'] for t in t1['query_timings'][:n0+budget])))
    return dict(case=case['case'],task_id=case['task_id'],group=case['group'],curves=curves,
        ordinary_final_box=result['pre_caps_deg'],t1_final_box=case['t1_reference']['pre_caps_deg'])


def summarize(output,manifest,errors):
    cases=[]
    for case in manifest['cases']:
        path=Path(case['config']['root']).parent/'selection.json'
        if path.exists():
            cases.append(comparison(case,read(path)))
    metrics={}
    for budget in BUDGETS:
        rows=[next(r for r in c['curves'] if r['extra_budget']==budget) for c in cases]
        if rows:
            gains=[r['t1_improvement_pct'] for r in rows]
            metrics[str(budget)] = dict(t1_better=sum(v>1e-8 for v in gains),ordinary_better=sum(v< -1e-8 for v in gains),
                tied=sum(abs(v)<=1e-8 for v in gains),mean_t1_improvement_pct=mean(gains),
                ordinary_clearance_median_mm=median(r['ordinary_clearance_mm'] for r in rows),
                t1_clearance_median_mm=median(r['t1_clearance_mm'] for r in rows),
                boundary_counts={str(width):dict(
                    ordinary=sum(r['ordinary_clearance_mm']<=5+width+1e-9 for r in rows),
                    t1=sum(r['t1_clearance_mm']<=5+width+1e-9 for r in rows)) for width in (.01,.1,1.)})
    result=dict(complete=len(cases)==60 and not errors,completed_cases=len(cases),total_cases=60,
        metrics=metrics,cases=cases,errors=errors,
        interpretation='continuous A vs continuous T1; changes both constraint factorization and failure-speed retention')
    write_json(output/'comparison.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=10);parser.add_argument('--additional-budget',type=int,choices=(16,),default=16)
    parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args(argv)
    if args.workers<1:parser.error('Positive workers required')
    os.environ.update(_THREAD_ENV);output=args.output.resolve();manifest=prepare(args.source,output)
    print(dict(prepared_cases=60,method='ordinary continuous CBO',additional_budget=16,shutdown=False),flush=True)
    if args.prepare_only:return
    started,errors=time.monotonic(),[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(run_case,(c,manifest)):c for c in manifest['cases']}
        while pending:
            done,_=wait(pending,timeout=30,return_when=FIRST_COMPLETED)
            for future in done:
                case=pending.pop(future)
                try:future.result()
                except Exception as error:
                    record=dict(case=case['case'],error=f'{type(error).__name__}: {error}');errors.append(record)
                    write_json(Path(case['config']['root']).parent/'runtime_error.json',record)
            result=summarize(output,manifest,errors)
            progress=dict(completed_cases=result['completed_cases'],total_cases=60,errors=errors,elapsed_seconds=time.monotonic()-started)
            write_json(output/'progress.json',progress);print(progress,flush=True)
    result=summarize(output,manifest,errors)
    if not result['complete']:raise RuntimeError('Incomplete ordinary comparison; rerun same command to resume')
    write_json(output/'completion.json',dict(complete=True,cases=60,manifest_sha256=sha(output/'manifest.json'),
        comparison_sha256=sha(output/'comparison.json'),elapsed_seconds=time.monotonic()-started,shutdown=False,physics_steps=0))


if __name__=='__main__':main()
