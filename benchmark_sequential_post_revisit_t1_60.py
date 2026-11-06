"""Fixed-PRE POST revisit after the frozen continuous POST->PRE experiment.

Fresh conditional POST initialization and fresh T1 model, then 16 extra queries.
Motion generation/evaluation are exclusively the existing public backend.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import mean, median
import time
from unittest.mock import patch

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_pre_post_t1_60 import best_row, evaluate
from benchmark_paper_cbo import pack, stable_seed, unpack
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_scbo_warm_joint_60 import equivalent_feedback
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_sequential_continuous_t1_60 import PROTOCOL as SOURCE_PROTOCOL, peak_annotation, stage_design
from benchmark_stage_joint_search import digest, read, sha
from benchmark_three_model_uncensored import full_table_failure
from continuous_t1_search import ContinuousT1Search
from tasktol.counterfactual.runner import CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial

SOURCE=Path('analysis_results/sequential_continuous_t1_60_extra16_20261019')
OUTPUT=Path('analysis_results/sequential_post_revisit_t1_60_extra16_20261021')
PROTOCOL=Path('experiment_records/2026-10-21_sequential_post_revisit_t1_60/protocol_zh.md')
CODE_PATHS=(__file__,'continuous_t1_search.py','benchmark_sequential_continuous_t1_60.py',
    'benchmark_joint_pre_post_t1_60.py','benchmark_scbo_warm_joint_60.py',
    'benchmark_paper_cbo.py','benchmark_paper_cbo_ablation.py','benchmark_paper_cbo_clearance_only.py',
    'benchmark_three_model_cbo.py','benchmark_three_model_uncensored.py',
    'benchmark_peak_label_robustness.py','tasktol/tolerance/grid.py','tasktol/tolerance/labeling.py','uv.lock')


def revisit_design(maximum,previous_post):
    design=stage_design(maximum)
    post=list(map(float,previous_post))
    if len(post)!=6 or not np.isfinite(post).all() or any(not 0<=v<=u for v,u in zip(post,maximum)):
        raise ValueError('Previous POST outside full declared domain')
    points=[list(p) for p in design['initial_caps_deg']]
    added=post not in points
    if added:points.append(post)
    return dict(design,initial_caps_deg=points,unique_initial_count=len(points),
        corner_initial_count=design['unique_initial_count'],previous_post_added=added,
        policy='fresh conditional zero/full/single-max/single-zero + deduplicated previous feasible POST')


def locked_pair(fixed_pre,post):
    if len(fixed_pre)!=6 or len(post)!=6:raise ValueError('Need six-entry physical stage boxes')
    return list(fixed_pre)+list(post)


def audit_revisit(state,design,fixed_pre,budget):
    rows=state['observations'];n0=design['unique_initial_count']
    if len(rows)!=n0+(budget if design['effective_dimensions'] else 0):raise ValueError('Wrong revisit budget')
    if [r['pre_caps_deg'] for r in rows[:n0]]!=design['initial_caps_deg']:raise ValueError('Changed fresh initialization')
    for r in rows:
        post=r['pre_caps_deg']
        if (r['actual_pre_caps_deg']!=fixed_pre or r['actual_post_caps_deg']!=post
                or state['continuous_points'][r['index']]!=post
                or any(not np.isfinite(v) or not 0<=v<=u for v,u in zip(post,design['maximum_caps_deg']))
                or sha(r['raw_trial_path'])!=r['raw_trial_sha256']):
            raise ValueError('Changed locked PRE, POST coordinates or feedback')
        if r['success'] and (not r['trajectory_complete'] or r['minimum_clearance_m']<.005):
            raise ValueError('Invalid feasible incumbent')
    for d in state['diagnostics']:
        prefix=rows[:d['after_queries']]
        if (set(d['objective_indices'])!={r['index'] for r in prefix if r['success'] or full_table_failure(r)}
                or set(d['clearance_indices'])!={r['index'] for r in prefix if r['trajectory_complete']}
                or set(d['solver_indices'])!={r['index'] for r in prefix}):
            raise ValueError('Invalid/future conditional model observation')


def prepare(source,output,*,budget=16,limit=None):
    source,output=source.resolve(),output.resolve()
    old=read(source/'manifest.json');summary=read(source/'summary.json');complete=read(source/'completion.json')
    if (budget<1 or limit is not None and not 1<=limit<=60
            or not summary['complete'] or len(summary['cases'])!=60
            or complete['manifest_sha256']!=sha(source/'manifest.json')
            or complete['summary_sha256']!=sha(source/'summary.json')
            or any(sha(p)!=h for p,h in old['code_sha256'].items())
            or sha(SOURCE_PROTOCOL)!=old['protocol_sha256']):
        raise ValueError('Changed frozen continuous source/code/protocol or invalid settings')
    reports={c['case']:c for c in summary['cases']};cases=[]
    for original in sorted(old['cases'],key=lambda c:c['case'])[:limit]:
        report=reports[original['case']];baseline=report['best']
        if baseline is None or not baseline['success']:raise ValueError('Need qualified two-stage baseline')
        if sha(baseline['raw_trial_path'])!=baseline['raw_trial_sha256']:raise ValueError('Changed source baseline')
        source_root=source/'cases'/original['case'];nominal=read(source_root/'nominal.json')
        cases.append(dict(case=original['case'],task_id=original['task_id'],seed=original['seed'],
            source_case=original,baseline=baseline,fixed_pre_caps_deg=baseline['pre_caps_deg'],
            previous_post_caps_deg=baseline['post_caps_deg'],
            design=revisit_design(original['design']['maximum_caps_deg'][6:],baseline['post_caps_deg']),
            nominal_sha256=nominal['sha256'],source_report_path=str(source_root/'report.json'),
            source_report_sha256=sha(source_root/'report.json'),source_queries=report['unique_replays']))
    settings=dict(old['settings'],additional_budget=budget)
    settings.pop('limit',None)
    manifest=dict(source=str(source),source_manifest_sha256=sha(source/'manifest.json'),
        source_summary_sha256=sha(source/'summary.json'),cases=cases,limit=limit,settings=settings,
        backend_code_sha256=code_fingerprint(),code_sha256={p:sha(p) for p in CODE_PATHS},
        protocol_sha256=sha(PROTOCOL),method='unchanged continuous T1; freshly initialized conditional POST revisit',
        policy='lock exact PRE search box, never clipped label; fresh GP/hypers/normalization; 16 extra excludes init',
        old_post_incumbent='replayed under fixed PRE, included in fresh initial set; no other old observations',
        source_backend_matches_current=code_fingerprint()==old['backend_code_sha256'],shutdown=False)
    path=output/'manifest.json'
    if path.exists() and read(path)!=manifest:raise ValueError('Changed revisit resume settings')
    immutable_json(path,manifest)
    return manifest


def verify_context(manifest):
    if (code_fingerprint()!=manifest['backend_code_sha256']
            or any(sha(p)!=h for p,h in manifest['code_sha256'].items())
            or sha(PROTOCOL)!=manifest['protocol_sha256']
            or sha(Path(manifest['source'])/'manifest.json')!=manifest['source_manifest_sha256']
            or sha(Path(manifest['source'])/'summary.json')!=manifest['source_summary_sha256']):
        raise ValueError('Changed fixed experiment/code/backend/source')


def run_case(job):
    case,manifest,output=job;verify_context(manifest)
    if sha(case['source_report_path'])!=case['source_report_sha256']:raise ValueError('Changed source report')
    baseline=case['baseline']
    if sha(baseline['raw_trial_path'])!=baseline['raw_trial_sha256']:raise ValueError('Changed baseline trajectory')
    root=Path(output)/'cases'/case['case'];settings=manifest['settings'];design=case['design']
    identity=digest(dict(case=case,settings=settings,code=manifest['code_sha256']))
    checkpoint=root/'search.json';state=None;timings=[]
    if checkpoint.exists():
        saved=read(checkpoint)
        if saved['configuration_sha256']!=identity:raise ValueError('Changed revisit checkpoint')
        state=unpack(saved['state']);timings=saved['query_timings']
        for r in state['observations']:
            if sha(r['raw_trial_path'])!=r['raw_trial_sha256']:raise ValueError('Changed saved feedback')
    if (root/'report.json').exists():
        report=read(root/'report.json')
        if report['configuration_sha256']!=identity or report['search_sha256']!=sha(checkpoint):
            raise ValueError('Changed complete revisit report')
        return report
    started=time.monotonic();original=case['source_case']
    base=replace(CounterfactualTrialSpec(**original['source_spec']),execution_mode='kinematic',
        sqp_loss_profile='delta_q_squared_only',sqp_loss_weights=(1.,0.,settings['ema_weight']),
        sqp_squared_acceleration_weight=0.,sqp_max_time_s=0.,ipopt_max_iterations=20,
        kinematic_check_table_collisions=True,kinematic_record_robot_table_clearance=True,
        kinematic_continue_after_table_contact=True,kinematic_sampling_stride=1)
    with patch('mujoco.mj_step',side_effect=AssertionError('Physics forbidden in annotation')):
        model,data,_,_,executor,metadata=_setup_trial(base,kinematic_only=True)
        if executor._pending_subtask_planners:raise ValueError('Require complete single-subtask nominal')
        nominal=dict(qpos=data.qpos.tolist(),qvel=data.qvel.tolist(),body_pos=model.body_pos.tolist(),
            frames=[dict(position=f.position.tolist(),rotation=f.rotation.tolist(),
                gripper_closed=f.gripper_closed,phase=f.phase) for f in executor.frames],metadata=metadata)
        nominal_hash=digest(nominal)
        if nominal_hash!=case['nominal_sha256']:raise ValueError('Nominal/scene differs from baseline')
        immutable_json(root/'nominal.json',dict(nominal,sha256=nominal_hash))
        prepared=PreparedNominalTrial(model,data,base.robot_uid,tuple(executor.frames),metadata)
        old_post=case['previous_post_caps_deg'];fixed=case['fixed_pre_caps_deg']
        reference,seconds=evaluate(root,base,prepared,locked_pair(fixed,old_post),nominal_hash,
            original['source_domain_randomization'])
        equivalent_feedback(baseline,reference)
        write_json(root/'baseline_replay.json',dict(original_path=baseline['raw_trial_path'],
            original_sha256=baseline['raw_trial_sha256'],current=reference,feedback_seconds=seconds,matched=True))
        seed=stable_seed(settings['master_seed'],case['case'],'post_revisit_fixed_pre','continuous_t1')
        immutable_json(root/'initial_design.json',dict(design,fixed_pre_caps_deg=fixed,search_seed=seed))
        search=ContinuousT1Search(design['maximum_caps_deg'],seed,initial_caps=design['initial_caps_deg'],
            state=state,cache=Path(settings['cache']),burnin=settings['burnin'],mcmc_iters=settings['mcmc_iters'],
            sobol_points=settings['sobol_points'],restarts=settings['restarts'],
            optimizer_maxiter=settings['optimizer_maxiter'],duplicate_tolerance=settings['duplicate_tolerance'])
        n0=design['unique_initial_count'];target=n0+(settings['additional_budget'] if design['effective_dimensions'] else 0)
        print(json.dumps(dict(event='start',case=case['case'],initial=n0,extra_target=target-n0,
            resumed=len(search.state['observations']),baseline_replay_matched=True)),flush=True)
        while len(search.state['observations'])<target:
            post=search.ask()
            row,elapsed=evaluate(root,base,prepared,locked_pair(fixed,post),nominal_hash,
                original['source_domain_randomization'])
            search.tell_outcome(post,row)
            committed=search.state['observations'][-1]
            committed.update({k:v for k,v in row.items() if k not in ('index','pre_caps_deg')})
            committed.update(search_stage='post_revisit',search_stage_caps_deg=list(post),
                query_index=len(search.state['observations'])-1)
            n=len(search.state['observations'])
            timings.append(dict(query=n,initialization=n<=n0,**search.last_timing,feedback_seconds=elapsed))
            write_json(checkpoint,dict(configuration_sha256=identity,state=pack(search.state),query_timings=timings))
            if n==n0 or n>n0 and (n-n0)%4==0:
                best=best_row(search.state['observations'])
                print(json.dumps(dict(event='progress',case=case['case'],extra=max(0,n-n0),
                    gain_pct=None if best is None else 100*(1-best['velocity_rad_s']/baseline['velocity_rad_s']))),flush=True)
    verify_context(manifest)
    audit_revisit(search.state,design,fixed,settings['additional_budget'])
    rows=search.state['observations'];best=best_row(rows)
    if best is None or best['velocity_rad_s']>baseline['velocity_rad_s']+1e-10:
        raise ValueError('Known qualified baseline lost')
    report=dict(case=case['case'],task_id=case['task_id'],seed=case['seed'],complete=True,
        configuration_sha256=identity,baseline=baseline,best=best,
        fixed_pre_caps_deg=fixed,previous_post_caps_deg=old_post,design=design,
        initial_queries=n0,adaptive_queries=len(rows)-n0,queries=len(rows),
        new_physical_evaluations=len(list((root/'evaluations').glob('*/trial.json'))),
        gain_over_sequential_pct=100*(1-best['velocity_rad_s']/baseline['velocity_rad_s']),
        tolerance_annotation=peak_annotation(best),
        curves=[dict(extra_budget=b,best=best_row(rows[:n0+b]),
            gain_pct=100*(1-best_row(rows[:n0+b])['velocity_rad_s']/baseline['velocity_rad_s']))
            for b in (0,4,8,12,16) if b<=len(rows)-n0],
        qualified_queries=sum(r['success'] for r in rows),
        failure_reasons=dict(Counter(r['reason'] for r in rows if not r['success'])),
        model_fit_seconds=sum(t['fit_seconds'] for t in timings),
        acquisition_seconds=sum(t['acquisition_seconds'] for t in timings),
        feedback_seconds=sum(t['feedback_seconds'] for t in timings),
        baseline_replay_seconds=seconds,current_invocation_seconds=time.monotonic()-started,
        search_path=str(checkpoint.resolve()),search_sha256=sha(checkpoint))
    write_json(root/'report.json',report)
    return report


def summarize(output,manifest,reports,errors,seconds):
    gains=[c['gain_over_sequential_pct'] for c in reports]
    result=dict(complete=len(reports)==len(manifest['cases']) and not errors,
        expected_cases=len(manifest['cases']),completed_cases=len(reports),errors=errors,wall_seconds=seconds,
        initial_queries=sum(c['initial_queries'] for c in reports),
        adaptive_queries=sum(c['adaptive_queries'] for c in reports),
        mean_gain_pct=mean(gains) if gains else None,median_gain_pct=median(gains) if gains else None,
        over_point1_pct=sum(g>.1 for g in gains),over_1_pct=sum(g>1 for g in gains),
        cases=sorted(reports,key=lambda c:c['case']))
    write_json(output/'summary.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=10);parser.add_argument('--additional-budget',type=int,default=16)
    parser.add_argument('--limit',type=int);parser.add_argument('--run-first',type=int)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args();os.environ.update(_THREAD_ENV)
    if args.workers<1 or args.run_first is not None and args.run_first<1:parser.error('Require positive workers/preflight')
    manifest=prepare(args.source,args.output,budget=args.additional_budget,limit=args.limit)
    print(json.dumps(dict(event='manifest',cases=len(manifest['cases']),extra=args.additional_budget,
        initial=sum(c['design']['unique_initial_count'] for c in manifest['cases']),workers=args.workers)),flush=True)
    if args.prepare_only:return
    started=time.monotonic();reports=[];errors=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_case,(c,manifest,str(args.output.resolve()))):c['case'] for c in manifest['cases'][:args.run_first]}
        for f in as_completed(futures):
            try:reports.append(f.result())
            except Exception as e:
                import traceback
                errors.append(dict(case=futures[f],error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc()))
            summarize(args.output,manifest,reports,errors,time.monotonic()-started)
            print(json.dumps(dict(event='case_finished',completed=len(reports),total=len(futures),errors=len(errors))),flush=True)
    result=summarize(args.output,manifest,reports,errors,time.monotonic()-started)
    if args.run_first is not None and len(reports)<len(manifest['cases']) and not errors:
        print(json.dumps(dict(event='preflight_complete',cases=len(reports))),flush=True);return
    if not result['complete']:raise SystemExit('Some cases failed; inspect summary.json; resume identical command')
    write_json(args.output/'completion.json',dict(complete=True,manifest_sha256=sha(args.output/'manifest.json'),
        summary_sha256=sha(args.output/'summary.json')))


if __name__=='__main__':main()
