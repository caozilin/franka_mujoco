"""SCBO joint refinement of the frozen continuous POST->PRE 60-case cohort.

No task-specific execution loop: only ask/tell scheduling around the existing
public counterfactual evaluator. All imported observations are replay-audited
against today's backend before they can train the search models.
"""
from __future__ import annotations

import argparse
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
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_sequential_continuous_t1_60 import PROTOCOL as SOURCE_PROTOCOL, peak_annotation
from benchmark_sequential_warm_joint_t1_60 import read_history
from benchmark_stage_joint_search import digest, read, sha
from scbo_joint_search import SCBOJointSearch
from tasktol.counterfactual.runner import CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial

SOURCE=Path('analysis_results/sequential_continuous_t1_60_extra16_20261019')
T1=Path('analysis_results/sequential_warm_joint_t1_60_extra32_20261019')
OUTPUT=Path('analysis_results/scbo_warm_joint60_extra32_20261021')
PROTOCOL=Path('experiment_records/2026-10-21_scbo_warm_joint60/protocol_zh.md')
CODE_PATHS=(__file__,'scbo_joint_search.py','benchmark_sequential_warm_joint_t1_60.py',
    'benchmark_joint_pre_post_t1_60.py','benchmark_sequential_continuous_t1_60.py',
    'benchmark_peak_label_robustness.py','benchmark_stage_joint_search.py','uv.lock')


def equivalent_feedback(expected,actual):
    for key in ('success','trajectory_complete','solver_pass','other_pass','clearance_pass'):
        if expected[key]!=actual[key]:raise ValueError(f'Backend feedback differs: {key}')
    for key in ('velocity_rad_s','observed_velocity_rad_s','minimum_clearance_m'):
        x,y=expected[key],actual[key]
        if (x is None)!=(y is None) or x is not None and not np.isclose(x,y,rtol=1e-10,atol=1e-11):
            raise ValueError(f'Backend numerical observation differs: {key}: {x} vs {y}')
    if not np.allclose(_peaks(expected),_peaks(actual),rtol=1e-9,atol=1e-8):
        raise ValueError('Backend actual release peaks differ')


def _peaks(row):
    e=row['executed_release_extrema_deg']
    return np.array([e[stage][direction] for stage in ('pregrasp','postgrasp')
        for direction in ('negative','positive')])


def prepare(source,comparison,output,*,limit=None,budget=32,gp_maxiter=100):
    source,comparison,output=source.resolve(),comparison.resolve(),output.resolve()
    if budget<1 or gp_maxiter<1 or limit is not None and not 1<=limit<=60:
        raise ValueError('Invalid experiment budget/limit')
    old=read(source/'manifest.json');summary=read(source/'summary.json')
    if (not summary['complete'] or len(summary['cases'])!=60
            or any(sha(p)!=h for p,h in old['code_sha256'].items())
            or sha(SOURCE_PROTOCOL)!=old['protocol_sha256']
            or sha(Path(old['joint_source'])/'manifest.json')!=old['joint_manifest_sha256']):
        raise ValueError('Changed frozen source search dependencies/protocol/cohort')
    prior=read(comparison/'summary.json');prior_cases={r['case']:r for r in prior['cases']}
    reports={r['case']:r for r in summary['cases']};cases=[]
    for original in sorted(old['cases'],key=lambda c:c['case'])[:limit]:
        name=original['case'];report=reports[name]
        rows,inputs,nominal=read_history(source,original,report)
        initial=[dict(r,index=i,query_index=i) for i,r in enumerate(rows)]
        baseline=best_row(initial)
        if baseline['velocity_rad_s']!=report['best']['velocity_rad_s']:
            raise ValueError('Different sequential incumbent')
        root=output/'cases'/name;history=root/'history.json'
        immutable_json(history,dict(observations=rows,source_stages=inputs,nominal_sha256=nominal['sha256']))
        reference=prior_cases.get(name)
        if reference is not None and (not reference['complete'] or reference['adaptive_queries']!=32
                or reference['baseline']['velocity_rad_s']!=baseline['velocity_rad_s']):
            raise ValueError('Unpaired legacy T1 baseline/budget')
        cases.append(dict(case=name,source_case=original,task_id=original['task_id'],seed=original['seed'],
            maximum=original['design']['maximum_caps_deg'],history_path=str(history),history_sha256=sha(history),
            source_stage_sha256=inputs,baseline=baseline,nominal_sha256=nominal['sha256'],
            t1_reference=reference,initial_queries=len(rows)))
    manifest=dict(source=str(source),source_manifest_sha256=sha(source/'manifest.json'),
        source_summary_sha256=sha(source/'summary.json'),comparison=str(comparison),
        comparison_summary_sha256=sha(comparison/'summary.json'),cases=cases,limit=limit,
        settings=dict(additional_budget=budget,gp_maxiter=gp_maxiter,ema_weight=old['settings']['ema_weight'],
            master_seed=old['settings']['master_seed'],q=1,workers_do_not_affect_sampling=True),
        code_sha256={p:sha(p) for p in CODE_PATHS},protocol_sha256=sha(PROTOCOL),
        backend_code_sha256=code_fingerprint(),source_backend_matches_current=code_fingerprint()==old['backend_code_sha256'],
        method='SCBO joint refinement; NumPy/SciPy reproduction; binary and missing-output adaptations',
        oracle_audit='Replay every imported physical pair and old T1 best; verify full V/c/release/acceptance',
        history='same deduplicated POST->PRE observations as T1; joint64 and truth grids excluded',
        shutdown=False)
    path=output/'manifest.json'
    if path.exists() and read(path)!=manifest:raise ValueError('Changed SCBO resume configuration')
    immutable_json(path,manifest)
    return manifest


def verify_context(manifest):
    if (code_fingerprint()!=manifest['backend_code_sha256']
            or any(sha(p)!=h for p,h in manifest['code_sha256'].items())
            or sha(PROTOCOL)!=manifest['protocol_sha256']
            or sha(Path(manifest['source'])/'summary.json')!=manifest['source_summary_sha256']
            or sha(Path(manifest['comparison'])/'summary.json')!=manifest['comparison_summary_sha256']):
        raise ValueError('Changed current code/backend/frozen sources')


def run_case(job):
    case,manifest,output=job;verify_context(manifest)
    root=Path(output)/'cases'/case['case'];settings=manifest['settings']
    history=read(case['history_path'])['observations']
    if sha(case['history_path'])!=case['history_sha256']:raise ValueError('Changed imported history')
    for path,h in case['source_stage_sha256'].items():
        if sha(path)!=h:raise ValueError('Changed source checkpoint')
    for row in history:
        if sha(row['raw_trial_path'])!=row['raw_trial_sha256']:raise ValueError('Changed original trajectory')
    identity=digest(dict(case=case,settings=settings,code=manifest['code_sha256']))
    checkpoint=root/'search.json';state=None;timings=[]
    if checkpoint.exists():
        saved=read(checkpoint)
        if saved['configuration_sha256']!=identity:raise ValueError('Changed SCBO checkpoint')
        state=unpack(saved['state']);timings=saved['query_timings']
        for row in state['observations']:
            if sha(row['raw_trial_path'])!=row['raw_trial_sha256']:raise ValueError('Changed saved trajectory')
    if (root/'report.json').exists():
        report=read(root/'report.json')
        if report['configuration_sha256']!=identity or report['search_sha256']!=sha(checkpoint):
            raise ValueError('Changed completed report')
        return report
    source_case=case['source_case'];started=time.monotonic()
    base=replace(CounterfactualTrialSpec(**source_case['source_spec']),execution_mode='kinematic',
        sqp_loss_profile='delta_q_squared_only',sqp_loss_weights=(1.,0.,settings['ema_weight']),
        sqp_squared_acceleration_weight=0.,sqp_max_time_s=0.,ipopt_max_iterations=20,
        kinematic_check_table_collisions=True,kinematic_record_robot_table_clearance=True,
        kinematic_continue_after_table_contact=True,kinematic_sampling_stride=1)
    with patch('mujoco.mj_step',side_effect=AssertionError('Physics forbidden in annotation')):
        model,data,_,_,executor,metadata=_setup_trial(base,kinematic_only=True)
        if executor._pending_subtask_planners:raise ValueError('Require single complete subtask')
        nominal=dict(qpos=data.qpos.tolist(),qvel=data.qvel.tolist(),body_pos=model.body_pos.tolist(),
            frames=[dict(position=f.position.tolist(),rotation=f.rotation.tolist(),
                gripper_closed=f.gripper_closed,phase=f.phase) for f in executor.frames],metadata=metadata)
        nominal_hash=digest(nominal)
        if nominal_hash!=case['nominal_sha256']:raise ValueError('Current nominal/scene differs from source')
        immutable_json(root/'nominal.json',dict(nominal,sha256=nominal_hash))
        prepared=PreparedNominalTrial(model,data,base.robot_uid,tuple(executor.frames),metadata)
        audit_path=root/'oracle_audit.json'
        audit_records=[]
        audit_started=time.monotonic()
        for original in history+([case['t1_reference']['best']] if case['t1_reference'] else []):
            coords=original['actual_pre_caps_deg']+original['actual_post_caps_deg']
            current,seconds=evaluate(root/'oracle_audit',base,prepared,coords,nominal_hash,
                source_case['source_domain_randomization'])
            equivalent_feedback(original,current)
            audit_records.append(dict(original_path=original['raw_trial_path'],
                original_sha256=original['raw_trial_sha256'],new_path=current['raw_trial_path'],
                new_sha256=current['raw_trial_sha256'],feedback_seconds=seconds))
        audit=dict(complete=True,imported_pairs=len(history),t1_best_verified=case['t1_reference'] is not None,
            records=audit_records,current_invocation_seconds=time.monotonic()-audit_started)
        write_json(audit_path,audit)
        search=SCBOJointSearch(case['maximum'],stable_seed(settings['master_seed'],case['case'],'scbo_joint'),
            history,state=state,gp_maxiter=settings['gp_maxiter'])
        n0=len(history);target=n0+settings['additional_budget']
        print(json.dumps(dict(event='start',case=case['case'],oracle_audit_passed=True,
            initial=n0,extra_done=len(search.state['observations'])-n0,extra_target=settings['additional_budget'])),flush=True)
        while len(search.state['observations'])<target:
            coordinates=search.ask()
            row,seconds=evaluate(root,base,prepared,coordinates,nominal_hash,source_case['source_domain_randomization'])
            search.tell(coordinates,row)
            timings.append(dict(query=len(search.state['observations']),**search.last_timing,feedback_seconds=seconds))
            write_json(checkpoint,dict(configuration_sha256=identity,state=pack(search.state),query_timings=timings))
            extra=len(search.state['observations'])-n0
            if extra%4==0 or extra==settings['additional_budget']:
                best=best_row(search.state['observations'])
                print(json.dumps(dict(event='progress',case=case['case'],extra=extra,
                    gain_pct=100*(1-best['velocity_rad_s']/case['baseline']['velocity_rad_s']),
                    length=search.state['length'])),flush=True)
    verify_context(manifest)
    rows=search.state['observations'];best=best_row(rows)
    if len(rows)!=target or len(search.state['diagnostics'])!=settings['additional_budget']:
        raise ValueError('Wrong exact SCBO budget')
    for d in search.state['diagnostics']:
        if not d.get('restart_design'):
            prefix=rows[:d['after_queries']]
            if (any(rows[i]['trajectory_complete'] is not True for i in d['objective_indices'])
                    or d['objective_indices']!=d['clearance_indices']
                    or any(i>=len(prefix) for key in ('objective_indices','solver_indices','clearance_indices') for i in d[key])):
                raise ValueError('Invalid/future GP observations')
    report=dict(case=case['case'],task_id=case['task_id'],seed=case['seed'],complete=True,
        configuration_sha256=identity,initial_queries=n0,adaptive_queries=len(rows)-n0,
        baseline=case['baseline'],best=best,tolerance_annotation=peak_annotation(best),
        gain_over_sequential_pct=100*(1-best['velocity_rad_s']/case['baseline']['velocity_rad_s']),
        t1_best=case['t1_reference']['best'] if case['t1_reference'] else None,
        gain_over_t1_pct=100*(1-best['velocity_rad_s']/case['t1_reference']['best']['velocity_rad_s']) if case['t1_reference'] else None,
        curves=[dict(extra_budget=b,best=best_row(rows[:n0+b]),
            gain_pct=100*(1-best_row(rows[:n0+b])['velocity_rad_s']/case['baseline']['velocity_rad_s']))
            for b in (0,4,8,16,24,32) if b<=settings['additional_budget']],
        model_fit_seconds=sum(t['fit_seconds'] for t in timings),
        acquisition_seconds=sum(t['acquisition_seconds'] for t in timings),
        feedback_seconds=sum(t['feedback_seconds'] for t in timings),
        oracle_audit_sha256=sha(audit_path),current_invocation_seconds=time.monotonic()-started,
        gp_fit_nonconvergence_count=sum(not f['success'] for d in search.state['diagnostics']
            for f in d.get('gp_fits',{}).values()),
        search_path=str(checkpoint.resolve()),search_sha256=sha(checkpoint))
    write_json(root/'report.json',report)
    return report


def summarize(output,manifest,reports,errors,seconds):
    gains=[r['gain_over_sequential_pct'] for r in reports]
    paired=[r for r in reports if r['gain_over_t1_pct'] is not None]
    differences=[r['gain_over_t1_pct'] for r in paired]
    result=dict(complete=len(reports)==len(manifest['cases']) and not errors,
        expected_cases=len(manifest['cases']),completed_cases=len(reports),errors=errors,wall_seconds=seconds,
        mean_gain_pct=mean(gains) if gains else None,median_gain_pct=median(gains) if gains else None,
        over_point1_pct=sum(g>.1 for g in gains),over_1_pct=sum(g>1 for g in gains),
        paired_t1_cases=len(paired),mean_gain_over_t1_pct=mean(differences) if differences else None,
        median_gain_over_t1_pct=median(differences) if differences else None,
        paired_scbo_gain_over_sequential_pct=mean([r['gain_over_sequential_pct'] for r in paired]) if paired else None,
        paired_t1_gain_over_sequential_pct=mean([100*(1-r['t1_best']['velocity_rad_s']/r['baseline']['velocity_rad_s']) for r in paired]) if paired else None,
        scbo_better_by_over_point1_pct=sum(g>.1 for g in differences),t1_better_by_over_point1_pct=sum(g<-.1 for g in differences),
        cases=sorted(reports,key=lambda r:r['case']))
    write_json(output/'summary.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--comparison',type=Path,default=T1)
    parser.add_argument('--output',type=Path,default=OUTPUT);parser.add_argument('--limit',type=int)
    parser.add_argument('--workers',type=int,default=10);parser.add_argument('--additional-budget',type=int,default=32)
    parser.add_argument('--gp-maxiter',type=int,default=100);parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--run-first',type=int,help='Run only first N cases of the unchanged full manifest for preflight')
    args=parser.parse_args();os.environ.update(_THREAD_ENV)
    if args.workers<1:parser.error('Require positive workers')
    if args.run_first is not None and args.run_first<1:parser.error('Require positive preflight count')
    manifest=prepare(args.source,args.comparison,args.output,limit=args.limit,
        budget=args.additional_budget,gp_maxiter=args.gp_maxiter)
    print(json.dumps(dict(event='manifest',cases=len(manifest['cases']),extra=args.additional_budget,
        workers=args.workers,oracle_audit='all imported pairs + T1 selected best')),flush=True)
    if args.prepare_only:return
    started=time.monotonic();reports=[];errors=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_case,(c,manifest,str(args.output.resolve()))):c['case'] for c in manifest['cases'][:args.run_first]}
        for future in as_completed(futures):
            try:reports.append(future.result())
            except Exception as e:
                import traceback
                errors.append(dict(case=futures[future],error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc()))
            summarize(args.output,manifest,reports,errors,time.monotonic()-started)
            print(json.dumps(dict(event='case_finished',completed=len(reports),total=len(futures),errors=len(errors))),flush=True)
    result=summarize(args.output,manifest,reports,errors,time.monotonic()-started)
    if args.run_first is not None and len(reports)<len(manifest['cases']) and not errors:
        print(json.dumps(dict(event='preflight_complete',cases=len(reports),
            full_experiment_complete=False,resume='same command without --run-first')),flush=True)
        return
    if not result['complete']:raise SystemExit('Some cases failed; inspect summary.json; resume same command')
    write_json(args.output/'completion.json',dict(complete=True,manifest_sha256=sha(args.output/'manifest.json'),
        summary_sha256=sha(args.output/'summary.json')))


if __name__=='__main__':main()
