"""No upfront initialization: joint continuous T1, 16 TOTAL real queries."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import mean
import time
from unittest.mock import patch

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_pre_post_t1_60 import audit_search, best_row, evaluate
from benchmark_paper_cbo import pack, unpack
from benchmark_post_then_pre_clearance import immutable_json
import benchmark_reduced_joint_init_t1_60 as shared
from benchmark_scbo_warm_joint_60 import equivalent_feedback
from benchmark_sequential_continuous_t1_60 import peak_annotation
from benchmark_stage_joint_search import digest, read, sha
from cold_start_joint_t1_search import ColdStartJointT1Search, prior_first_caps
from tasktol.counterfactual.runner import CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial

SOURCE = Path('analysis_results/reduced_joint_init_t1_60_extra16_20261021')
OUTPUT = Path('analysis_results/cold_start_joint_t1_60_total16_20261021')
PROTOCOL = Path('experiment_records/2026-10-21_cold_start_joint_t1_60/protocol_zh.md')
CODE_PATHS = tuple(dict.fromkeys((__file__, 'cold_start_joint_t1_search.py',
    'continuous_history_t1_search.py', 'benchmark_reduced_joint_init_t1_60.py', *shared.CODE_PATHS)))
BUDGETS = (1, 4, 8, 12, 16)


def audit_cold_search(state, maximum, seed, total_budget):
    first, _ = prior_first_caps(maximum, seed)
    if (not state.get('cold_start_configuration', {}).get('bootstrap_counts_in_total_budget')
            or state['cold_start_configuration']['structured_initial_queries'] != 0
            or len(state['observations']) != total_budget
            or len(state['diagnostics']) != total_budget-1):
        raise ValueError('Cold-start budget must be one counted bootstrap + remaining T1 queries')
    design = dict(initial_caps_deg=[first], unique_initial_count=1, maximum_caps_deg=maximum)
    audit_search(state, design, total_budget-1)
    if [d['after_queries'] for d in state['diagnostics']] != list(range(1,total_budget)):
        raise ValueError('Missing posterior-driven decision after cold bootstrap')


def prepare(source, output, *, limit=None, total_budget=16):
    source, output = source.resolve(), output.resolve()
    if total_budget != 16 or limit is not None and not 1 <= limit <= 60:
        raise ValueError('Require total16, optional 1..60 cases')
    old, summary, completion = (read(source/name) for name in
        ('manifest.json','summary.json','completion.json'))
    shared.verify_context(old)
    if (not summary['complete'] or len(summary['cases']) != 60
            or completion['manifest_sha256'] != sha(source/'manifest.json')
            or completion['summary_sha256'] != sha(source/'summary.json')):
        raise ValueError('Need completed frozen full-anchor60 control')
    reports = {r['case']:r for r in summary['cases']}
    cases = []
    for original in sorted(old['cases'],key=lambda c:c['case'])[:limit]:
        report = reports[original['case']]
        root = source/'cases'/original['case']
        if report['search_sha256'] != sha(root/'search.json'):
            raise ValueError('Changed structured control checkpoint')
        rows = read(root/'search.json')['state']['observations']
        if len(rows) < total_budget:
            raise ValueError('No equal-total structured-control prefix')
        # No control observations below are ever passed to the search model.
        first, sobol_seed = prior_first_caps(original['design']['maximum_caps_deg'],
            original['source_case']['search_seed'])
        cases.append(dict(case=original['case'],task_id=original['task_id'],seed=original['seed'],
            source_case=original['source_case'], maximum=original['design']['maximum_caps_deg'],
            nominal_sha256=original['nominal_sha256'], first_caps_deg=first, first_sobol_seed=sobol_seed,
            control=report['best'], control_queries=report['queries'], control_timings=report['timings'],
            equal_total_control=best_row(rows[:total_budget]),
            source_report_path=str(root/'report.json'), source_report_sha256=sha(root/'report.json'),
            source_search_path=str(root/'search.json'), source_search_sha256=sha(root/'search.json')))
    settings = dict(old['settings'], total_budget=total_budget)
    settings.pop('additional_budget',None)
    manifest = dict(source=str(source),source_manifest_sha256=sha(source/'manifest.json'),
        source_summary_sha256=sha(source/'summary.json'), source_completion_sha256=sha(source/'completion.json'),
        settings=settings,cases=cases,limit=limit,code_sha256={p:sha(p) for p in CODE_PATHS},
        backend_code_sha256=old['backend_code_sha256'],protocol_sha256=sha(PROTOCOL),
        method='joint T1 cold start; no structured design; query1 Sobol prior tie; total16',
        initial_queries_outside_budget=0,bootstrap_queries_inside_budget=len(cases),
        posterior_driven_queries=15*len(cases),total_queries=16*len(cases),
        historical_observations_enter_models=False,shutdown=False)
    path = output/'manifest.json'
    if path.exists() and read(path) != manifest:
        raise ValueError('Changed cold-start resume settings')
    immutable_json(path,manifest)
    return manifest


def verify_context(manifest):
    source = Path(manifest['source'])
    if (shared.code_fingerprint() != manifest['backend_code_sha256']
            or any(sha(p) != h for p,h in manifest['code_sha256'].items())
            or sha(PROTOCOL) != manifest['protocol_sha256']
            or sha(source/'manifest.json') != manifest['source_manifest_sha256']
            or sha(source/'summary.json') != manifest['source_summary_sha256']
            or sha(source/'completion.json') != manifest['source_completion_sha256']):
        raise ValueError('Changed cold-start code, backend or paired control')


def run_case(job):
    case,manifest,output = job
    verify_context(manifest)
    if (sha(case['source_report_path']) != case['source_report_sha256']
            or sha(case['source_search_path']) != case['source_search_sha256']):
        raise ValueError('Changed structured reference')
    root = Path(output)/'cases'/case['case']
    identity = digest(dict(case=case,settings=manifest['settings'],code=manifest['code_sha256']))
    checkpoint = root/'search.json'
    state,timings = None,[]
    if checkpoint.exists():
        saved = read(checkpoint)
        if saved['configuration_sha256'] != identity:
            raise ValueError('Changed cold-start checkpoint')
        state,timings = unpack(saved['state']),saved['query_timings']
        for r in state['observations']:
            if sha(r['raw_trial_path']) != r['raw_trial_sha256']:
                raise ValueError('Changed saved cold-start feedback')
    original,settings = case['source_case'],manifest['settings']
    if (root/'report.json').exists():
        report = read(root/'report.json')
        if report['configuration_sha256'] != identity or report['search_sha256'] != sha(checkpoint):
            raise ValueError('Changed finished cold-start report')
        audit_cold_search(state,case['maximum'],original['search_seed'],settings['total_budget'])
        return report
    started = time.monotonic()
    base = replace(CounterfactualTrialSpec(**original['source_spec']), execution_mode='kinematic',
        sqp_loss_profile='delta_q_squared_only',sqp_loss_weights=(1.,0.,settings['ema_weight']),
        sqp_squared_acceleration_weight=0.,sqp_max_time_s=0.,ipopt_max_iterations=20,
        kinematic_check_table_collisions=True,kinematic_record_robot_table_clearance=True,
        kinematic_continue_after_table_contact=True,kinematic_sampling_stride=1)
    with patch('mujoco.mj_step',side_effect=AssertionError('Physics forbidden in annotation')):
        model,data,_,_,executor,metadata = _setup_trial(base,kinematic_only=True)
        if executor._pending_subtask_planners:
            raise ValueError('Require complete single-subtask nominal')
        nominal = dict(qpos=data.qpos.tolist(),qvel=data.qvel.tolist(),body_pos=model.body_pos.tolist(),
            frames=[dict(position=f.position.tolist(),rotation=f.rotation.tolist(),
                gripper_closed=f.gripper_closed,phase=f.phase) for f in executor.frames],metadata=metadata)
        nominal_hash = digest(nominal)
        if nominal_hash != case['nominal_sha256']:
            raise ValueError('Cold-start nominal/scene differs from control')
        immutable_json(root/'nominal.json',dict(nominal,sha256=nominal_hash))
        prepared = PreparedNominalTrial(model,data,base.robot_uid,tuple(executor.frames),metadata)
        control = case['control']
        reference,audit_seconds = evaluate(root/'oracle_audit',base,prepared,
            control['pre_caps_deg']+control['post_caps_deg'],nominal_hash,
            original['source_domain_randomization'])
        equivalent_feedback(control,reference)
        write_json(root/'oracle_audit.json',dict(matched=True,source=control,current=reference,
            feedback_seconds=audit_seconds,policy='separate audit; never entered in search or normalization'))
        search = ColdStartJointT1Search(case['maximum'],original['search_seed'],state=state,
            cache=Path(settings['cache']),burnin=settings['burnin'],mcmc_iters=settings['mcmc_iters'],
            sobol_points=settings['sobol_points'],restarts=settings['restarts'],
            optimizer_maxiter=settings['optimizer_maxiter'],duplicate_tolerance=settings['duplicate_tolerance'])
        print(json.dumps(dict(event='start',case=case['case'],initial_outside_budget=0,
            total=settings['total_budget'],resumed=len(search.state['observations']))),flush=True)
        while len(search.state['observations']) < settings['total_budget']:
            caps = search.ask()
            row,seconds = evaluate(root,base,prepared,caps,nominal_hash,original['source_domain_randomization'])
            search.tell_outcome(caps,row)
            n = len(search.state['observations'])
            search.state['observations'][-1].update({k:v for k,v in row.items()
                if k not in ('index','pre_caps_deg')})
            search.state['observations'][-1].update(query_index=n-1,
                selection_phase='counted_sobol_bootstrap' if n==1 else 'posterior_T1')
            timings.append(dict(query=n,**search.last_timing,feedback_seconds=seconds))
            write_json(checkpoint,dict(configuration_sha256=identity,state=pack(search.state),query_timings=timings))
            if n in BUDGETS:
                best = best_row(search.state['observations'])
                print(json.dumps(dict(event='progress',case=case['case'],query=n,
                    qualified_seen=sum(r['success'] for r in search.state['observations']),
                    gain_vs_structured16=shared.speed_gain(control,best))),flush=True)
    verify_context(manifest)
    audit_cold_search(search.state,case['maximum'],original['search_seed'],settings['total_budget'])
    rows = search.state['observations'];best = best_row(rows)
    report = dict(case=case['case'],task_id=case['task_id'],seed=case['seed'],complete=True,
        configuration_sha256=identity,initial_queries_outside_budget=0,bootstrap_queries=1,
        posterior_queries=len(rows)-1,queries=len(rows),best=best,control=control,
        equal_total_control=case['equal_total_control'],control_queries=case['control_queries'],
        gain_vs_structured16_pct=shared.speed_gain(control,best),
        gain_vs_equal_total16_pct=shared.speed_gain(case['equal_total_control'],best),
        qualified_queries=sum(r['success'] for r in rows),
        first_feasible_query=next((i+1 for i,r in enumerate(rows) if r['success']),None),
        tolerance_annotation=peak_annotation(best),
        curves=[dict(total_queries=b,best=best_row(rows[:b])) for b in BUDGETS],
        normalization=dict(objective=search.state['objective_normalization'],
            clearance=search.state['clearance_normalization']),
        timings=shared.time_totals(timings),control_timings=case['control_timings'],
        oracle_audit_seconds=audit_seconds,current_invocation_seconds=time.monotonic()-started,
        search_path=str(checkpoint.resolve()),search_sha256=sha(checkpoint))
    write_json(root/'report.json',report)
    return report


def summarize(output,manifest,reports,errors,seconds):
    rows = sorted(reports,key=lambda r:r['case'])
    result = dict(complete=len(rows)==len(manifest['cases']) and not errors,
        completed_cases=len(rows),expected_cases=len(manifest['cases']),errors=errors,wall_seconds=seconds,
        qualified_cases=sum(r['best'] is not None for r in rows),
        no_feasible_cases=[r['case'] for r in rows if r['best'] is None],
        queries=sum(r['queries'] for r in rows),
        gain_vs_structured_extra16_conditional=shared.gain_summary([r['gain_vs_structured16_pct'] for r in rows]),
        gain_vs_equal_total16_conditional=shared.gain_summary([r['gain_vs_equal_total16_pct'] for r in rows]),
        curves=[dict(total_queries=b,qualified_cases=sum(c['best'] is not None for r in rows
            for c in r['curves'] if c['total_queries']==b)) for b in BUDGETS],cases=rows)
    if rows:
        result['mean_search_seconds'] = mean(r['timings']['total_seconds'] for r in rows)
        result['mean_control_search_seconds'] = mean(r['control_timings']['total_seconds'] for r in rows)
    write_json(output/'summary.json',result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--run-first',type=int)
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args()
    if args.workers<1 or args.run_first is not None and args.run_first<1:
        parser.error('Require positive worker/preflight count')
    os.environ.update(_THREAD_ENV)
    manifest = prepare(args.source,args.output,limit=args.limit)
    print(json.dumps(dict(event='manifest',cases=len(manifest['cases']),total_queries=manifest['total_queries'],
        structured_initial_outside_budget=0,workers=args.workers)),flush=True)
    if args.prepare_only:return
    started,reports,errors = time.monotonic(),[],[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case,(c,manifest,str(args.output.resolve()))):c['case']
            for c in manifest['cases'][:args.run_first]}
        for f in as_completed(futures):
            try:reports.append(f.result())
            except Exception as error:
                import traceback
                errors.append(dict(case=futures[f],error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc()))
            result = summarize(args.output,manifest,reports,errors,time.monotonic()-started)
            print(json.dumps(dict(event='case_finished',completed=len(reports),total=len(futures),
                qualified=result['qualified_cases'],errors=len(errors))),flush=True)
    result = summarize(args.output,manifest,reports,errors,time.monotonic()-started)
    if args.run_first is not None and len(reports)<len(manifest['cases']) and not errors:
        print(json.dumps(dict(event='preflight_complete',cases=len(reports))),flush=True);return
    if not result['complete']:
        raise SystemExit('Some numerical/runner errors; inspect summary and resume identical command')
    write_json(args.output/'completion.json',dict(complete=True,
        manifest_sha256=sha(args.output/'manifest.json'),summary_sha256=sha(args.output/'summary.json'),
        queries=result['queries'],qualified_cases=result['qualified_cases']))


if __name__ == '__main__':main()
