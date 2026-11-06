"""Exact-state continuation: reduced-initialization SCBO from extra16 to32."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import mean
import time
from unittest.mock import patch

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_pre_post_t1_60 import best_row, evaluate
from benchmark_paper_cbo import pack, unpack
from benchmark_post_then_pre_clearance import immutable_json
import benchmark_reduced_joint_scbo_sobol_60 as shared
from benchmark_reduced_joint_init_t1_60 import gain_summary, speed_gain, time_totals
from benchmark_scbo_warm_joint_60 import equivalent_feedback
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_sequential_continuous_t1_60 import peak_annotation
from benchmark_stage_joint_search import digest, read, sha
from scbo_joint_search import SCBOJointSearch
from tasktol.counterfactual.runner import CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial

SOURCE = Path('analysis_results/reduced_joint_scbo_sobol_60_extra16_20261021')
OUTPUT = Path('analysis_results/reduced_joint_scbo_60_extra32_20261021')
PROTOCOL = Path('experiment_records/2026-10-21_reduced_joint_scbo_32/protocol_zh.md')
CODE_PATHS = tuple(dict.fromkeys((__file__, *shared.CODE_PATHS, str(shared.PROTOCOL))))
BUDGETS = (16, 20, 24, 28, 32)


def validate_prefix(current, original):
    """Freeze observations, diagnostics, timing prefix and policy configuration."""
    a, b = unpack(current['state']), unpack(original['state'])
    if (a['observations'][:len(b['observations'])] != b['observations']
            or a['diagnostics'][:len(b['diagnostics'])] != b['diagnostics']
            or current['query_timings'][:len(original['query_timings'])] != original['query_timings']
            or a['configuration'] != b['configuration']
            or a['initial_queries'] != b['initial_queries']):
        raise ValueError('Changed original SCBO16 prefix/configuration')


def prepare(source, output):
    source, output = source.resolve(), output.resolve()
    old, summary, completion = (read(source/name) for name in
        ('manifest.json', 'summary.json', 'completion.json'))
    shared.verify_context(old)
    if (not summary['complete'] or len(summary['cases']) != 60
            or completion['manifest_sha256'] != sha(source/'manifest.json')
            or completion['summary_sha256'] != sha(source/'summary.json')):
        raise ValueError('Require frozen completed SCBO16 cohort')
    reports = {r['case']: r for r in summary['cases']}
    cases = []
    for original in old['cases']:
        root = source/'cases'/original['case']/'scbo'
        report, saved = read(root/'report.json'), read(root/'search.json')
        if (report != reports[original['case']]['methods']['scbo']
                or report['search_sha256'] != sha(root/'search.json')
                or report['adaptive_queries'] != 16):
            raise ValueError('Changed SCBO16 checkpoint/report')
        state = unpack(saved['state'])
        shared.audit_state(state, original, 'scbo', 16)
        if report['best'] != best_row(state['observations']):
            raise ValueError('Wrong original incumbent')
        cases.append(dict(original, scbo16=report,
            source_scbo_search_path=str(root/'search.json'),
            source_scbo_search_sha256=sha(root/'search.json'),
            source_scbo_report_path=str(root/'report.json'),
            source_scbo_report_sha256=sha(root/'report.json')))
    manifest = dict(source=str(source), source_hashes={name: sha(source/name) for name in
        ('manifest.json', 'summary.json', 'completion.json')}, cases=cases,
        settings=dict(old['settings'], previous_budget=16, additional_budget=32, newly_requested=16),
        code_sha256={p: sha(p) for p in CODE_PATHS}, protocol_sha256=sha(PROTOCOL),
        backend_code_sha256=old['backend_code_sha256'],
        continuation='unchanged packed SCBO policy state; initial+first16 frozen; no T1/Sobol feedback imported',
        comparison='SCBO16 and T1 extra16; not equal-query comparison with T1', shutdown=False)
    immutable_json(output/'manifest.json', manifest)
    return manifest


def verify_context(manifest):
    if (code_fingerprint() != manifest['backend_code_sha256']
            or sha(PROTOCOL) != manifest['protocol_sha256']
            or any(sha(p) != h for p, h in manifest['code_sha256'].items())
            or any(sha(Path(manifest['source'])/p) != h for p, h in manifest['source_hashes'].items())):
        raise ValueError('Changed continuation code/backend/protocol/source')


def run_case(job):
    case, manifest, output = job
    verify_context(manifest)
    for key in ('search', 'report'):
        if sha(case[f'source_scbo_{key}_path']) != case[f'source_scbo_{key}_sha256']:
            raise ValueError('Changed source SCBO16 files')
    original_saved = read(case['source_scbo_search_path'])
    root = Path(output)/'cases'/case['case']
    checkpoint, report_path = root/'search.json', root/'report.json'
    identity = digest(dict(case=case, settings=manifest['settings'], code=manifest['code_sha256']))
    if checkpoint.exists():
        saved = read(checkpoint)
        if saved['configuration_sha256'] != identity:
            raise ValueError('Changed continuation checkpoint identity')
    else:
        saved = dict(configuration_sha256=identity, state=deepcopy(original_saved['state']),
            query_timings=deepcopy(original_saved['query_timings']))
        write_json(checkpoint, saved)
    validate_prefix(saved, original_saved)
    state, timings = unpack(saved['state']), saved['query_timings']
    shared.audit_state(state, case, 'scbo', len(timings))
    if report_path.exists():
        report = read(report_path)
        if report['configuration_sha256'] != identity or report['search_sha256'] != sha(checkpoint):
            raise ValueError('Changed completed continuation')
        shared.audit_state(state, case, 'scbo', 32)
        return report
    source_case, settings = case['source_case'], manifest['settings']
    base = replace(CounterfactualTrialSpec(**source_case['source_spec']), execution_mode='kinematic',
        sqp_loss_profile='delta_q_squared_only', sqp_loss_weights=(1., 0., settings['ema_weight']),
        sqp_squared_acceleration_weight=0., sqp_max_time_s=0., ipopt_max_iterations=20,
        kinematic_check_table_collisions=True, kinematic_record_robot_table_clearance=True,
        kinematic_continue_after_table_contact=True, kinematic_sampling_stride=1)
    with patch('mujoco.mj_step', side_effect=AssertionError('Physics forbidden in annotation')):
        model, data, _, _, executor, metadata = _setup_trial(base, kinematic_only=True)
        if executor._pending_subtask_planners:
            raise ValueError('Require complete single-subtask nominal')
        nominal = dict(qpos=data.qpos.tolist(), qvel=data.qvel.tolist(), body_pos=model.body_pos.tolist(),
            frames=[dict(position=f.position.tolist(), rotation=f.rotation.tolist(),
                gripper_closed=f.gripper_closed, phase=f.phase) for f in executor.frames], metadata=metadata)
        if digest(nominal) != case['nominal_sha256']:
            raise ValueError('Current nominal/randomized scene differs from SCBO16')
        immutable_json(root/'nominal.json', dict(nominal, sha256=case['nominal_sha256']))
        prepared = PreparedNominalTrial(model, data, base.robot_uid, tuple(executor.frames), metadata)
        # Backend identity and all source raw hashes are checked above; selected
        # original/T1 incumbents are also replay-audited, never added to models.
        audits = []
        for old in (case['scbo16']['best'], case['t1']['best']):
            row, _ = evaluate(root/'oracle_audit', base, prepared,
                old['actual_pre_caps_deg']+old['actual_post_caps_deg'], case['nominal_sha256'],
                source_case['source_domain_randomization'])
            equivalent_feedback(old, row)
            audits.append(dict(source_path=old['raw_trial_path'], source_sha256=old['raw_trial_sha256'],
                current_path=row['raw_trial_path'], current_sha256=row['raw_trial_sha256']))
        write_json(root/'oracle_audit.json', dict(matched=True, records=audits,
            policy='SCBO16 and T1 selected points audit only; never extra training observations'))
        search = SCBOJointSearch(case['design']['maximum_caps_deg'], case['method_seeds']['scbo'],
            case['history'], state=state, gp_maxiter=settings['gp_maxiter'])
        n0 = len(case['history'])
        print(json.dumps(dict(event='start', case=case['case'], initial=n0,
            extra_done=len(timings), extra_target=32)), flush=True)
        while len(search.state['observations']) < n0+32:
            caps = search.ask()
            row, _ = evaluate(root, base, prepared, caps, case['nominal_sha256'],
                source_case['source_domain_randomization'])
            search.tell(caps, row)
            timings.append(dict(query=len(search.state['observations']), **search.last_timing,
                feedback_seconds=read(row['raw_trial_path'])['feedback_seconds']))
            saved = dict(configuration_sha256=identity, state=pack(search.state), query_timings=timings)
            write_json(checkpoint, saved)
            if len(timings) % 4 == 0:
                print(json.dumps(dict(event='progress', case=case['case'], extra=len(timings),
                    gain_vs_t1_pct=speed_gain(case['t1']['best'], best_row(search.state['observations'])))), flush=True)
    verify_context(manifest)
    validate_prefix(saved, original_saved)
    shared.audit_state(search.state, case, 'scbo', 32)
    rows, best = search.state['observations'], best_row(search.state['observations'])
    initial_time, extra_time = time_totals(case['initial_timings']), time_totals(timings)
    report = dict(case=case['case'], task_id=case['task_id'], seed=case['seed'], complete=True,
        configuration_sha256=identity, dimensions=case['design']['effective_dimensions'],
        initial_queries=n0, adaptive_queries=32, newly_requested_queries=16, queries=n0+32,
        best=best, scbo16_best=case['scbo16']['best'], t1_best=case['t1']['best'],
        gain_vs_t1_pct=speed_gain(case['t1']['best'], best),
        gain_vs_scbo16_pct=speed_gain(case['scbo16']['best'], best),
        tolerance_annotation=peak_annotation(best), timings=extra_time,
        new_timings=time_totals(timings[16:]),
        total_search_seconds=initial_time['total_seconds']+extra_time['total_seconds'],
        scbo16_total_seconds=case['scbo16']['total_search_seconds'],
        t1_total_seconds=case['t1']['timings']['total_seconds'],
        curves=[dict(extra_budget=b, best=best_row(rows[:n0+b]),
            gain_vs_t1_pct=speed_gain(case['t1']['best'], best_row(rows[:n0+b])),
            total_search_seconds=initial_time['total_seconds']+time_totals(timings[:b])['total_seconds'])
            for b in BUDGETS], original_prefix_unchanged=True,
        gp_fit_count=sum(len(d.get('gp_fits', {})) for d in search.state['diagnostics']),
        counted_restart_queries=sum(bool(d.get('restart_design')) for d in search.state['diagnostics']),
        gp_fit_warnings=[dict(after_queries=d['after_queries'], model=m, fit=f)
            for d in search.state['diagnostics'] for m, f in d.get('gp_fits', {}).items() if not f['success']],
        oracle_audit_sha256=sha(root/'oracle_audit.json'),
        search_path=str(checkpoint.resolve()), search_sha256=sha(checkpoint))
    write_json(report_path, report)
    return report


def summarize(output, manifest, reports, errors, seconds):
    former_bad = [r for r in reports if speed_gain(r['t1_best'], r['scbo16_best']) < -1]
    result = dict(complete=len(reports)==60 and not errors, expected_cases=60,
        completed_cases=len(reports), errors=errors, wall_seconds=seconds,
        gain_vs_t1=gain_summary([r['gain_vs_t1_pct'] for r in reports]),
        gain_vs_scbo16=gain_summary([r['gain_vs_scbo16_pct'] for r in reports]),
        qualified_cases=sum(r['best'] is not None for r in reports),
        previous_over1_loss_cases=len(former_bad),
        previous_over1_losses_recovered_to_within1=sum(r['gain_vs_t1_pct']>=-1 for r in former_bad),
        mean_search_seconds=mean(r['total_search_seconds'] for r in reports) if reports else None,
        mean_scbo16_seconds=mean(r['scbo16_total_seconds'] for r in reports) if reports else None,
        mean_t1_seconds=mean(r['t1_total_seconds'] for r in reports) if reports else None,
        mean_new_timings={k: mean(r['new_timings'][k] for r in reports) if reports else None
            for k in ('fit_seconds', 'acquisition_seconds', 'feedback_seconds', 'total_seconds')},
        gp_fit_count=sum(r['gp_fit_count'] for r in reports),
        gp_fit_warning_count=sum(len(r['gp_fit_warnings']) for r in reports),
        counted_restart_queries=sum(r['counted_restart_queries'] for r in reports),
        curves=[dict(extra_budget=b, **gain_summary([
            next(c['gain_vs_t1_pct'] for c in r['curves'] if c['extra_budget']==b) for r in reports]))
            for b in BUDGETS], cases=sorted(reports, key=lambda r:r['case']))
    write_json(output/'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--run-first', type=int)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.run_first is not None and not 1<=args.run_first<=60:
        parser.error('Require positive workers and preflight1..60')
    os.environ.update(_THREAD_ENV)
    manifest = prepare(args.source, args.output)
    print(json.dumps(dict(event='manifest', cases=60, newly_requested_queries=960, target_extra=32)), flush=True)
    if args.prepare_only:
        return
    started, reports, errors = time.monotonic(), [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case, (c, manifest, str(args.output.resolve()))): c['case']
            for c in manifest['cases'][:args.run_first]}
        for future in as_completed(futures):
            try:
                reports.append(future.result())
            except Exception as error:
                import traceback
                errors.append(dict(case=futures[future], error=f'{type(error).__name__}: {error}',
                    traceback=traceback.format_exc()))
            summarize(args.output, manifest, reports, errors, time.monotonic()-started)
            print(json.dumps(dict(event='case_finished', completed=len(reports), total=len(futures), errors=len(errors))), flush=True)
    result = summarize(args.output, manifest, reports, errors, time.monotonic()-started)
    if args.run_first is not None and len(reports)<60 and not errors:
        print(json.dumps(dict(event='preflight_complete', cases=len(reports))), flush=True)
        return
    if not result['complete']:
        raise SystemExit('Incomplete; inspect summary and resume identical command')
    write_json(args.output/'completion.json', dict(complete=True, cases=60,
        manifest_sha256=sha(args.output/'manifest.json'), summary_sha256=sha(args.output/'summary.json'),
        previous_adaptive_queries=960, new_adaptive_queries=960, total_adaptive_queries=1920))


if __name__ == '__main__':
    main()
