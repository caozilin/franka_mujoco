"""Same reduced initial feedback + extra16: SCBO / Sobol vs frozen joint T1.

Only experiment scheduling and a nonadaptive sampling policy live here. Every
physical evaluation reuses the established public counterfactual evaluator.
"""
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

import numpy as np
from scipy.stats import qmc

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_pre_post_t1_60 import audit_search, best_row, evaluate
from benchmark_paper_cbo import pack, stable_seed, unpack
from benchmark_post_then_pre_clearance import immutable_json
import benchmark_reduced_joint_init_t1_60 as shared
from benchmark_scbo_warm_joint_60 import equivalent_feedback
from benchmark_sequential_continuous_t1_60 import peak_annotation
from benchmark_stage_joint_search import digest, read, sha
from scbo_joint_search import SCBOJointSearch
from tasktol.counterfactual.runner import CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial

SOURCE = Path('analysis_results/reduced_joint_init_t1_60_extra16_20261021')
OUTPUT = Path('analysis_results/reduced_joint_scbo_sobol_60_extra16_20261021')
PROTOCOL = Path('experiment_records/2026-10-21_reduced_joint_scbo_sobol_60/protocol_zh.md')
CODE_PATHS = tuple(dict.fromkeys((__file__, 'scbo_joint_search.py',
    'benchmark_reduced_joint_init_t1_60.py', *shared.CODE_PATHS, str(shared.PROTOCOL))))
BUDGETS = (0, 4, 8, 12, 16)
METHODS = ('scbo', 'sobol')


def sobol_design(maximum, seed, budget=16):
    """One complete scrambled base-2 block, with no skipping or thinning."""
    maximum = np.asarray(maximum, float)
    if (maximum.shape != (12,) or not np.isin(maximum, [0., 30.]).all()
            or not np.any(maximum) or budget != 16):
        raise ValueError('Require active declared 12D 0/30 domain and exactly16 points')
    active = np.flatnonzero(maximum)
    unit = qmc.Sobol(len(active), scramble=True, seed=seed).random_base2(4)
    points = np.zeros((budget, 12))
    points[:, active] = unit * maximum[active]
    return points.tolist()


class SobolJointSearch:
    """Fixed sequence: outcomes are recorded but never used for selecting x."""
    def __init__(self, maximum, seed, history, *, state=None):
        self.points = sobol_design(maximum, seed)
        self.history = [dict(deepcopy(r), index=i, query_index=i) for i, r in enumerate(history)]
        self.configuration = dict(maximum=list(maximum), seed=seed, budget=16,
            policy='scrambled Sobol random_base2(4); no skips; no outcome adaptation')
        self.state = deepcopy(state) if state is not None else dict(
            configuration=self.configuration, observations=deepcopy(self.history),
            initial_queries=len(history), diagnostics=[])
        if (self.state['configuration'] != self.configuration
                or self.state['observations'][:len(history)] != self.history):
            raise ValueError('Changed Sobol resume history or configuration')
        initial = [r['actual_pre_caps_deg'] + r['actual_post_caps_deg'] for r in history]
        if any(p in initial for p in self.points):
            raise ValueError('Sobol block overlaps initialization; do not silently thin sequence')
        self.pending = None
        self.last_timing = {}

    def ask(self):
        if self.pending is not None:
            raise RuntimeError('Tell required before ask')
        start = time.monotonic()
        i = len(self.state['observations']) - len(self.history)
        if not 0 <= i < 16:
            raise RuntimeError('Sobol budget exhausted')
        self.pending = list(self.points[i])
        self.last_timing = dict(fit_seconds=0., acquisition_seconds=time.monotonic()-start)
        return self.pending

    def tell(self, caps, row):
        if self.pending != caps or caps != row['actual_pre_caps_deg'] + row['actual_post_caps_deg']:
            raise ValueError('Wrong Sobol feedback coordinates')
        i = len(self.state['observations'])
        self.state['observations'].append(dict(deepcopy(row), index=i, query_index=i,
            pre_caps_deg=caps, search_caps_deg=caps, observation_source='additional_joint_sobol_query'))
        self.state['diagnostics'].append(dict(after_queries=i, fixed_sequence=True))
        self.pending = None


def prepare(source, output):
    source, output = source.resolve(), output.resolve()
    old, summary, completion = (read(source/name) for name in
        ('manifest.json', 'summary.json', 'completion.json'))
    shared.verify_context(old)
    if (not summary['complete'] or len(summary['cases']) != 60
            or old['settings']['additional_budget'] != 16
            or completion['manifest_sha256'] != sha(source/'manifest.json')
            or completion['summary_sha256'] != sha(source/'summary.json')):
        raise ValueError('Need completed frozen reduced-initialization60 T1 extra16')
    reports = {r['case']: r for r in summary['cases']}
    cases = []
    for c in sorted(old['cases'], key=lambda c: c['case']):
        root = source/'cases'/c['case']
        report, saved = reports[c['case']], read(root/'search.json')
        if (report != read(root/'report.json') or report['search_sha256'] != sha(root/'search.json')):
            raise ValueError('Changed T1 report or checkpoint')
        state = unpack(saved['state'])
        audit_search(state, c['design'], 16)
        n0 = c['design']['unique_initial_count']
        # T1's continuous-coordinate registry index need not be chronological.
        # SCBO/Sobol use chronological indices; preserve every physical datum.
        history = [dict(r, index=i, query_index=i)
            for i, r in enumerate(state['observations'][:n0])]
        if best_row(history) is None or report['best'] != best_row(state['observations']):
            raise ValueError('Invalid T1 incumbent or no qualified initial point')
        seed = c['source_case']['search_seed']
        cases.append(dict(case=c['case'], task_id=c['task_id'], seed=c['seed'],
            source_case=c['source_case'], design=c['design'], nominal_sha256=c['nominal_sha256'],
            history=history, t1=report,
            t1_search_path=str(root/'search.json'), t1_search_sha256=sha(root/'search.json'),
            t1_report_path=str(root/'report.json'), t1_report_sha256=sha(root/'report.json'),
            initial_timings=saved['query_timings'][:n0],
            method_seeds={m: stable_seed(seed, 'reduced_joint', m) for m in METHODS},
            method_order=list(METHODS if stable_seed(seed, 'method_order') % 2 else METHODS[::-1])))
    manifest = dict(source=str(source), cases=cases, settings=dict(old['settings'], gp_maxiter=100),
        source_hashes={name: sha(source/name) for name in ('manifest.json', 'summary.json', 'completion.json')},
        code_sha256={p: sha(p) for p in CODE_PATHS}, protocol_sha256=sha(PROTOCOL),
        backend_code_sha256=shared.code_fingerprint(),
        method='same audited reduced initial observations; SCBO / fixed Sobol block; extra16 each',
        initial_observations=600, additional_queries_per_method=960,
        historical_t1_reference=True, final_t1_observations_enter_new_models=False,
        shutdown=False)
    immutable_json(output/'manifest.json', manifest)
    return manifest


def verify_context(manifest):
    if (shared.code_fingerprint() != manifest['backend_code_sha256']
            or sha(PROTOCOL) != manifest['protocol_sha256']
            or any(sha(p) != h for p, h in manifest['code_sha256'].items())
            or any(sha(Path(manifest['source'])/p) != h for p, h in manifest['source_hashes'].items())):
        raise ValueError('Changed code/backend/protocol/source')


def audit_state(state, case, method, expected_extra):
    rows, history = state['observations'], case['history']
    n0 = len(history)
    if (len(rows) != n0 + expected_extra or len(state['diagnostics']) != expected_extra
            or rows[:n0] != history):
        raise ValueError('Wrong query budget or imported initial observations')
    points = [r['actual_pre_caps_deg'] + r['actual_post_caps_deg'] for r in rows]
    if len(set(map(tuple, points))) != len(points):
        raise ValueError('Duplicate physical evaluation')
    maximum = case['design']['maximum_caps_deg']
    for i, row in enumerate(rows):
        if (row['index'] != i or row['query_index'] != i or row['pre_caps_deg'] != points[i]
                or any(not 0 <= v <= u for v, u in zip(points[i], maximum))
                or sha(row['raw_trial_path']) != row['raw_trial_sha256']):
            raise ValueError('Changed coordinates or raw feedback')
        equivalent_feedback(row, read(row['raw_trial_path'])['row'])
        complete = row['trajectory_complete']
        if (row['solver_pass'] != complete
                or row['success'] != (complete and row['minimum_clearance_m'] >= .005)
                or not complete and (row['observed_velocity_rad_s'] is not None
                    or row['minimum_clearance_m'] is not None or row['velocity_rad_s'] is not None)):
            raise ValueError('Invalid full-trajectory observations or acceptance')
    if method == 'sobol':
        expected = sobol_design(maximum, case['method_seeds']['sobol'])[:expected_extra]
        if points[n0:] != expected:
            raise ValueError('Changed nonadaptive Sobol sequence')
    for i, d in enumerate(state['diagnostics']):
        count = n0+i
        if d['after_queries'] != count:
            raise ValueError('Nonchronological model fit')
        if method == 'scbo' and not d.get('restart_design'):
            region_start = min(d['solver_indices'])
            expected = [j for j in range(region_start, count) if rows[j]['trajectory_complete']]
            if (d['solver_indices'] != list(range(region_start, count))
                    or d['objective_indices'] != expected or d['clearance_indices'] != expected):
                raise ValueError('Invalid/missing/future GP training data')


def make_search(method, case, state=None):
    maximum, seed = case['design']['maximum_caps_deg'], case['method_seeds'][method]
    if method == 'scbo':
        return SCBOJointSearch(maximum, seed, case['history'], state=state, gp_maxiter=100)
    return SobolJointSearch(maximum, seed, case['history'], state=state)


def run_method(method, case, manifest, root, base, prepared):
    root = root/method
    checkpoint, report_path = root/'search.json', root/'report.json'
    identity = digest(dict(case=case, method=method, settings=manifest['settings'], code=manifest['code_sha256']))
    state, timings = None, []
    if checkpoint.exists():
        saved = read(checkpoint)
        if saved['configuration_sha256'] != identity:
            raise ValueError('Changed method checkpoint')
        state, timings = unpack(saved['state']), saved['query_timings']
        audit_state(state, case, method, len(timings))
    if report_path.exists():
        report = read(report_path)
        if report['configuration_sha256'] != identity or report['search_sha256'] != sha(checkpoint):
            raise ValueError('Changed completed method report')
        audit_state(state, case, method, 16)
        return report
    search = make_search(method, case, state)
    n0 = len(case['history'])
    print(json.dumps(dict(event='start', case=case['case'], method=method,
        initial=n0, extra_done=len(search.state['observations'])-n0, extra_target=16)), flush=True)
    while len(search.state['observations']) < n0+16:
        caps = search.ask()
        row, seconds = evaluate(root, base, prepared, caps, case['nominal_sha256'],
            case['source_case']['source_domain_randomization'])
        # If interrupted after raw save but before checkpoint, recover actual
        # historical evaluation time rather than reporting a free cached query.
        seconds = read(row['raw_trial_path'])['feedback_seconds']
        search.tell(caps, row)
        timings.append(dict(query=len(search.state['observations']),
            **search.last_timing, feedback_seconds=seconds))
        write_json(checkpoint, dict(configuration_sha256=identity, state=pack(search.state), query_timings=timings))
        extra = len(timings)
        if extra % 4 == 0:
            print(json.dumps(dict(event='progress', case=case['case'], method=method, extra=extra,
                gain_vs_t1_pct=shared.speed_gain(case['t1']['best'], best_row(search.state['observations'])))), flush=True)
    audit_state(search.state, case, method, 16)
    rows, best = search.state['observations'], best_row(search.state['observations'])
    initial_time = shared.time_totals(case['initial_timings'])
    extra_time = shared.time_totals(timings)
    report = dict(case=case['case'], method=method, complete=True, configuration_sha256=identity,
        dimensions=case['design']['effective_dimensions'], initial_queries=n0, adaptive_queries=16,
        queries=n0+16, initial_best=best_row(case['history']), best=best,
        gain_vs_t1_pct=shared.speed_gain(case['t1']['best'], best),
        gain_vs_initial_pct=shared.speed_gain(best_row(case['history']), best),
        qualified_queries=sum(r['success'] for r in rows), tolerance_annotation=peak_annotation(best),
        additional_timings=extra_time, common_initial_timings=initial_time,
        total_search_seconds=initial_time['total_seconds']+extra_time['total_seconds'],
        gp_fit_nonconvergence_count=sum(not f['success'] for d in search.state['diagnostics']
            for f in d.get('gp_fits', {}).values()),
        curves=[dict(extra_budget=b, best=best_row(rows[:n0+b]),
            additional_timings=shared.time_totals(timings[:b]),
            gain_vs_t1_same_budget_pct=shared.speed_gain(
                next(c['best'] for c in case['t1']['curves'] if c['extra_budget']==b),
                best_row(rows[:n0+b]))) for b in BUDGETS],
        search_path=str(checkpoint.resolve()), search_sha256=sha(checkpoint))
    write_json(report_path, report)
    return report


def run_case(job):
    case, manifest, output = job
    verify_context(manifest)
    for key in ('search', 'report'):
        if sha(case[f't1_{key}_path']) != case[f't1_{key}_sha256']:
            raise ValueError('Changed per-case T1 control')
    root, settings = Path(output)/'cases'/case['case'], manifest['settings']
    original = case['source_case']
    base = replace(CounterfactualTrialSpec(**original['source_spec']), execution_mode='kinematic',
        sqp_loss_profile='delta_q_squared_only', sqp_loss_weights=(1., 0., settings['ema_weight']),
        sqp_squared_acceleration_weight=0., sqp_max_time_s=0., ipopt_max_iterations=20,
        kinematic_check_table_collisions=True, kinematic_record_robot_table_clearance=True,
        kinematic_continue_after_table_contact=True, kinematic_sampling_stride=1)
    with patch('mujoco.mj_step', side_effect=AssertionError('Physics forbidden in annotation')):
        model, data, _, _, executor, metadata = _setup_trial(base, kinematic_only=True)
        if executor._pending_subtask_planners:
            raise ValueError('Require complete single-subtask frozen nominal')
        nominal = dict(qpos=data.qpos.tolist(), qvel=data.qvel.tolist(), body_pos=model.body_pos.tolist(),
            frames=[dict(position=f.position.tolist(), rotation=f.rotation.tolist(),
                gripper_closed=f.gripper_closed, phase=f.phase) for f in executor.frames], metadata=metadata)
        if digest(nominal) != case['nominal_sha256']:
            raise ValueError('Current nominal or randomized scene differs from source')
        immutable_json(root/'nominal.json', dict(nominal, sha256=case['nominal_sha256']))
        prepared = PreparedNominalTrial(model, data, base.robot_uid, tuple(executor.frames), metadata)
        audits = []
        # All initial feedback may train models, final T1 best is audit only.
        for row in case['history'] + [case['t1']['best']]:
            if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
                raise ValueError('Changed source raw feedback')
            caps = row['actual_pre_caps_deg'] + row['actual_post_caps_deg']
            current, _ = evaluate(root/'oracle_audit', base, prepared, caps,
                case['nominal_sha256'], original['source_domain_randomization'])
            equivalent_feedback(row, current)
            audits.append(dict(source_path=row['raw_trial_path'], source_sha256=row['raw_trial_sha256'],
                current_path=current['raw_trial_path'], current_sha256=current['raw_trial_sha256'],
                feedback_seconds=read(current['raw_trial_path'])['feedback_seconds']))
        write_json(root/'oracle_audit.json', dict(matched=True, records=audits,
            policy='replay validation only; models import source initial prefix, never final T1 best'))
        results = {m: run_method(m, case, manifest, root, base, prepared) for m in case['method_order']}
    verify_context(manifest)
    report = dict(case=case['case'], task_id=case['task_id'], seed=case['seed'], complete=True,
        dimensions=case['design']['effective_dimensions'], initial_queries=len(case['history']),
        t1=case['t1'], methods=results, oracle_audit_sha256=sha(root/'oracle_audit.json'))
    write_json(root/'report.json', report)
    return report


def summarize(output, manifest, reports, errors, seconds):
    methods = {}
    for method in METHODS:
        rows = [r['methods'][method] for r in reports]
        methods[method] = dict(cases=len(rows), qualified_cases=sum(r['best'] is not None for r in rows),
            gain_vs_t1=shared.gain_summary([r['gain_vs_t1_pct'] for r in rows]),
            gain_vs_initial=shared.gain_summary([r['gain_vs_initial_pct'] for r in rows]),
            mean_additional_timings={k: mean(r['additional_timings'][k] for r in rows) if rows else None
                for k in ('fit_seconds', 'acquisition_seconds', 'feedback_seconds', 'total_seconds')},
            mean_total_search_seconds=mean(r['total_search_seconds'] for r in rows) if rows else None,
            gp_fit_nonconvergence_count=sum(r['gp_fit_nonconvergence_count'] for r in rows),
            curves=[dict(extra_budget=b, **shared.gain_summary([
                next(c['gain_vs_t1_same_budget_pct'] for c in r['curves'] if c['extra_budget']==b)
                for r in rows])) for b in BUDGETS])
    result = dict(complete=len(reports)==len(manifest['cases']) and not errors,
        expected_cases=len(manifest['cases']), completed_cases=len(reports), errors=errors,
        wall_seconds=seconds, methods=methods,
        mean_historical_t1_total_seconds=mean(r['t1']['timings']['total_seconds'] for r in reports) if reports else None,
        cases=sorted(reports, key=lambda r: r['case']))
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
    if args.workers < 1 or args.run_first is not None and not 1 <= args.run_first <= 60:
        parser.error('Require positive workers and optional preflight 1..60')
    os.environ.update(_THREAD_ENV)
    manifest = prepare(args.source, args.output)
    print(json.dumps(dict(event='manifest', cases=60, initial=600,
        additional_per_method=960, workers=args.workers)), flush=True)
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
            print(json.dumps(dict(event='case_finished', completed=len(reports),
                total=len(futures), errors=len(errors))), flush=True)
    result = summarize(args.output, manifest, reports, errors, time.monotonic()-started)
    if args.run_first is not None and len(reports)<60 and not errors:
        print(json.dumps(dict(event='preflight_complete', cases=len(reports))), flush=True)
        return
    if not result['complete']:
        raise SystemExit('Cases failed; inspect summary.json; identical command resumes safely')
    write_json(args.output/'completion.json', dict(complete=True,
        manifest_sha256=sha(args.output/'manifest.json'), summary_sha256=sha(args.output/'summary.json'),
        cases=60, additional_queries_per_method=960, imported_initial_observations=600))


if __name__ == '__main__':
    main()
