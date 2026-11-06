"""Continuous PRE+POST T1, four deduplicated face designs plus 64 queries.

Only search scheduling, observation formatting and provenance live here. Every
trajectory is evaluated by the public counterfactual backend with a frozen
PreparedNominalTrial; there is no experiment-specific control/physics loop.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import time
from unittest.mock import patch

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import environment_manifest, pack, stable_seed, unpack
from benchmark_peak_label_robustness import with_caps
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import digest, read, sha
from benchmark_three_model_uncensored import full_table_failure
from continuous_t1_search import CONTINUOUS_CACHE, ContinuousPrePostT1Search
from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial,
    run_counterfactual_trial,
)
from tasktol.tolerance.grid import box_corner_initial_caps

SOURCE = Path('analysis_results/pre60_velocity_four_metrics_20261014')
DOMAIN_SOURCE = Path('analysis_results/full30_pre_joint60_extra16_20261014/manifest.json')
OUTPUT = Path('analysis_results/joint_pre_post_t1_60_extra64_20261019')
PROTOCOL = Path('experiment_records/2026-10-19_joint_pre_post_t1_60/protocol_zh.md')
CODE_PATHS = (__file__, 'continuous_t1_search.py', 'continuous_tolerance_design.py',
    'benchmark_paper_cbo.py', 'benchmark_paper_cbo_ablation.py',
    'benchmark_paper_cbo_clearance_only.py', 'benchmark_three_model_cbo.py',
    'benchmark_three_model_uncensored.py', 'benchmark_peak_label_robustness.py',
    'tasktol/tolerance/grid.py', 'uv.lock')
BUDGETS = (0, 8, 16, 32, 48, 64)


def joint_initial_design(pre_maximum, post_maximum):
    pre, post = np.asarray(pre_maximum, float), np.asarray(post_maximum, float)
    if (pre.shape != (6,) or post.shape != (6,)
            or not np.isfinite(np.r_[pre, post]).all()
            or np.any(np.r_[pre, post] < 0) or np.any(np.r_[pre, post] > 30)):
        raise ValueError('Require six finite declared maxima within 0..30 degrees per stage')
    pre_points, post_points = box_corner_initial_caps(pre), box_corner_initial_caps(post)
    groups = [
        ('post30_pre_design', [list(p) + post.tolist() for p in pre_points]),
        ('post0_pre_design', [list(p) + [0.] * 6 for p in pre_points]),
        ('pre0_post_design', [[0.] * 6 + list(p) for p in post_points]),
        ('pre30_post_design', [pre.tolist() + list(p) for p in post_points]),
    ]
    points, origins, lookup = [], [], {}
    for name, group in groups:
        for point in group:
            key = tuple(point)
            if key not in lookup:
                lookup[key] = len(points)
                points.append(point)
                origins.append([])
            origins[lookup[key]].append(name)
    return dict(maximum_caps_deg=pre.tolist() + post.tolist(),
        initial_caps_deg=points, initial_origins=origins,
        raw_initial_count=sum(len(g) for _, g in groups),
        unique_initial_count=len(points), group_order=[n for n, _ in groups],
        pre_dimensions=int(np.count_nonzero(pre)), post_dimensions=int(np.count_nonzero(post)),
        effective_dimensions=int(np.count_nonzero(np.r_[pre, post])),
        policy='full declared30; four endpoint faces; stable first-occurrence dedup; no peak clipping')


def result_outcome(result):
    """Map formal full-trajectory evidence to unchanged T1 observation fields."""
    e = result['evaluation']
    if e['physics_steps'] != 0:
        raise ValueError('Joint annotation must not execute physics')
    if result['termination_reason'].startswith('runner_error:'):
        raise RuntimeError(e.get('error', result['termination_reason']))
    admissible = bool(e.get('kinematic_feasible_without_table', False))
    complete = bool(e['trajectory_complete'] and admissible)
    clearance = e.get('robot_table_clearance', {}).get('distribution', {}).get('minimum_m')
    speed = result['trajectory_kinematics']['mean_joint_velocity_rad_s']
    if complete and (clearance is None or not math.isfinite(clearance)
                     or speed is None or not math.isfinite(speed) or speed < 0):
        raise ValueError('Complete admissible trajectory lacks finite full V/clearance')
    qualified = bool(complete and clearance >= .005)
    reason = ('robot_table_clearance' if complete and not qualified
              else result['termination_reason'])
    return dict(success=qualified, velocity_rad_s=float(speed) if qualified else None,
        observed_velocity_rad_s=float(speed) if complete else None,
        trajectory_complete=complete, raw_trajectory_complete=bool(e['trajectory_complete']),
        completion_provenance='explicit_executor_state',
        solver_pass=complete, solver_provenance='complete_kinematic_admissibility_without_table',
        other_pass=True if complete else None,
        clearance_pass=bool(clearance >= .005) if complete else None,
        minimum_clearance_m=float(clearance) if complete else None,
        censored_clearance_upper_bound_m=None, reason=reason)


def physical_row(row):
    """Public reports always expose physical six-entry PRE and POST boxes."""
    return dict(row, pre_caps_deg=row['actual_pre_caps_deg'],
                post_caps_deg=row['actual_post_caps_deg'])


def validate_source_metadata(expected, actual, path='domain_randomization'):
    """Permit new diagnostic keys, never changed historical scene values."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key, value in expected.items():
            if key not in actual:
                raise ValueError(f'Missing historical scene field: {path}.{key}')
            validate_source_metadata(value, actual[key], f'{path}.{key}')
    elif expected != actual:
        raise ValueError(f'Changed historical scene value: {path}')


def best_row(rows):
    good = [r for r in rows if r['success']]
    return physical_row(min(good, key=lambda r: (r['velocity_rad_s'], r.get('query_index', r['index'])))) if good else None


def prepare(source, output, *, limit=None, additional_budget=64, sobol_points=1024,
            restarts=8, optimizer_maxiter=100, ema_weight=1.):
    source, output = source.resolve(), output.resolve()
    manifest_path = output / 'manifest.json'
    settings = dict(additional_budget=additional_budget, sobol_points=sobol_points,
        restarts=restarts, optimizer_maxiter=optimizer_maxiter, duplicate_tolerance=1e-8,
        burnin=100, mcmc_iters=10, master_seed=20261019, ema_weight=ema_weight,
        cache=str(CONTINUOUS_CACHE.resolve()), limit=limit)
    if manifest_path.exists():
        manifest = read(manifest_path)
        if manifest['settings'] != settings or manifest['source'] != str(source):
            raise ValueError('Changed experiment/resume settings')
        verify_context(manifest)
        return manifest
    if additional_budget < 1 or limit is not None and not 1 <= limit <= 60:
        raise ValueError('Require positive budget and optional 1..60 limit')
    reports = read(source / 'summary.json')['cases']
    domains = {c['case']: c for c in read(DOMAIN_SOURCE)['cases']}
    if len(reports) != 60 or len({r['case'] for r in reports}) != 60:
        raise ValueError('Require the existing completed 60-instance cohort')
    cases = []
    for report in sorted(reports, key=lambda c: c['case'])[:limit]:
        source_case = domains[report['case']]
        old = report['best']
        path = old['measurement_raw_path']
        if sha(path) != old['measurement_raw_sha256']:
            raise ValueError('Changed historical two-stage selected trial')
        raw = read(path)
        config = source_case['config']
        if config['semantic_subtask_count'] != 1 or config['semantic_subtask_index'] != 0:
            raise ValueError('This cohort must consist of individual single-subtask instances')
        if config['environment_randomization_probability'] != 1.:
            raise ValueError('Require domain randomization for every case')
        design = joint_initial_design(config['full30_pre_caps_deg'], config['full30_post_caps_deg'])
        if not design['effective_dimensions']:
            raise ValueError('A fully strict case cannot receive 64 distinct adaptive queries')
        cases.append(dict(case=report['case'], task_id=report['task_id'], seed=report['seed'],
            group=source_case['group'], design=design,
            source_raw_path=path, source_raw_sha256=old['measurement_raw_sha256'],
            source_spec=raw['rollout']['counterfactual_result']['spec'],
            historical_pre_caps_deg=old['pre_caps_deg'], historical_post_caps_deg=old['post_caps_deg'],
            historical_velocity_rad_s=old['metrics']['velocity_rad_s'],
            historical_acquisition='T1_J query pool, reranked by speed; fixed historical POST',
            source_domain_randomization=raw['rollout']['counterfactual_result']['domain_randomization'],
            search_seed=stable_seed(settings['master_seed'], report['case'], 'joint_pre_post_t1')))
    manifest = dict(source=str(source), source_summary_sha256=sha(source/'summary.json'),
        domain_source=str(DOMAIN_SOURCE.resolve()), domain_source_sha256=sha(DOMAIN_SOURCE),
        settings=settings, cases=cases, code_sha256={p: sha(p) for p in CODE_PATHS},
        backend_code_sha256=code_fingerprint(), protocol_sha256=sha(PROTOCOL),
        environment=environment_manifest(CONTINUOUS_CACHE),
        method='T1: V GP + complete kinematic admissibility classifier + clearance GP',
        objective='full trajectory mean joint velocity only; no J/release objective',
        controller='same public backend; delta-q squared + nominal-action EMA release',
        historical_comparison='old pair replayed under current generator; NOT a fresh same-budget sequential search',
        warmstart=False, historical_results_enter_models=False,
        initial_queries=sum(c['design']['unique_initial_count'] for c in cases),
        adaptive_queries=len(cases)*additional_budget, shutdown=False)
    immutable_json(manifest_path, manifest)
    return manifest


def verify_context(manifest):
    if (code_fingerprint() != manifest['backend_code_sha256']
            or any(sha(p) != h for p, h in manifest['code_sha256'].items())
            or sha(PROTOCOL) != manifest['protocol_sha256']
            or sha(Path(manifest['source'])/'summary.json') != manifest['source_summary_sha256']
            or sha(manifest['domain_source']) != manifest['domain_source_sha256']):
        raise ValueError('Frozen experiment/backend/source changed')


def evaluate(root, base, prepared, coordinates, nominal_sha256, source_randomization):
    caps = np.asarray(coordinates, float).reshape(2, 6)
    spec = with_caps(base, caps)
    key = digest([float(v).hex() for v in caps.ravel()])
    path = root / 'evaluations' / key / 'trial.json'
    identity = digest(dict(spec=asdict(spec), nominal_sha256=nominal_sha256))
    if path.exists():
        saved = read(path)
        if saved['identity_sha256'] != identity:
            raise ValueError('Changed cached full pair or frozen nominal')
        return dict(saved['row'], raw_trial_path=str(path), raw_trial_sha256=sha(path)), 0.
    started = time.monotonic()
    result = run_counterfactual_trial(spec, prepared_nominal=prepared).as_dict()
    elapsed = time.monotonic() - started
    validate_source_metadata(source_randomization, result['domain_randomization'])
    row = result_outcome(result)
    extrema = result['evaluation']['sqp_subtask_stage_release_extrema_deg'][0]
    row.update(actual_pre_caps_deg=caps[0].tolist(), actual_post_caps_deg=caps[1].tolist(),
        search_caps_deg=caps.ravel().tolist(), executed_release_extrema_deg=extrema)
    write_json(path, dict(identity_sha256=identity, nominal_sha256=nominal_sha256,
                         row=row, feedback_seconds=elapsed, result=result))
    return dict(row, raw_trial_path=str(path), raw_trial_sha256=sha(path)), elapsed


def audit_search(state, design, additional_budget):
    rows = state['observations']
    n0 = design['unique_initial_count']
    if len(rows) != n0 + additional_budget:
        raise ValueError('Joint budget is not initialization + exact additional64')
    if [r['pre_caps_deg'] for r in rows[:n0]] != design['initial_caps_deg']:
        raise ValueError('Wrong four-group initialization order')
    if len({r['index'] for r in rows}) != len(rows):
        raise ValueError('Repeated joint coordinate registration')
    for row in rows:
        coords = row['actual_pre_caps_deg'] + row['actual_post_caps_deg']
        if (row['pre_caps_deg'] != coords or state['continuous_points'][row['index']] != coords
                or any(not 0 <= v <= u for v, u in zip(coords, design['maximum_caps_deg']))
                or sha(row['raw_trial_path']) != row['raw_trial_sha256']):
            raise ValueError('Changed coordinates, domain or raw feedback')
        if row['success'] and (not row['trajectory_complete'] or row['minimum_clearance_m'] < .005):
            raise ValueError('Invalid qualified joint incumbent')
    for d in state['diagnostics']:
        prefix = rows[:d['after_queries']]
        expected = {r['index'] for r in prefix if r['success'] or full_table_failure(r)}
        if (set(d['objective_indices']) != expected
                or set(d['clearance_indices']) != {r['index'] for r in prefix if r['trajectory_complete']}
                or set(d['solver_indices']) != {r['index'] for r in prefix}):
            raise ValueError('Invalid/future observations entered a joint model')


def run_case(job):
    case, manifest, output = job
    if code_fingerprint() != manifest['backend_code_sha256']:
        raise ValueError('Changed backend in worker')
    if sha(case['source_raw_path']) != case['source_raw_sha256']:
        raise ValueError('Changed source raw')
    root = Path(output) / 'cases' / case['case']
    identity = digest(dict(case=case, settings=manifest['settings'], code=manifest['code_sha256']))
    checkpoint = root / 'search.json'
    state, timings = None, []
    if checkpoint.exists():
        saved = read(checkpoint)
        if saved['configuration_sha256'] != identity:
            raise ValueError('Changed joint checkpoint configuration')
        state, timings = unpack(saved['state']), saved['query_timings']
        for row in state['observations']:
            if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
                raise ValueError('Changed saved feedback')
    if (root/'report.json').exists():
        report = read(root/'report.json')
        if report['configuration_sha256'] != identity or report['search_sha256'] != sha(checkpoint):
            raise ValueError('Changed completed report/checkpoint')
        audit_search(state, case['design'], manifest['settings']['additional_budget'])
        return report
    settings = manifest['settings']
    base = replace(CounterfactualTrialSpec(**case['source_spec']), execution_mode='kinematic',
        sqp_loss_profile='delta_q_squared_only', sqp_loss_weights=(1., 0., settings['ema_weight']),
        sqp_squared_acceleration_weight=0., sqp_max_time_s=0., ipopt_max_iterations=20,
        kinematic_check_table_collisions=True, kinematic_record_robot_table_clearance=True,
        kinematic_continue_after_table_contact=True, kinematic_sampling_stride=1)
    started = time.monotonic()
    with patch('mujoco.mj_step', side_effect=AssertionError('Physics forbidden in annotation')):
        model, data, _, _, executor, metadata = _setup_trial(base, kinematic_only=True)
        if executor._pending_subtask_planners:
            raise ValueError('Require a frozen complete single-subtask nominal plan')
        nominal = dict(qpos=data.qpos.tolist(), qvel=data.qvel.tolist(), body_pos=model.body_pos.tolist(),
            frames=[dict(position=f.position.tolist(), rotation=f.rotation.tolist(),
                         gripper_closed=f.gripper_closed, phase=f.phase) for f in executor.frames],
            metadata=metadata)
        nominal_hash = digest(nominal)
        immutable_json(root/'nominal.json', dict(nominal, sha256=nominal_hash))
        prepared = PreparedNominalTrial(model, data, base.robot_uid, tuple(executor.frames), metadata)
        baseline_caps = case['historical_pre_caps_deg'] + case['historical_post_caps_deg']
        baseline, baseline_seconds = evaluate(root, base, prepared, baseline_caps, nominal_hash,
                                              case['source_domain_randomization'])
        baseline['index'] = -1
        immutable_json(root/'baseline.json', dict(row=baseline,
            interpretation='historical speed-selected pair replayed, excluded from BO unless explicitly asked'))
        search = ContinuousPrePostT1Search(case['design']['maximum_caps_deg'], case['search_seed'],
            initial_caps=case['design']['initial_caps_deg'], state=state, cache=Path(settings['cache']),
            burnin=settings['burnin'], mcmc_iters=settings['mcmc_iters'],
            sobol_points=settings['sobol_points'], restarts=settings['restarts'],
            optimizer_maxiter=settings['optimizer_maxiter'], duplicate_tolerance=settings['duplicate_tolerance'])
        n0 = case['design']['unique_initial_count']
        target = n0 + settings['additional_budget']
        print(json.dumps(dict(event='start', case=case['case'], resumed_queries=len(search.state['observations']),
                              initial=n0, total=target)), flush=True)
        while len(search.state['observations']) < target:
            coordinates = search.ask()
            row, feedback_seconds = evaluate(root, base, prepared, coordinates, nominal_hash,
                                              case['source_domain_randomization'])
            search.tell_outcome(coordinates, row)
            search.state['observations'][-1].update({k: v for k, v in row.items() if k not in ('index', 'pre_caps_deg')})
            n = len(search.state['observations'])
            search.state['observations'][-1]['query_index'] = n-1
            timings.append(dict(query=n, **search.last_timing, feedback_seconds=feedback_seconds))
            write_json(checkpoint, dict(configuration_sha256=identity,
                state=pack(search.state), query_timings=timings))
            if n == n0 or n > n0 and (n-n0) % 8 == 0:
                best = best_row(search.state['observations'])
                print(json.dumps(dict(event='progress', case=case['case'], query=n, initial=n0,
                    adaptive=max(0, n-n0), best_velocity=None if best is None else best['velocity_rad_s'])), flush=True)
    audit_search(search.state, case['design'], settings['additional_budget'])
    rows = search.state['observations']
    curves = [dict(extra_budget=b, best=best_row(rows[:n0+b]))
              for b in BUDGETS if b <= settings['additional_budget']]
    best = best_row(rows)
    gain = (100*(1-best['velocity_rad_s']/baseline['velocity_rad_s'])
            if best is not None and baseline['success'] else None)
    report = dict(case=case['case'], task_id=case['task_id'], seed=case['seed'],
        complete=True, configuration_sha256=identity,
        dimensions=case['design']['effective_dimensions'], initial_queries=n0,
        adaptive_queries=settings['additional_budget'], queries=len(rows),
        qualified_queries=sum(r['success'] for r in rows),
        full_table_only_failures=sum(full_table_failure(r) for r in rows),
        incomplete_queries=sum(not r['trajectory_complete'] for r in rows),
        best=best, curves=curves, baseline_current=physical_row(baseline),
        historical_velocity_rad_s=case['historical_velocity_rad_s'],
        improvement_over_replayed_historical_pair_pct=gain,
        comparison_scope='same current generator replay of historical pair, not equal-budget sequential-search ablation',
        model_fit_seconds=sum(t['fit_seconds'] for t in timings),
        acquisition_seconds=sum(t['acquisition_seconds'] for t in timings),
        feedback_seconds=sum(t['feedback_seconds'] for t in timings),
        comparator_feedback_seconds=baseline_seconds, current_invocation_seconds=time.monotonic()-started,
        search_path=str(checkpoint.resolve()), search_sha256=sha(checkpoint))
    write_json(root/'report.json', report)
    return report


def summarize(output, manifest, reports, errors, wall_seconds):
    reports = sorted(reports, key=lambda r: r['case'])
    gains = [r['improvement_over_replayed_historical_pair_pct'] for r in reports
             if r['improvement_over_replayed_historical_pair_pct'] is not None]
    summary = dict(complete=len(reports) == len(manifest['cases']) and not errors,
        expected_cases=len(manifest['cases']), completed_cases=len(reports), errors=errors,
        qualified_cases=sum(r['best'] is not None for r in reports),
        initial_queries=sum(r['initial_queries'] for r in reports),
        adaptive_queries=sum(r['adaptive_queries'] for r in reports),
        expected_initial_queries=manifest['initial_queries'], expected_adaptive_queries=manifest['adaptive_queries'],
        wall_seconds=wall_seconds, baseline_qualified_cases=sum(r['baseline_current']['success'] for r in reports),
        mean_improvement_pct=mean(gains) if gains else None,
        median_improvement_pct=median(gains) if gains else None,
        improvement_counts=dict(better=sum(v > .1 for v in gains),
            within_point1_pct=sum(abs(v) <= .1 for v in gains), worse=sum(v < -.1 for v in gains)),
        tasks={task: dict(cases=sum(r['task_id'] == task for r in reports),
            qualified=sum(r['task_id'] == task and r['best'] is not None for r in reports))
            for task in sorted({c['task_id'] for c in manifest['cases']})}, cases=reports)
    write_json(output/'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--additional-budget', type=int, default=64)
    parser.add_argument('--sobol-points', type=int, default=1024)
    parser.add_argument('--restarts', type=int, default=8)
    parser.add_argument('--optimizer-maxiter', type=int, default=100)
    parser.add_argument('--ema-weight', type=float, default=1.)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or not math.isfinite(args.ema_weight) or args.ema_weight < 0:
        parser.error('Require positive worker count and nonnegative finite EMA weight')
    os.environ.update(_THREAD_ENV)
    manifest = prepare(args.source, args.output, limit=args.limit, additional_budget=args.additional_budget,
        sobol_points=args.sobol_points, restarts=args.restarts,
        optimizer_maxiter=args.optimizer_maxiter, ema_weight=args.ema_weight)
    print(json.dumps(dict(event='manifest', cases=len(manifest['cases']),
        tasks=dict(Counter(c['task_id'] for c in manifest['cases'])),
        initial_queries=manifest['initial_queries'], adaptive_queries=manifest['adaptive_queries'])), flush=True)
    if args.prepare_only:
        return
    started = time.monotonic()
    reports, errors = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case, (c, manifest, str(args.output.resolve()))): c['case']
                   for c in manifest['cases']}
        for future in as_completed(futures):
            try:
                reports.append(future.result())
            except Exception as error:
                import traceback
                errors.append(dict(case=futures[future], error=f'{type(error).__name__}: {error}',
                                   traceback=traceback.format_exc()))
            summary = summarize(args.output, manifest, reports, errors, time.monotonic()-started)
            print(json.dumps({k: summary[k] for k in ('completed_cases', 'expected_cases', 'qualified_cases', 'errors')})
                  if errors else json.dumps(dict(event='completed_case', completed=len(reports), total=len(futures))), flush=True)
    summary = summarize(args.output, manifest, reports, errors, time.monotonic()-started)
    if not summary['complete']:
        raise SystemExit('Some cases failed; inspect summary.json and resume with the same command')
    write_json(args.output/'completion.json', dict(complete=True, cases=len(reports),
        manifest_sha256=sha(args.output/'manifest.json'), summary_sha256=sha(args.output/'summary.json'),
        initial_queries=summary['initial_queries'], adaptive_queries=summary['adaptive_queries']))


if __name__ == '__main__':
    main()
