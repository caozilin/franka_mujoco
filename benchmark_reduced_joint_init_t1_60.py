"""Ablate joint T1 initialization; unchanged public execution and BO models."""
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
from benchmark_joint_pre_post_t1_60 import (
    PROTOCOL as SOURCE_PROTOCOL, audit_search, best_row, evaluate, joint_initial_design,
)
from benchmark_paper_cbo import pack, unpack
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_scbo_warm_joint_60 import equivalent_feedback
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_sequential_continuous_t1_60 import peak_annotation
from benchmark_stage_joint_search import digest, read, sha
from continuous_t1_search import ContinuousPrePostT1Search
from tasktol.counterfactual.runner import CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial

SOURCE = Path('analysis_results/joint_pre_post_t1_60_extra64_20261019')
OUTPUT = Path('analysis_results/reduced_joint_init_t1_60_extra16_20261021')
PROTOCOL = Path('experiment_records/2026-10-21_reduced_joint_init_t1_60/protocol_zh.md')
CODE_PATHS = (__file__, 'benchmark_joint_pre_post_t1_60.py',
    'benchmark_sequential_continuous_t1_60.py', 'benchmark_scbo_warm_joint_60.py',
    'continuous_t1_search.py', 'continuous_tolerance_design.py',
    'benchmark_paper_cbo.py', 'benchmark_paper_cbo_ablation.py',
    'benchmark_paper_cbo_clearance_only.py', 'benchmark_three_model_cbo.py',
    'benchmark_three_model_uncensored.py', 'benchmark_peak_label_robustness.py',
    'tasktol/tolerance/grid.py', 'tasktol/tolerance/labeling.py', 'uv.lock')
CURVE_BUDGETS = (0, 4, 8, 12, 16)


def reduced_initial_design(pre_maximum, post_maximum):
    """Four stage endpoints, then close one signed direction from joint full."""
    original = joint_initial_design(pre_maximum, post_maximum)
    maximum = original['maximum_caps_deg']
    pre, post, zero = maximum[:6], maximum[6:], [0.] * 6
    candidates = [zero + zero, pre + post, pre + zero, zero + post]
    for i, value in enumerate(maximum):
        if value:
            point = list(maximum)
            point[i] = 0.
            candidates.append(point)
    points = [list(p) for p in dict.fromkeys(map(tuple, candidates))]
    if not set(map(tuple, points)) <= set(map(tuple, original['initial_caps_deg'])):
        raise ValueError('Reduced design must be a strict subset of original candidates')
    return dict(maximum_caps_deg=maximum, initial_caps_deg=points,
        unique_initial_count=len(points), raw_initial_count=len(candidates),
        pre_dimensions=original['pre_dimensions'], post_dimensions=original['post_dimensions'],
        effective_dimensions=original['effective_dimensions'],
        original_initial_count=original['unique_initial_count'],
        policy='four stage endpoints; then joint-full single-zero in signed coordinate order; stable dedup')


def source_prefix(saved, design, budget):
    """Read only the original initial+budget prefix, never the final64 incumbent."""
    state = unpack(saved['state'])
    count = design['unique_initial_count'] + budget
    if len(state['observations']) < count or len(saved['query_timings']) < count:
        raise ValueError('Original search has no complete requested prefix')
    prefix = dict(state, observations=state['observations'][:count],
        diagnostics=[d for d in state['diagnostics'] if d['after_queries'] < count])
    audit_search(prefix, design, budget)
    timings = saved['query_timings'][:count]
    if [t['query'] for t in timings] != list(range(1, count + 1)):
        raise ValueError('Nonchronological original query timings')
    return prefix['observations'], timings


def speed_gain(reference, candidate):
    if reference is None or candidate is None:
        return None
    return 100. * (1. - candidate['velocity_rad_s'] / reference['velocity_rad_s'])


def time_totals(timings):
    result = {key: sum(t[key] for t in timings)
        for key in ('fit_seconds', 'acquisition_seconds', 'feedback_seconds')}
    return dict(result, total_seconds=sum(result.values()))


def prepare(source, output, *, budget=16, limit=None):
    source, output = source.resolve(), output.resolve()
    if budget != 16 or limit is not None and not 1 <= limit <= 60:
        raise ValueError('This ablation requires extra16 and optional 1..60 cases')
    old = read(source / 'manifest.json')
    if (len(old['cases']) != 60 or old['settings']['additional_budget'] < budget
            or any(sha(p) != h for p, h in old['code_sha256'].items())
            or sha(SOURCE_PROTOCOL) != old['protocol_sha256']):
        raise ValueError('Changed original search code/protocol/cohort')
    cases = []
    for original in sorted(old['cases'], key=lambda c: c['case'])[:limit]:
        root = source / 'cases' / original['case']
        checkpoint = root / 'search.json'
        rows, timings = source_prefix(read(checkpoint), original['design'], budget)
        nominal = read(root / 'nominal.json')
        if digest({k: v for k, v in nominal.items() if k != 'sha256'}) != nominal['sha256']:
            raise ValueError('Changed original nominal/scene')
        best = best_row(rows)
        if best is None:
            raise ValueError('Original16 control must have a qualified solution')
        design = reduced_initial_design(original['design']['maximum_caps_deg'][:6],
            original['design']['maximum_caps_deg'][6:])
        n0 = original['design']['unique_initial_count']
        retained = {tuple(p) for p in design['initial_caps_deg']}
        selected_initial = [r for r in rows[:n0] if tuple(r['pre_caps_deg']) in retained]
        if len(selected_initial) != len(retained):
            raise ValueError('Missing original retained initial feedback')
        reference = dict(best=best, initial_best=best_row(rows[:n0]),
            initial_queries=n0, adaptive_queries=budget, queries=len(rows),
            timings=time_totals(timings),
            curves=[dict(extra_budget=b, best=best_row(rows[:n0+b])) for b in CURVE_BUDGETS],
            retained_initial_observations=selected_initial)
        cases.append(dict(case=original['case'], task_id=original['task_id'], seed=original['seed'],
            source_case=original, design=design, reference=reference,
            nominal_sha256=nominal['sha256'], source_nominal_path=str(root/'nominal.json'),
            source_nominal_sha256=sha(root/'nominal.json'),
            source_search_path=str(checkpoint), source_search_sha256=sha(checkpoint)))
    settings = dict(old['settings'], additional_budget=budget)
    settings.pop('limit', None)
    manifest = dict(source=str(source), source_manifest_sha256=sha(source/'manifest.json'),
        source_protocol_sha256=sha(SOURCE_PROTOCOL), settings=settings, cases=cases, limit=limit,
        code_sha256={p: sha(p) for p in CODE_PATHS}, protocol_sha256=sha(PROTOCOL),
        backend_code_sha256=code_fingerprint(),
        source_backend_matches_current=code_fingerprint() == old['backend_code_sha256'],
        method='unchanged joint continuous T1; reduced initial candidate set only',
        control='original joint initial+16 chronological prefix, not original64 final result',
        policy='fresh GP, RNG and fixed initial-based normalizations; same per-case algorithm seed',
        historical_observations_enter_models=False, shutdown=False,
        initial_queries=sum(c['design']['unique_initial_count'] for c in cases),
        adaptive_queries=len(cases)*budget,
        control_initial_queries=sum(c['reference']['initial_queries'] for c in cases))
    path = output/'manifest.json'
    if path.exists() and read(path) != manifest:
        raise ValueError('Changed reduced-initialization resume configuration')
    immutable_json(path, manifest)
    return manifest


def verify_context(manifest):
    if (code_fingerprint() != manifest['backend_code_sha256']
            or any(sha(p) != h for p, h in manifest['code_sha256'].items())
            or sha(PROTOCOL) != manifest['protocol_sha256']
            or sha(SOURCE_PROTOCOL) != manifest['source_protocol_sha256']
            or sha(Path(manifest['source'])/'manifest.json') != manifest['source_manifest_sha256']):
        raise ValueError('Changed frozen reduced-initialization experiment')


def run_case(job):
    case, manifest, output = job
    verify_context(manifest)
    if (sha(case['source_search_path']) != case['source_search_sha256']
            or sha(case['source_nominal_path']) != case['source_nominal_sha256']):
        raise ValueError('Changed original reference data')
    root = Path(output)/'cases'/case['case']
    settings, design, original = manifest['settings'], case['design'], case['source_case']
    identity = digest(dict(case=case, settings=settings, code=manifest['code_sha256']))
    checkpoint = root/'search.json'
    state, timings = None, []
    if checkpoint.exists():
        saved = read(checkpoint)
        if saved['configuration_sha256'] != identity:
            raise ValueError('Changed reduced checkpoint identity')
        state, timings = unpack(saved['state']), saved['query_timings']
        for row in state['observations']:
            if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
                raise ValueError('Changed stored feedback')
    if (root/'report.json').exists():
        report = read(root/'report.json')
        if report['configuration_sha256'] != identity or report['search_sha256'] != sha(checkpoint):
            raise ValueError('Changed completed report')
        audit_search(state, design, settings['additional_budget'])
        return report
    started = time.monotonic()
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
        nominal_hash = digest(nominal)
        if nominal_hash != case['nominal_sha256']:
            raise ValueError('Current scene/nominal differs from original control')
        immutable_json(root/'nominal.json', dict(nominal, sha256=nominal_hash))
        prepared = PreparedNominalTrial(model, data, base.robot_uid, tuple(executor.frames), metadata)
        old = case['reference']['best']
        reference, audit_seconds = evaluate(root/'oracle_audit', base, prepared,
            old['pre_caps_deg']+old['post_caps_deg'], nominal_hash,
            original['source_domain_randomization'])
        equivalent_feedback(old, reference)
        write_json(root/'oracle_audit.json', dict(matched=True, source=old,
            current=reference, feedback_seconds=audit_seconds,
            policy='control replay excluded from BO, normalization and search timing'))
        initial_references = {tuple(r['pre_caps_deg']): r
            for r in case['reference']['retained_initial_observations']}
        search = ContinuousPrePostT1Search(design['maximum_caps_deg'], original['search_seed'],
            initial_caps=design['initial_caps_deg'], state=state, cache=Path(settings['cache']),
            burnin=settings['burnin'], mcmc_iters=settings['mcmc_iters'],
            sobol_points=settings['sobol_points'], restarts=settings['restarts'],
            optimizer_maxiter=settings['optimizer_maxiter'], duplicate_tolerance=settings['duplicate_tolerance'])
        n0, target = design['unique_initial_count'], design['unique_initial_count']+settings['additional_budget']
        print(json.dumps(dict(event='start', case=case['case'], initial=n0, extra=16,
            control_initial=case['reference']['initial_queries'], resumed=len(search.state['observations']))), flush=True)
        while len(search.state['observations']) < target:
            coordinates = search.ask()
            row, seconds = evaluate(root, base, prepared, coordinates, nominal_hash,
                original['source_domain_randomization'])
            if len(search.state['observations']) < n0:
                equivalent_feedback(initial_references[tuple(coordinates)], row)
            search.tell_outcome(coordinates, row)
            search.state['observations'][-1].update({k: v for k, v in row.items()
                if k not in ('index', 'pre_caps_deg')})
            n = len(search.state['observations'])
            search.state['observations'][-1]['query_index'] = n-1
            timings.append(dict(query=n, initialization=n<=n0, **search.last_timing,
                feedback_seconds=seconds))
            write_json(checkpoint, dict(configuration_sha256=identity,
                state=pack(search.state), query_timings=timings))
            if n == n0 or n > n0 and (n-n0) % 4 == 0:
                print(json.dumps(dict(event='progress', case=case['case'], extra=max(0,n-n0),
                    gain_over_control16_pct=speed_gain(old,best_row(search.state['observations'])))), flush=True)
    verify_context(manifest)
    audit_search(search.state, design, settings['additional_budget'])
    rows, best = search.state['observations'], best_row(search.state['observations'])
    report = dict(case=case['case'], task_id=case['task_id'], seed=case['seed'], complete=True,
        configuration_sha256=identity, dimensions=design['effective_dimensions'],
        initial_queries=n0, adaptive_queries=16, queries=len(rows),
        control=case['reference'], best=best, initial_best=best_row(rows[:n0]),
        gain_over_control16_pct=speed_gain(old,best),
        qualified_queries=sum(r['success'] for r in rows),
        tolerance_annotation=peak_annotation(best),
        curves=[dict(extra_budget=b, best=best_row(rows[:n0+b])) for b in CURVE_BUDGETS],
        timings=time_totals(timings), oracle_audit_seconds=audit_seconds,
        current_invocation_seconds=time.monotonic()-started,
        retained_initial_feedback_matched=True, nominal_matched=True,
        search_path=str(checkpoint.resolve()), search_sha256=sha(checkpoint))
    write_json(root/'report.json', report)
    return report


def gain_summary(gains):
    values = [g for g in gains if g is not None]
    return dict(paired_cases=len(values), mean_pct=mean(values) if values else None,
        median_pct=median(values) if values else None,
        better_over_point1=sum(g>.1 for g in values), worse_over_point1=sum(g<-.1 for g in values),
        within_point1=sum(abs(g)<=.1 for g in values),
        better_over_1=sum(g>1 for g in values), worse_over_1=sum(g<-1 for g in values))


def summarize(output, manifest, reports, errors, seconds):
    reports = sorted(reports, key=lambda r:r['case'])
    total = lambda key: sum(r[key] for r in reports)
    result = dict(complete=len(reports)==len(manifest['cases']) and not errors,
        expected_cases=len(manifest['cases']), completed_cases=len(reports), errors=errors,
        qualified_cases=sum(r['best'] is not None for r in reports), wall_seconds=seconds,
        initial_queries=total('initial_queries'), adaptive_queries=total('adaptive_queries'),
        search_queries=total('queries'),
        control_initial_queries=sum(r['control']['initial_queries'] for r in reports),
        control_search_queries=sum(r['control']['queries'] for r in reports),
        gain_over_original_extra16=gain_summary([r['gain_over_control16_pct'] for r in reports]),
        curves=[dict(extra_budget=b, **gain_summary([
            speed_gain(r['control']['best'],next(c['best'] for c in r['curves'] if c['extra_budget']==b))
            for r in reports])) for b in CURVE_BUDGETS],
        cases=reports)
    if reports:
        result['mean_search_seconds'] = mean(r['timings']['total_seconds'] for r in reports)
        result['mean_control_search_seconds'] = mean(r['control']['timings']['total_seconds'] for r in reports)
    write_json(output/'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--run-first', type=int)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.run_first is not None and args.run_first < 1:
        parser.error('Require positive workers/preflight cases')
    os.environ.update(_THREAD_ENV)
    manifest = prepare(args.source, args.output, limit=args.limit)
    print(json.dumps(dict(event='manifest', cases=len(manifest['cases']),
        initial=manifest['initial_queries'], adaptive=manifest['adaptive_queries'], workers=args.workers)), flush=True)
    if args.prepare_only:
        return
    started, reports, errors = time.monotonic(), [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case,(c,manifest,str(args.output.resolve()))):c['case']
            for c in manifest['cases'][:args.run_first]}
        for f in as_completed(futures):
            try:
                reports.append(f.result())
            except Exception as error:
                import traceback
                errors.append(dict(case=futures[f], error=f'{type(error).__name__}: {error}',
                    traceback=traceback.format_exc()))
            summarize(args.output, manifest, reports, errors, time.monotonic()-started)
            print(json.dumps(dict(event='case_finished', completed=len(reports), total=len(futures),
                errors=len(errors))), flush=True)
    result = summarize(args.output, manifest, reports, errors, time.monotonic()-started)
    if args.run_first is not None and len(reports)<len(manifest['cases']) and not errors:
        print(json.dumps(dict(event='preflight_complete', cases=len(reports))), flush=True)
        return
    if not result['complete']:
        raise SystemExit('Some cases failed; inspect summary.json; resume the identical command')
    write_json(args.output/'completion.json', dict(complete=True,
        manifest_sha256=sha(args.output/'manifest.json'), summary_sha256=sha(args.output/'summary.json'),
        initial_queries=result['initial_queries'], adaptive_queries=result['adaptive_queries']))


if __name__ == '__main__':
    main()
