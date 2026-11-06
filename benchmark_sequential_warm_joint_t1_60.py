"""Warm-start joint T1 with ALL fresh continuous POST->PRE observations.

Every additional trial uses the existing public execution chain. Historical
coordinates are their actual PRE+POST search boxes, not training peak labels.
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
from benchmark_joint_pre_post_t1_60 import (
    audit_search, best_row, evaluate, result_outcome,
)
from benchmark_paper_cbo import pack, stable_seed, unpack
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_sequential_continuous_t1_60 import peak_annotation, verify_context as verify_source
from benchmark_stage_joint_search import digest, read, sha
from continuous_history_t1_search import HistoryInitializedJointT1Search
from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial,
)

SOURCE = Path('analysis_results/sequential_continuous_t1_60_extra16_20261019')
OUTPUT = Path('analysis_results/sequential_warm_joint_t1_60_extra32_20261019')
PROTOCOL = Path('experiment_records/2026-10-19_sequential_warm_joint_t1_60/protocol_zh.md')
CODE_PATHS = (__file__, 'continuous_history_t1_search.py', 'benchmark_sequential_continuous_t1_60.py',
    'benchmark_joint_pre_post_t1_60.py', 'continuous_t1_search.py',
    'benchmark_paper_cbo.py', 'benchmark_paper_cbo_ablation.py',
    'benchmark_paper_cbo_clearance_only.py', 'benchmark_three_model_cbo.py',
    'benchmark_three_model_uncensored.py', 'benchmark_peak_label_robustness.py',
    'tasktol/tolerance/labeling.py', 'uv.lock')


def merge_history(stage_rows, maximum):
    """Stable exact-pair deduplication; differing PRE/POST always remain distinct."""
    maximum = np.asarray(maximum, float)
    if maximum.shape != (12,) or not np.isin(maximum, [0., 30.]).all():
        raise ValueError('Require task-declared full 12D 0/30 domain')
    rows, lookup = [], {}
    compared = ('success', 'velocity_rad_s', 'observed_velocity_rad_s', 'trajectory_complete',
        'solver_pass', 'other_pass', 'clearance_pass', 'minimum_clearance_m', 'reason')
    for stage, observations in stage_rows:
        for ordinal, original in enumerate(observations):
            point = original['actual_pre_caps_deg'] + original['actual_post_caps_deg']
            if (len(point) != 12 or not np.isfinite(point).all()
                    or np.any(np.asarray(point) < 0) or np.any(np.asarray(point) > maximum)):
                raise ValueError('Historical physical pair outside the full domain')
            origin = dict(stage=stage, ordinal=ordinal,
                raw_trial_path=original['raw_trial_path'], raw_trial_sha256=original['raw_trial_sha256'])
            key = tuple(point)
            if key in lookup:
                saved = rows[lookup[key]]
                if any(saved[k] != original[k] for k in compared):
                    raise ValueError('Duplicate physical pair has conflicting feedback')
                saved['history_origins'].append(origin)
                continue
            value = {k: v for k, v in original.items() if k not in (
                'index', 'pre_caps_deg', 'acquisition', 'probability_feasible', 'query_index')}
            value.update(pre_caps_deg=list(point), search_caps_deg=list(point),
                         history_origins=[origin], observation_source='imported_sequential_history')
            lookup[key] = len(rows)
            rows.append(value)
    return rows


def read_history(source, case, report):
    stage_rows, sources = [], {}
    nominal = read(source/'cases'/case['case']/'nominal.json')
    for stage in ('post', 'pre'):
        selection = report[stage]
        path = Path(selection['search_path'])
        if sha(path) != selection['search_sha256']:
            raise ValueError('Changed sequential search checkpoint')
        saved = read(path)
        if saved['configuration_sha256'] != selection['configuration_sha256']:
            raise ValueError('Changed sequential stage identity')
        observations = saved['state']['observations']
        if len(observations) != selection['queries']:
            raise ValueError('Incomplete sequential history')
        for row in observations:
            raw_path = Path(row['raw_trial_path'])
            if sha(raw_path) != row['raw_trial_sha256']:
                raise ValueError('Changed historical raw trajectory')
            raw = read(raw_path)
            if raw['nominal_sha256'] != nominal['sha256']:
                raise ValueError('Historical nominal differs between stages')
            feedback = result_outcome(raw['result'])
            if any(row[k] != v or raw['row'][k] != v for k, v in feedback.items()):
                raise ValueError('Historical feedback disagrees with formal backend')
            for name in ('actual_pre_caps_deg', 'actual_post_caps_deg'):
                if row[name] != raw['row'][name]:
                    raise ValueError('Historical physical coordinates changed')
            coords = row['actual_pre_caps_deg'] + row['actual_post_caps_deg']
            expected = ([0.] * 6 + row['pre_caps_deg'] if stage == 'post'
                else row['pre_caps_deg'] + report['post']['best']['post_caps_deg'])
            if coords != expected:
                raise ValueError('Wrong fixed stage box in historical search')
        stage_rows.append((stage, observations))
        sources[str(path)] = sha(path)
    rows = merge_history(stage_rows, case['design']['maximum_caps_deg'])
    if len(rows) != report['unique_replays']:
        raise ValueError('Historical deduplication differs from actual unique replays')
    return rows, sources, nominal


def prepare(source, output, *, limit=None, additional_budget=32):
    source, output = source.resolve(), output.resolve()
    if additional_budget < 1 or limit is not None and not 1 <= limit <= 60:
        raise ValueError('Require positive extra budget and optional 1..60 limit')
    if (output/'manifest.json').exists():
        manifest = read(output/'manifest.json')
        if (manifest['source'] != str(source) or manifest['limit'] != limit
                or manifest['settings']['additional_budget'] != additional_budget):
            raise ValueError('Changed warm-start settings')
        verify_context(manifest)
        return manifest
    old = read(source/'manifest.json')
    verify_source(old)
    summary = read(source/'summary.json')
    completion = read(source/'completion.json')
    if (not summary['complete'] or len(summary['cases']) != 60
            or completion['summary_sha256'] != sha(source/'summary.json')
            or completion['manifest_sha256'] != sha(source/'manifest.json')):
        raise ValueError('Require the completed fresh 60-case sequential experiment')
    reports = {r['case']: r for r in summary['cases']}
    cases = []
    for case in sorted(old['cases'], key=lambda c: c['case'])[:limit]:
        report = reports[case['case']]
        if report['best'] is None or report['pre'] is None:
            raise ValueError('Expected a qualified completed two-stage case')
        rows, inputs, nominal = read_history(source, case, report)
        root = output/'cases'/case['case']
        history = root/'history.json'
        immutable_json(history, dict(observations=rows, logical_source_queries=report['queries'],
            unique_source_queries=len(rows), source_stage_sha256=inputs,
            nominal_sha256=nominal['sha256'], order='POST chronological, then PRE chronological; exact physical-pair dedup'))
        baseline = best_row([dict(row, index=i, query_index=i) for i, row in enumerate(rows)])
        if baseline['velocity_rad_s'] != report['best']['velocity_rad_s']:
            raise ValueError('All-history incumbent differs from sequential best')
        design = dict(maximum_caps_deg=case['design']['maximum_caps_deg'],
            initial_caps_deg=[r['pre_caps_deg'] for r in rows], unique_initial_count=len(rows),
            effective_dimensions=case['design']['effective_dimensions'],
            policy='all sequential observations; exact physical-pair dedup; no new corner queries')
        cases.append(dict(case=case['case'], task_id=case['task_id'], seed=case['seed'],
            source_case=case, design=design, baseline=baseline,
            history_path=str(history), history_sha256=sha(history),
            source_report_path=str((source/'cases'/case['case']/'report.json').resolve()),
            source_report_sha256=sha(source/'cases'/case['case']/'report.json'),
            nominal_sha256=nominal['sha256']))
    settings = dict(old['settings'], additional_budget=additional_budget)
    manifest = dict(source=str(source), source_manifest_sha256=sha(source/'manifest.json'),
        source_summary_sha256=sha(source/'summary.json'), settings=settings, limit=limit, cases=cases,
        backend_code_sha256=code_fingerprint(), code_sha256={p: sha(p) for p in CODE_PATHS},
        protocol_sha256=sha(PROTOCOL), method='unchanged T1; warm-start observations from continuous sequential search',
        history_scope='only fresh continuous POST->PRE experiment; no independent joint64 data',
        initial_queries=sum(c['design']['unique_initial_count'] for c in cases),
        additional_queries=len(cases)*additional_budget, history_requires_replay=False,
        domain='full task-declared continuous PRE+POST 0..30; forbidden directions 0',
        initial_normalization='freeze from deduplicated imported historical observations',
        hyperparameter_policy='fresh joint-dimensional inference; no invalid reuse of six-dimensional hypers',
        shutdown=False)
    immutable_json(output/'manifest.json', manifest)
    return manifest


def verify_context(manifest):
    if (code_fingerprint() != manifest['backend_code_sha256']
            or any(sha(p) != h for p, h in manifest['code_sha256'].items())
            or sha(PROTOCOL) != manifest['protocol_sha256']
            or sha(Path(manifest['source'])/'manifest.json') != manifest['source_manifest_sha256']
            or sha(Path(manifest['source'])/'summary.json') != manifest['source_summary_sha256']):
        raise ValueError('Frozen warm-start code/source/backend changed')


def append_feedback(search, caps, row, source):
    search.tell_outcome(caps, row)
    committed = search.state['observations'][-1]
    committed.update({k: v for k, v in row.items() if k not in (
        'index', 'pre_caps_deg', 'query_index', 'acquisition', 'probability_feasible')})
    committed.update(observation_source=source, query_index=len(search.state['observations'])-1)


def run_case(job):
    case, manifest, output = job
    if code_fingerprint() != manifest['backend_code_sha256']:
        raise ValueError('Changed backend in worker')
    for path, expected in ((case['history_path'], case['history_sha256']),
                           (case['source_report_path'], case['source_report_sha256'])):
        if sha(path) != expected:
            raise ValueError('Changed warm-start source')
    history = read(case['history_path'])['observations']
    for row in history:
        if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
            raise ValueError('Changed borrowed feedback')
    root, settings = Path(output)/'cases'/case['case'], manifest['settings']
    identity = digest(dict(case=case, settings=settings, code=manifest['code_sha256']))
    checkpoint = root/'search.json'
    state, timings = None, []
    if checkpoint.exists():
        saved = read(checkpoint)
        if saved['configuration_sha256'] != identity:
            raise ValueError('Changed warm-start checkpoint configuration')
        state, timings = unpack(saved['state']), saved['query_timings']
        for row in state['observations']:
            if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
                raise ValueError('Changed saved warm-start feedback')
    seed = stable_seed(settings['master_seed'], case['case'], 'sequential_warm_joint_t1')
    search = HistoryInitializedJointT1Search(case['design']['maximum_caps_deg'], seed,
        initial_caps=case['design']['initial_caps_deg'], state=state, cache=Path(settings['cache']),
        burnin=settings['burnin'], mcmc_iters=settings['mcmc_iters'],
        sobol_points=settings['sobol_points'], restarts=settings['restarts'],
        optimizer_maxiter=settings['optimizer_maxiter'], duplicate_tolerance=settings['duplicate_tolerance'])
    n0 = len(history)
    if not search.state['observations']:
        for row in history:
            caps = search.ask()
            if caps != row['pre_caps_deg']:
                raise ValueError('Historical import order changed')
            append_feedback(search, caps, row, 'imported_sequential_history')
        write_json(checkpoint, dict(configuration_sha256=identity,
            state=pack(search.state), query_timings=timings))
    if len(search.state['observations']) < n0:
        raise ValueError('Incomplete atomic historical import')
    for imported, original in zip(search.state['observations'][:n0], history):
        if (imported['pre_caps_deg'] != original['pre_caps_deg']
                or imported['raw_trial_sha256'] != original['raw_trial_sha256']):
            raise ValueError('Changed imported initial evidence')
    started = time.monotonic()
    source_case = case['source_case']
    base = replace(CounterfactualTrialSpec(**source_case['source_spec']), execution_mode='kinematic',
        sqp_loss_profile='delta_q_squared_only', sqp_loss_weights=(1., 0., settings['ema_weight']),
        sqp_squared_acceleration_weight=0., sqp_max_time_s=0., ipopt_max_iterations=20,
        kinematic_check_table_collisions=True, kinematic_record_robot_table_clearance=True,
        kinematic_continue_after_table_contact=True, kinematic_sampling_stride=1)
    with patch('mujoco.mj_step', side_effect=AssertionError('Physics forbidden in annotation')):
        model, data, _, _, executor, metadata = _setup_trial(base, kinematic_only=True)
        if executor._pending_subtask_planners:
            raise ValueError('Require a complete single-subtask nominal plan')
        nominal = dict(qpos=data.qpos.tolist(), qvel=data.qvel.tolist(), body_pos=model.body_pos.tolist(),
            frames=[dict(position=f.position.tolist(), rotation=f.rotation.tolist(),
                gripper_closed=f.gripper_closed, phase=f.phase) for f in executor.frames], metadata=metadata)
        nominal_hash = digest(nominal)
        if nominal_hash != case['nominal_sha256']:
            raise ValueError('Current nominal/scene differs from imported observations')
        immutable_json(root/'nominal.json', dict(nominal, sha256=nominal_hash))
        prepared = PreparedNominalTrial(model, data, base.robot_uid, tuple(executor.frames), metadata)
        target = n0 + settings['additional_budget']
        print(json.dumps(dict(event='start', case=case['case'], imported=n0,
            extra_done=len(search.state['observations'])-n0, extra_target=settings['additional_budget'])), flush=True)
        while len(search.state['observations']) < target:
            coordinates = search.ask()
            row, seconds = evaluate(root, base, prepared, coordinates, nominal_hash,
                                      source_case['source_domain_randomization'])
            append_feedback(search, coordinates, row, 'additional_joint_query')
            n = len(search.state['observations'])
            timings.append(dict(query=n, **search.last_timing, feedback_seconds=seconds))
            write_json(checkpoint, dict(configuration_sha256=identity,
                state=pack(search.state), query_timings=timings))
            if (n-n0) % 4 == 0 or n == target:
                best = best_row(search.state['observations'])
                print(json.dumps(dict(event='progress', case=case['case'], extra=n-n0,
                    best_velocity=best['velocity_rad_s'],
                    gain_pct=100*(1-best['velocity_rad_s']/case['baseline']['velocity_rad_s']))), flush=True)
    audit_search(search.state, case['design'], settings['additional_budget'])
    rows = search.state['observations']
    best = best_row(rows)
    report = dict(case=case['case'], task_id=case['task_id'], seed=case['seed'], complete=True,
        configuration_sha256=identity, initial_queries=n0, adaptive_queries=len(rows)-n0,
        baseline=case['baseline'], best=best, tolerance_annotation=peak_annotation(best),
        gain_over_sequential_pct=100*(1-best['velocity_rad_s']/case['baseline']['velocity_rad_s']),
        curves=[dict(extra_budget=b, best=best_row(rows[:n0+b]),
            gain_pct=100*(1-best_row(rows[:n0+b])['velocity_rad_s']/case['baseline']['velocity_rad_s']))
            for b in sorted({0, 4, 8, 16, 24, 32, settings['additional_budget']})
            if b <= settings['additional_budget']],
        model_fit_seconds=sum(t['fit_seconds'] for t in timings),
        acquisition_seconds=sum(t['acquisition_seconds'] for t in timings),
        feedback_seconds=sum(t['feedback_seconds'] for t in timings),
        current_invocation_seconds=time.monotonic()-started,
        search_path=str(checkpoint.resolve()), search_sha256=sha(checkpoint))
    write_json(root/'report.json', report)
    return report


def summarize(output, manifest, reports, errors, wall_seconds):
    gains = [r['gain_over_sequential_pct'] for r in reports]
    result = dict(complete=len(reports) == len(manifest['cases']) and not errors,
        expected_cases=len(manifest['cases']), completed_cases=len(reports), errors=errors,
        wall_seconds=wall_seconds, imported_queries=sum(r['initial_queries'] for r in reports),
        additional_queries=sum(r['adaptive_queries'] for r in reports),
        mean_gain_pct=mean(gains) if gains else None, median_gain_pct=median(gains) if gains else None,
        gain_counts=dict(over_point1_pct=sum(g > .1 for g in gains),
            over_1_pct=sum(g > 1. for g in gains), over_5_pct=sum(g > 5. for g in gains)),
        cases=sorted(reports, key=lambda r: r['case']))
    write_json(output/'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--additional-budget', type=int, default=32)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Require positive worker count')
    os.environ.update(_THREAD_ENV)
    manifest = prepare(args.source, args.output, limit=args.limit, additional_budget=args.additional_budget)
    print(json.dumps(dict(event='manifest', cases=len(manifest['cases']), imported=manifest['initial_queries'],
        additional=manifest['additional_queries'], tasks=dict(Counter(c['task_id'] for c in manifest['cases'])))), flush=True)
    if args.prepare_only:
        return
    started, reports, errors = time.monotonic(), [], []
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
            summarize(args.output, manifest, reports, errors, time.monotonic()-started)
            print(json.dumps(dict(event='case_finished', completed=len(reports),
                total=len(futures), errors=len(errors))), flush=True)
    result = summarize(args.output, manifest, reports, errors, time.monotonic()-started)
    if not result['complete']:
        raise SystemExit('Some cases failed; inspect summary.json and resume the same command')
    write_json(args.output/'completion.json', dict(complete=True, cases=len(reports),
        manifest_sha256=sha(args.output/'manifest.json'), summary_sha256=sha(args.output/'summary.json')))


if __name__ == '__main__':
    main()
