"""Paired DSP versus IID uniform search: equal queries and equal search time.

Scheduling only. Every candidate uses the established joint evaluate() helper
and the formal counterfactual backend, with one frozen nominal per case.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import time
from unittest.mock import patch

import numpy as np

from tasktol.data.annotation_io import write_json
import benchmark_botorch_joint as historical
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_pre_post_t1_60 import best_row, evaluate
from benchmark_paper_cbo import stable_seed
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_reduced_joint_init_t1_60 import reduced_initial_design
from benchmark_scbo_warm_joint_60 import equivalent_feedback
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_sequential_continuous_t1_60 import peak_annotation
from benchmark_stage_joint_search import digest, read, sha
from tasktol.counterfactual.runner import CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'analysis_results/reduced_joint_scbo_sobol_60_extra16_20261021'
OUTPUT = ROOT/'analysis_results/dsp_random_60_extra32_20261023'
PROTOCOL = ROOT/'experiment_records/2026-10-23_dsp_random_60/protocol_zh.md'
METRICS = dict(velocity_rad_s='mean_joint_velocity_rad_s',
    acceleration_rad_s2='mean_joint_acceleration_rad_s2',
    mY='mean_manipulability', sigma_min='minimum_sigma_min_velocity_normalized')
HIGHER_BETTER = {'mY', 'sigma_min'}
BUDGET = 32


def uniform_point(maximum, seed, query):
    """IID uniform coordinates; query-index seeds make exact resume trivial."""
    maximum = np.asarray(maximum, dtype=float)
    if maximum.shape != (12,) or not np.isin(maximum, [0., 30.]).all() or not maximum.any() or query < 0:
        raise ValueError('Require active 12D declared domain and nonnegative query')
    active = np.flatnonzero(maximum)
    rng = np.random.default_rng(stable_seed(seed, 'iid_uniform_point', int(query)))
    point = np.zeros(12)
    point[active] = rng.random(len(active))*maximum[active]
    return point.tolist()


def time_prefix(timings, target):
    """Only fully completed, chronological evaluations within the deadline."""
    if not math.isfinite(target) or target < 0:
        raise ValueError('Invalid time budget')
    elapsed = 0.
    for i, row in enumerate(timings):
        cost = row['query_seconds']
        if not math.isfinite(cost) or cost <= 0:
            raise ValueError('Query time must be positive')
        if elapsed+cost > target+1e-12:
            return i, elapsed
        elapsed += cost
    return len(timings), elapsed


def prepare(output):
    old = read(SOURCE/'manifest.json')
    historical.verify_historical_context(old, SOURCE)
    cases = deepcopy(sorted(old['cases'], key=lambda c: c['case']))
    if len(cases) != 60 or set(Counter(c['task_id'] for c in cases).values()) != {6}:
        raise ValueError('Require original ten-task, six-case cohort')
    for c in cases:
        maximum = c['design']['maximum_caps_deg']
        if c['design'] != reduced_initial_design(maximum[:6], maximum[6:]):
            raise ValueError('Changed reduced initialization')
        if [r['pre_caps_deg'] for r in c['history']] != c['design']['initial_caps_deg']:
            raise ValueError('Changed initial observation order')
        for row in c['history']:
            if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
                raise ValueError('Changed initial raw feedback')
        c['paired_order'] = ['dsp', 'random'] if stable_seed(c['case'], 'paired_order') % 2 else ['random', 'dsp']
        c['dsp_seed'] = stable_seed(c['source_case']['search_seed'], 'botorch_joint_v1')
        c['random_seed'] = stable_seed(c['source_case']['search_seed'], 'joint_iid_uniform_v1')
    paths = tuple(dict.fromkeys((str(Path(__file__).resolve()), str(PROTOCOL),
        'literature_botorch_search.py', 'botorch_joint_search.py', 'benchmark_botorch_joint.py',
        'benchmark_stage_joint_search.py', 'benchmark_seed_pre_grid_prior.py',
        'tasktol/data/annotation_io.py', 'pyproject.toml', 'uv.lock',
        *[p for p in old['code_sha256'] if p != 'uv.lock'])))
    manifest = dict(cases=cases, source=str(SOURCE),
        source_hashes={p: sha(SOURCE/p) for p in ('manifest.json', 'summary.json', 'completion.json')},
        backend_code_sha256=code_fingerprint(), code_sha256={p: sha(p) for p in paths},
        settings=dict(additional_budget=BUDGET, ema_weight=old['settings']['ema_weight'],
            maximum_random_queries=4096, timing_version='selection+formal_replay+registration_v1'),
        policy=dict(fit_maxiter=100, sobol_points=1024, restarts=8, optimizer_maxiter=100),
        method='fresh DSP32 vs IID uniform; same audited reduced initial prefix',
        time_policy='per-case DSP32 time; completed random prefix only; shared initialization credited equally',
        scheduling='alternate method order per round/case for first32; then extend random until deadline crossed',
        historical_adaptive_observations_enter_models=False, shutdown=False)
    immutable_json(output/'manifest.json', manifest)
    verify(manifest)
    return manifest


def verify(manifest):
    historical.verify_context(manifest)


def selected(rows):
    best = best_row(rows)
    if best is None:
        return dict(best=None, metrics=None, tolerance_annotation=None)
    raw = read(best['raw_trial_path'])
    metrics = {k: raw['result']['trajectory_kinematics'][v] for k, v in METRICS.items()}
    if (not all(v is not None and math.isfinite(v) for v in metrics.values())
            or abs(metrics['velocity_rad_s']-best['velocity_rad_s']) > 1e-12):
        raise ValueError('Incomplete or inconsistent selected trajectory metrics')
    return dict(best=best, metrics=metrics, tolerance_annotation=peak_annotation(best))


def summarize_pair(dsp, random):
    if dsp['metrics'] is None or random['metrics'] is None:
        return None
    # Positive means DSP is better; four metrics all use the same V-selected point.
    return {k: (None if abs(random['metrics'][k]) <= 1e-12 else
        100.*((dsp['metrics'][k]/random['metrics'][k]-1.) if k in HIGHER_BETTER
            else (1.-dsp['metrics'][k]/random['metrics'][k]))) for k in METRICS}


def _row_audit(rows, history, maximum):
    if rows[:len(history)] != history:
        raise ValueError('Changed common initialization')
    coordinates = []
    for i, row in enumerate(rows):
        point = row['actual_pre_caps_deg']+row['actual_post_caps_deg']
        if (row['index'] != i or row['query_index'] != i or row['pre_caps_deg'] != point
                or any(not 0 <= v <= u for v, u in zip(point, maximum))
                or sha(row['raw_trial_path']) != row['raw_trial_sha256']):
            raise ValueError('Changed coordinates/index/raw feedback')
        raw = read(row['raw_trial_path'])
        equivalent_feedback(row, raw['row'])
        if raw['result']['evaluation']['physics_steps'] != 0:
            raise ValueError('Physics forbidden in annotation')
        coordinates.append(tuple(point))
    if len(set(coordinates)) != len(coordinates):
        raise ValueError('Duplicate physical candidates')


def audit(checkpoint, case, history, *, final=False):
    state, timing = checkpoint['dsp_state'], checkpoint['dsp_timings']
    n0 = len(history)
    if len(state['observations']) != n0+len(timing) or len(state['diagnostics']) != len(timing):
        raise ValueError('Changed DSP query budget')
    _row_audit(state['observations'], history, case['design']['maximum_caps_deg'])
    for i, diag in enumerate(state['diagnostics'], start=n0):
        complete = [j for j in range(i) if state['observations'][j]['trajectory_complete']]
        if (diag['after_queries'] != i or diag['solver_indices'] != list(range(i))
                or diag['objective_indices'] != complete or diag['clearance_indices'] != complete):
            raise ValueError('Missing or future GP observations')
    rows, timings = checkpoint['random_rows'], checkpoint['random_timings']
    if len(rows) != n0+len(timings):
        raise ValueError('Changed random query budget')
    _row_audit(rows, history, case['design']['maximum_caps_deg'])
    for i, row in enumerate(rows[n0:]):
        if row['pre_caps_deg'] != uniform_point(case['design']['maximum_caps_deg'], case['random_seed'], i):
            raise ValueError('Changed IID random sequence')
    if final:
        target = sum(t['query_seconds'] for t in timing)
        if len(timing) != BUDGET or len(timings) < BUDGET or sum(t['query_seconds'] for t in timings) <= target:
            raise ValueError('Incomplete budget or time experiment')


def run_case(job):
    import torch
    from threadpoolctl import threadpool_limits
    from literature_botorch_search import LiteratureJointSearch
    limit = threadpool_limits(limits=1)
    torch.set_num_threads(1)
    case, manifest, output = job
    verify(manifest)
    root = Path(output)/'cases'/case['case']
    identity = digest(dict(case=case, code=manifest['code_sha256'],
        settings=manifest['settings'], policy=manifest['policy']))
    path = root/'checkpoint.json'
    original = case['source_case']
    base = replace(CounterfactualTrialSpec(**original['source_spec']), execution_mode='kinematic',
        sqp_loss_profile='delta_q_squared_only', sqp_loss_weights=(1., 0., manifest['settings']['ema_weight']),
        sqp_squared_acceleration_weight=0., sqp_max_time_s=0., ipopt_max_iterations=20,
        kinematic_check_table_collisions=True, kinematic_record_robot_table_clearance=True,
        kinematic_continue_after_table_contact=True, kinematic_sampling_stride=1)
    print(json.dumps(dict(event='start', case=case['case'])), flush=True)
    with patch('mujoco.mj_step', side_effect=AssertionError('Physics forbidden in annotation')):
        model, data, _, _, executor, metadata = _setup_trial(base, kinematic_only=True)
        if executor._pending_subtask_planners:
            raise ValueError('Require single-subtask frozen nominal')
        nominal = dict(qpos=data.qpos.tolist(), qvel=data.qvel.tolist(), body_pos=model.body_pos.tolist(),
            frames=[dict(position=f.position.tolist(), rotation=f.rotation.tolist(),
                gripper_closed=f.gripper_closed, phase=f.phase) for f in executor.frames], metadata=metadata)
        if digest(nominal) != case['nominal_sha256']:
            raise ValueError('Changed randomized scene or nominal')
        immutable_json(root/'nominal.json', dict(nominal, sha256=case['nominal_sha256']))
        prepared = PreparedNominalTrial(model, data, base.robot_uid, tuple(executor.frames), metadata)
        history, initial_timings = [], []
        for i, old in enumerate(case['history']):
            if sha(old['raw_trial_path']) != old['raw_trial_sha256']:
                raise ValueError('Changed initial source raw result')
            caps = old['actual_pre_caps_deg']+old['actual_post_caps_deg']
            row, _ = evaluate(root/'initial', base, prepared, caps,
                case['nominal_sha256'], original['source_domain_randomization'])
            equivalent_feedback(old, row)
            history.append(dict(row, index=i, query_index=i, pre_caps_deg=caps))
            initial_timings.append(read(row['raw_trial_path'])['feedback_seconds'])
        initial_seconds = sum(initial_timings)
        immutable_json(root/'common_initial.json', dict(observations=history,
            feedback_seconds=initial_timings, total_seconds=initial_seconds))
        saved = read(path) if path.exists() else None
        if saved and saved['configuration_sha256'] != identity:
            raise ValueError('Changed resume identity')
        search = LiteratureJointSearch(case['design']['maximum_caps_deg'], case['dsp_seed'], history,
            state=saved['dsp_state'] if saved else None, profile='dsp', **manifest['policy'])
        state = saved or dict(configuration_sha256=identity, dsp_state=search.state,
            dsp_timings=[], random_rows=deepcopy(history), random_timings=[])
        audit(state, case, history)
        if (root/'report.json').exists():
            report = read(root/'report.json')
            if report['checkpoint_sha256'] != sha(path) or report['configuration_sha256'] != identity:
                raise ValueError('Changed completed report')
            audit(state, case, history, final=True)
            return report

        def take(method):
            start = time.monotonic()
            caps = (search.ask() if method == 'dsp' else uniform_point(
                case['design']['maximum_caps_deg'], case['random_seed'], len(state['random_timings'])))
            selection_seconds = time.monotonic()-start
            row, _ = evaluate(root/method, base, prepared, caps,
                case['nominal_sha256'], original['source_domain_randomization'])
            # Preserve the actual evaluation cost if interrupted after raw save.
            feedback_seconds = read(row['raw_trial_path'])['feedback_seconds']
            start = time.monotonic()
            if method == 'dsp':
                search.tell(caps, row)
                timing = dict(search.last_timing)
                state['dsp_state'] = search.state
            else:
                i = len(state['random_rows'])
                state['random_rows'].append(dict(row, index=i, query_index=i,
                    pre_caps_deg=caps, observation_source='additional_iid_uniform_query'))
                timing = dict(fit_seconds=0., acquisition_seconds=selection_seconds)
            registration_seconds = time.monotonic()-start
            timing.update(selection_seconds=selection_seconds, feedback_seconds=feedback_seconds,
                registration_seconds=registration_seconds,
                query_seconds=selection_seconds+feedback_seconds+registration_seconds)
            state[f'{method}_timings'].append(timing)
            write_json(path, state)

        for i in range(BUDGET):
            order = case['paired_order'] if i % 2 == 0 else case['paired_order'][::-1]
            for method in order:
                if len(state[f'{method}_timings']) <= i:
                    take(method)
            if (i+1) % 8 == 0:
                print(json.dumps(dict(event='paired', case=case['case'], extra=i+1)), flush=True)
        target = sum(t['query_seconds'] for t in state['dsp_timings'])
        while sum(t['query_seconds'] for t in state['random_timings']) <= target:
            if len(state['random_timings']) >= manifest['settings']['maximum_random_queries']:
                raise RuntimeError('Random safety ceiling reached before time budget; no complete claim')
            take('random')
    audit(state, case, history, final=True)
    verify(manifest)
    n0 = len(history)
    count, random_seconds = time_prefix(state['random_timings'], target)
    dsp = dict(selected(state['dsp_state']['observations']), additional_queries=BUDGET,
        total_queries=n0+BUDGET, additional_seconds=target, total_seconds=initial_seconds+target)
    random32 = dict(selected(state['random_rows'][:n0+BUDGET]), additional_queries=BUDGET,
        total_queries=n0+BUDGET,
        additional_seconds=sum(t['query_seconds'] for t in state['random_timings'][:BUDGET]))
    random32['total_seconds'] = initial_seconds+random32['additional_seconds']
    random_time = dict(selected(state['random_rows'][:n0+count]), additional_queries=count,
        total_queries=n0+count, additional_seconds=random_seconds,
        total_seconds=initial_seconds+random_seconds,
        time_budget_seconds=initial_seconds+target, slack_seconds=target-random_seconds)
    report = dict(case=case['case'], task_id=case['task_id'], seed=case['seed'], complete=True,
        configuration_sha256=identity, initial_queries=n0, initial_seconds=initial_seconds,
        dimensions=case['design']['effective_dimensions'], initial_best=selected(history),
        same_budget=dict(dsp=dsp, random=random32, dsp_improvement_pct=summarize_pair(dsp, random32)),
        same_time=dict(dsp=dsp, random=random_time, dsp_improvement_pct=summarize_pair(dsp, random_time)),
        random_executed_queries=len(state['random_timings']),
        warning_count=sum(len(d['warnings']) for d in state['dsp_state']['diagnostics']),
        dsp_timing={k: sum(t[k] for t in state['dsp_timings']) for k in
            ('fit_seconds', 'acquisition_seconds', 'selection_seconds', 'feedback_seconds', 'registration_seconds')},
        checkpoint_sha256=sha(path), common_initial_sha256=sha(root/'common_initial.json'),
        curves=[dict(extra_budget=b,
            dsp=selected(state['dsp_state']['observations'][:n0+b]),
            random=selected(state['random_rows'][:n0+b])) for b in (0, 8, 16, 24, 32)])
    write_json(root/'report.json', report)
    print(json.dumps(dict(event='complete_case', case=case['case'], random_time_queries=count,
        budget_gain_pct=report['same_budget']['dsp_improvement_pct']['velocity_rad_s'],
        time_gain_pct=report['same_time']['dsp_improvement_pct']['velocity_rad_s'])), flush=True)
    return report


def aggregate(reports):
    result = {}
    for condition in ('same_budget', 'same_time'):
        pairs = [r[condition] for r in reports]
        result[condition] = dict(cases=len(pairs), methods={m: dict(
            qualified_cases=sum(p[m]['best'] is not None for p in pairs),
            mean_total_queries=mean(p[m]['total_queries'] for p in pairs) if pairs else None,
            mean_total_seconds=mean(p[m]['total_seconds'] for p in pairs) if pairs else None,
            mean_metrics={k: mean(p[m]['metrics'][k] for p in pairs if p[m]['metrics'] is not None)
                if any(p[m]['metrics'] is not None for p in pairs) else None for k in METRICS})
            for m in ('dsp', 'random')},
            dsp_improvement_pct={k: _difference_stats([p['dsp_improvement_pct'][k] for p in pairs
                if p['dsp_improvement_pct'] is not None and p['dsp_improvement_pct'][k] is not None])
                for k in METRICS})
    return result


def _difference_stats(values):
    return dict(mean=mean(values) if values else None, median=median(values) if values else None,
        better_over_0p1=sum(v > .1 for v in values), worse_over_0p1=sum(v < -.1 for v in values),
        paired_cases=len(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--run-first', type=int)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.run_first is not None and not 1 <= args.run_first <= 60:
        parser.error('Positive workers and optional 1..60 preflight required')
    os.environ.update(_THREAD_ENV)
    output = args.output.resolve()
    manifest = prepare(output)
    if args.prepare_only:
        return
    cases = manifest['cases'][:args.run_first]
    reports, errors, started = [], [], time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_case, (c, manifest, str(output))): c['case'] for c in cases}
        for future in as_completed(jobs):
            try:
                reports.append(future.result())
            except Exception as error:
                import traceback
                errors.append(dict(case=jobs[future], error=str(error), traceback=traceback.format_exc()))
            summary = dict(complete=len(reports) == 60 and not errors, completed_cases=len(reports),
                expected_cases=60, errors=errors, cases=sorted(reports, key=lambda r: r['case']),
                comparison=aggregate(reports), invocation_wall_seconds=time.monotonic()-started)
            write_json(output/'summary.json', summary)
    if errors:
        raise SystemExit('Experiment failed; inspect summary; identical command resumes')
    if len(reports) == 60:
        verify(manifest)
        write_json(output/'completion.json', dict(complete=True, cases=60,
            manifest_sha256=sha(output/'manifest.json'), summary_sha256=sha(output/'summary.json')))


if __name__ == '__main__':
    main()
