"""Fresh continuous speed-only T1: PRE=0 -> POST, then fixed POST -> PRE.

This schedules the existing search and public counterfactual backend. Neither
motion generation nor feasibility evaluation is implemented in this script.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from annotate_custom_layouts import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_pre_post_t1_60 import best_row, evaluate
from benchmark_paper_cbo import pack, stable_seed, unpack
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import digest, read, sha
from benchmark_three_model_uncensored import full_table_failure
from continuous_t1_search import ContinuousT1Search
from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial,
)
from tasktol.tolerance.grid import box_corner_initial_caps
from tasktol.tolerance.labeling import release_peak_label

SOURCE = Path('analysis_results/joint_pre_post_t1_60_extra64_20261019')
OUTPUT = Path('analysis_results/sequential_continuous_t1_60_extra16_20261019')
PROTOCOL = Path('experiment_records/2026-10-19_sequential_continuous_t1_60/protocol_zh.md')
CODE_PATHS = (__file__, 'benchmark_joint_pre_post_t1_60.py', 'continuous_t1_search.py',
    'benchmark_paper_cbo.py', 'benchmark_paper_cbo_ablation.py',
    'benchmark_paper_cbo_clearance_only.py', 'benchmark_three_model_cbo.py',
    'benchmark_three_model_uncensored.py', 'benchmark_peak_label_robustness.py',
    'tasktol/tolerance/grid.py', 'tasktol/tolerance/labeling.py', 'uv.lock')


def stage_design(maximum):
    maximum = list(map(float, maximum))
    if len(maximum) != 6 or any(v not in (0., 30.) for v in maximum):
        raise ValueError('Require six task-declared 0/30 bounds, not measured peaks')
    points = [list(p) for p in box_corner_initial_caps(maximum)]
    return dict(maximum_caps_deg=maximum, initial_caps_deg=points,
        unique_initial_count=len(points), effective_dimensions=sum(v > 0 for v in maximum),
        policy='full declared continuous 0..30; zero/full/single-max/single-zero; no rounding or peak clipping')


def pair_coordinates(stage, caps, fixed_post):
    if stage == 'postgrasp':
        return [0.] * 6 + list(caps)
    if stage == 'pregrasp' and fixed_post is not None and len(fixed_post) == 6:
        return list(caps) + list(fixed_post)
    raise ValueError('PRE requires the exact selected POST search box')


def peak_annotation(row):
    """Use both stage peaks from one selected full rollout, never splice labels."""
    if row is None:
        return None
    path = Path(row['raw_trial_path'])
    if sha(path) != row['raw_trial_sha256']:
        raise ValueError('Changed selected raw trial')
    saved = read(path)
    if (saved['row']['actual_pre_caps_deg'] != row['pre_caps_deg']
            or saved['row']['actual_post_caps_deg'] != row['post_caps_deg']
            or saved['row']['velocity_rad_s'] != row['velocity_rad_s']):
        raise ValueError('Annotation differs from selected physical pair')
    result = saved['result']
    label = release_peak_label(dict(success=row['success'],
        trajectory_complete=row['trajectory_complete'], velocity_rad_s=row['velocity_rad_s'],
        pre_caps_deg=row['pre_caps_deg'], post_caps_deg=row['post_caps_deg'],
        rollout=dict(semantic_subtask_index=0,
            subtask_release_statistics=result['evaluation']['sqp_subtask_stage_release_extrema_deg'])))
    return dict(label, raw_trial_path=str(path.resolve()), raw_trial_sha256=sha(path))


def audit_stage(state, design, stage, fixed_post, budget):
    rows = state['observations']
    n0 = design['unique_initial_count']
    if len(rows) != n0 + (budget if design['effective_dimensions'] else 0):
        raise ValueError('Incomplete stage budget')
    if [r['pre_caps_deg'] for r in rows[:n0]] != design['initial_caps_deg']:
        raise ValueError('Changed initialization order')
    for row in rows:
        caps = row['pre_caps_deg']
        if (len(caps) != 6 or state['continuous_points'][row['index']] != caps
                or any(not np.isfinite(v) or not 0 <= v <= u
                       for v, u in zip(caps, design['maximum_caps_deg']))
                or row['actual_pre_caps_deg'] + row['actual_post_caps_deg']
                    != pair_coordinates(stage, caps, fixed_post)
                or sha(row['raw_trial_path']) != row['raw_trial_sha256']):
            raise ValueError('Changed stage coordinates, fixed box or raw feedback')
        if row['success'] and (not row['trajectory_complete'] or row['minimum_clearance_m'] < .005):
            raise ValueError('Invalid qualified stage incumbent')
    for diagnostic in state['diagnostics']:
        prefix = rows[:diagnostic['after_queries']]
        if (set(diagnostic['objective_indices']) !=
                {r['index'] for r in prefix if r['success'] or full_table_failure(r)}
                or set(diagnostic['clearance_indices']) !=
                    {r['index'] for r in prefix if r['trajectory_complete']}
                or set(diagnostic['solver_indices']) != {r['index'] for r in prefix}):
            raise ValueError('Invalid or future observations entered a model')


def run_stage(root, case, stage, fixed_post, base, prepared, nominal_hash, manifest):
    settings = manifest['settings']
    maximum = case['design']['maximum_caps_deg'][6:] if stage == 'postgrasp' else case['design']['maximum_caps_deg'][:6]
    design = stage_design(maximum)
    seed = stable_seed(settings['master_seed'], case['case'], stage, 'sequential_continuous_t1')
    identity = digest(dict(case=case, stage=stage, fixed_post=fixed_post, design=design,
        settings=settings, code=manifest['code_sha256'], nominal_sha256=nominal_hash))
    stage_root = root / stage
    immutable_json(stage_root/'initial_design.json', dict(design, fixed_post_caps_deg=fixed_post,
        fixed_pre_caps_deg=[0.] * 6 if stage == 'postgrasp' else None, search_seed=seed))
    checkpoint = stage_root/'search.json'
    state, timings = None, []
    if checkpoint.exists():
        saved = read(checkpoint)
        if saved['configuration_sha256'] != identity:
            raise ValueError('Changed sequential stage checkpoint configuration')
        state, timings = unpack(saved['state']), saved['query_timings']
        for row in state['observations']:
            if (sha(row['raw_trial_path']) != row['raw_trial_sha256']
                    or row['actual_pre_caps_deg'] + row['actual_post_caps_deg'] !=
                        pair_coordinates(stage, row['pre_caps_deg'], fixed_post)):
                raise ValueError('Changed stage history or fixed box')
    search = ContinuousT1Search(design['maximum_caps_deg'], seed,
        initial_caps=design['initial_caps_deg'], state=state, cache=Path(settings['cache']),
        burnin=settings['burnin'], mcmc_iters=settings['mcmc_iters'],
        sobol_points=settings['sobol_points'], restarts=settings['restarts'],
        optimizer_maxiter=settings['optimizer_maxiter'], duplicate_tolerance=settings['duplicate_tolerance'])
    n0 = design['unique_initial_count']
    target = n0 + (settings['additional_budget'] if design['effective_dimensions'] else 0)
    print(json.dumps(dict(event='stage_start', case=case['case'], stage=stage,
        initial=n0, total=target, resumed=len(search.state['observations']))), flush=True)
    while len(search.state['observations']) < target:
        caps = search.ask()
        row, seconds = evaluate(root, base, prepared, pair_coordinates(stage, caps, fixed_post),
                                 nominal_hash, case['source_domain_randomization'])
        search.tell_outcome(caps, row)
        committed = search.state['observations'][-1]
        # The legacy GP pre_caps_deg field always remains a SIX-D stage coordinate.
        committed.update({k: v for k, v in row.items() if k not in ('index', 'pre_caps_deg')})
        committed.update(search_stage=stage, search_stage_caps_deg=list(caps),
                         query_index=len(search.state['observations'])-1)
        n = len(search.state['observations'])
        timings.append(dict(query=n, **search.last_timing, feedback_seconds=seconds))
        write_json(checkpoint, dict(configuration_sha256=identity,
            state=pack(search.state), query_timings=timings))
        if n == n0 or n > n0 and (n-n0) % 4 == 0:
            best = best_row(search.state['observations'])
            print(json.dumps(dict(event='stage_progress', case=case['case'], stage=stage,
                query=n, initial=n0, adaptive=max(0, n-n0),
                best_velocity=None if best is None else best['velocity_rad_s'])), flush=True)
    audit_stage(search.state, design, stage, fixed_post, settings['additional_budget'])
    rows = search.state['observations']
    result = dict(stage=stage, complete=True, configuration_sha256=identity,
        design=design, initial_queries=n0, adaptive_queries=len(rows)-n0, queries=len(rows),
        fixed_post_caps_deg=fixed_post, best=best_row(rows),
        curves=[dict(extra_budget=b, best=best_row(rows[:n0+b]))
                for b in (0, 4, 8, 12, 16) if b <= len(rows)-n0],
        qualified_queries=sum(r['success'] for r in rows),
        failure_reasons=dict(Counter(r['reason'] for r in rows if not r['success'])),
        full_table_only_failures=sum(full_table_failure(r) for r in rows),
        model_fit_seconds=sum(t['fit_seconds'] for t in timings),
        acquisition_seconds=sum(t['acquisition_seconds'] for t in timings),
        feedback_seconds=sum(t['feedback_seconds'] for t in timings),
        search_path=str(checkpoint.resolve()), search_sha256=sha(checkpoint))
    write_json(stage_root/'selection.json', result)
    return result


def run_case(job):
    case, manifest, output = job
    if code_fingerprint() != manifest['backend_code_sha256']:
        raise ValueError('Changed backend in worker')
    root, settings = Path(output)/'cases'/case['case'], manifest['settings']
    base = replace(CounterfactualTrialSpec(**case['source_spec']), execution_mode='kinematic',
        sqp_loss_profile='delta_q_squared_only', sqp_loss_weights=(1., 0., settings['ema_weight']),
        sqp_squared_acceleration_weight=0., sqp_max_time_s=0., ipopt_max_iterations=20,
        kinematic_check_table_collisions=True, kinematic_record_robot_table_clearance=True,
        kinematic_continue_after_table_contact=True, kinematic_sampling_stride=1)
    started = time.monotonic()
    with patch('mujoco.mj_step', side_effect=AssertionError('Physics forbidden in annotation')):
        model, data, _, _, executor, metadata = _setup_trial(base, kinematic_only=True)
        if executor._pending_subtask_planners:
            raise ValueError('Require a complete single-subtask nominal plan')
        nominal = dict(qpos=data.qpos.tolist(), qvel=data.qvel.tolist(), body_pos=model.body_pos.tolist(),
            frames=[dict(position=f.position.tolist(), rotation=f.rotation.tolist(),
                         gripper_closed=f.gripper_closed, phase=f.phase) for f in executor.frames],
            metadata=metadata)
        nominal_hash = digest(nominal)
        prior_nominal = read(Path(manifest['joint_source'])/'cases'/case['case']/'nominal.json')
        if nominal_hash != prior_nominal['sha256']:
            raise ValueError('Scene/nominal differs from the joint experiment')
        immutable_json(root/'nominal.json', dict(nominal, sha256=nominal_hash))
        prepared = PreparedNominalTrial(model, data, base.robot_uid, tuple(executor.frames), metadata)
        post = run_stage(root, case, 'postgrasp', None, base, prepared, nominal_hash, manifest)
        pre = None
        if post['best'] is not None:
            # Freeze SEARCH bounds, never the clipped POST annotation.
            pre = run_stage(root, case, 'pregrasp', post['best']['post_caps_deg'],
                            base, prepared, nominal_hash, manifest)
    best = None if pre is None else pre['best']
    stages = [s for s in (post, pre) if s is not None]
    report = dict(case=case['case'], task_id=case['task_id'], seed=case['seed'], complete=True,
        status='selected' if best is not None else 'no_feasible_post' if pre is None else 'no_feasible_pre',
        best=best, post=post, pre=pre, tolerance_annotation=peak_annotation(best),
        initial_queries=sum(s['initial_queries'] for s in stages),
        adaptive_queries=sum(s['adaptive_queries'] for s in stages),
        queries=sum(s['queries'] for s in stages),
        unique_replays=len(list((root/'evaluations').glob('*/trial.json'))),
        model_fit_seconds=sum(s['model_fit_seconds'] for s in stages),
        acquisition_seconds=sum(s['acquisition_seconds'] for s in stages),
        feedback_seconds=sum(s['feedback_seconds'] for s in stages),
        current_invocation_seconds=time.monotonic()-started)
    write_json(root/'report.json', report)
    return report


def verify_context(manifest):
    if (code_fingerprint() != manifest['backend_code_sha256']
            or any(sha(p) != h for p, h in manifest['code_sha256'].items())
            or sha(PROTOCOL) != manifest['protocol_sha256']
            or sha(Path(manifest['joint_source'])/'manifest.json') != manifest['joint_manifest_sha256']):
        raise ValueError('Frozen code, protocol or source manifest changed')


def prepare(source, output, *, limit=None, additional_budget=16):
    source, output = source.resolve(), output.resolve()
    if additional_budget < 0 or limit is not None and not 1 <= limit <= 60:
        raise ValueError('Require nonnegative budget and optional 1..60 limit')
    if (output/'manifest.json').exists():
        manifest = read(output/'manifest.json')
        if (manifest['joint_source'] != str(source) or manifest['limit'] != limit
                or manifest['settings']['additional_budget'] != additional_budget):
            raise ValueError('Changed experiment/resume settings')
        verify_context(manifest)
        return manifest
    joint = read(source/'manifest.json')
    if len(joint['cases']) != 60 or joint['backend_code_sha256'] != code_fingerprint():
        raise ValueError('Require the same 60-case cohort and current joint backend')
    settings = dict(joint['settings'], additional_budget=additional_budget)
    settings.pop('limit')
    cases = sorted(joint['cases'], key=lambda c: c['case'])[:limit]
    designs = [stage_design(c['design']['maximum_caps_deg'][offset:offset+6])
               for c in cases for offset in (6, 0)]
    manifest = dict(joint_source=str(source), joint_manifest_sha256=sha(source/'manifest.json'),
        settings=settings, limit=limit, cases=cases, backend_code_sha256=code_fingerprint(),
        code_sha256={p: sha(p) for p in CODE_PATHS}, protocol_sha256=sha(PROTOCOL),
        method='unchanged continuous T1; V GP + kinematic classifier + clearance GP',
        objective='full trajectory mean joint velocity only', stage_order=['postgrasp', 'pregrasp'],
        stage_policy='PRE=0 search POST; freeze exact POST search box, search PRE; no return to POST',
        bounds='task-declared directions continuous 0..30; no peak restriction or rounding',
        label_policy='both stage actual signed peaks from final PRE-best rollout; no replay with clipped labels',
        historical_observations_enter_models=False, shutdown=False,
        expected_initial_queries=sum(d['unique_initial_count'] for d in designs),
        maximum_adaptive_queries=additional_budget*sum(bool(d['effective_dimensions']) for d in designs))
    immutable_json(output/'manifest.json', manifest)
    return manifest


def summarize(output, manifest, reports, errors, wall_seconds):
    summary = dict(complete=len(reports) == len(manifest['cases']) and not errors,
        expected_cases=len(manifest['cases']), completed_cases=len(reports), errors=errors,
        qualified_cases=sum(r['best'] is not None for r in reports), wall_seconds=wall_seconds,
        initial_queries=sum(r['initial_queries'] for r in reports),
        adaptive_queries=sum(r['adaptive_queries'] for r in reports),
        unique_replays=sum(r['unique_replays'] for r in reports),
        status_counts=dict(Counter(r['status'] for r in reports)),
        cases=sorted(reports, key=lambda r: r['case']))
    write_json(output/'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--additional-budget', type=int, default=16)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Require positive worker count')
    os.environ.update(_THREAD_ENV)
    manifest = prepare(args.source, args.output, limit=args.limit, additional_budget=args.additional_budget)
    print(json.dumps(dict(event='manifest', cases=len(manifest['cases']),
        initial_queries=manifest['expected_initial_queries'],
        maximum_adaptive_queries=manifest['maximum_adaptive_queries'],
        tasks=dict(Counter(c['task_id'] for c in manifest['cases'])))), flush=True)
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
            summary = summarize(args.output, manifest, reports, errors, time.monotonic()-started)
            print(json.dumps(dict(event='case_finished', completed=len(reports),
                total=len(futures), errors=len(errors), qualified=summary['qualified_cases'])), flush=True)
    summary = summarize(args.output, manifest, reports, errors, time.monotonic()-started)
    if not summary['complete']:
        raise SystemExit('Some cases failed; inspect summary.json and resume the same command')
    write_json(args.output/'completion.json', dict(complete=True, cases=len(reports),
        manifest_sha256=sha(args.output/'manifest.json'), summary_sha256=sha(args.output/'summary.json')))


if __name__ == '__main__':
    main()
