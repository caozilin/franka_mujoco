"""Rank completed all-30deg FK trials by full-trajectory minimum sigma.

Only schedules the existing run_trial -> formal counterfactual backend. Table
violations are recorded without abort; incomplete prefixes never enter rank.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import multiprocessing
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import write_json
from benchmark_custom_layout_pre_grid import run_trial
from benchmark_difficult_seed_screen import TASKS, make_config
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import digest, read, sha
from tasktol.control.task_space.conditioning import SIGMA_MIN_NORMALIZATION, sigma_min_normalization_metadata
from tasktol.simulation.robots import get_robot_spec


SOURCES = (
    Path('analysis_results/difficult_seed_screen_current_plan_20261012'),
    Path('analysis_results/difficult_seed_screen_domain_randomized_kinematic_20261010_table_bounded_v59'),
)
COHORT = Path('analysis_results/tolerance_cohort_25hard_5improvable_20261012/cohort.json')
PREVIOUS_OUTPUT = Path('analysis_results/full30_low_sigma_1958_20261016')
OUTPUT = Path('analysis_results/full30_low_sigma_normalized_1958_20261016')


def candidate_pool(sources=SOURCES, cohort=COHORT):
    pool = {}
    for source in sources:
        for path in sorted(source.glob('*/seed_*/pair.json')):
            row = read(path)
            pool.setdefault((row['task_id'], row['seed']), path)
    if cohort is not None:
        for row in read(cohort)['cases']:
            pool.setdefault((row['task_id'], row['seed']), Path(row['pair_path']))
    if not pool or any(task not in TASKS for task, seed in pool):
        raise ValueError('Require the existing ten-task historical seed pool')
    return [(task, seed, path) for (task, seed), path in sorted(pool.items())]


def classify_clearance(value):
    if value >= .005:
        return 'pass_5mm'
    if value <= 0:
        return 'table_contact_or_penetration'
    return 'below_5mm_without_contact'


def summarize_trial(config, raw, raw_path):
    rollout = raw['rollout']
    result = rollout['counterfactual_result']
    spec, evaluation = result['spec'], result['evaluation']
    if (rollout['execution_mode'] != 'kinematic' or rollout['physics_steps'] != 0
            or spec['sqp_loss_profile'] != 'delta_q_squared_only'
            or spec['sqp_squared_acceleration_weight'] != 0
            or not spec['kinematic_continue_after_table_contact']):
        raise ValueError('Wrong backend, objective or table recording policy')
    if (raw['pre_caps_deg'] != config['full30_pre_caps_deg']
            or raw['post_caps_deg'] != config['full30_post_caps_deg']):
        raise ValueError('Both task-declared stages must be fully open at30deg')
    complete = bool(raw['trajectory_complete'])
    metrics = rollout['standard_metrics']
    trajectory = rollout['trajectory_metric_domains']['optimized_10hz']
    normalized = trajectory.get('minimum_sigma_min_velocity_normalized')
    raw_sigma = trajectory.get('minimum_sigma_min_full')
    normalization = evaluation.get('sigma_min_normalization')
    if metrics.get('sigma_min') != normalized:
        raise ValueError('Standard sigma must use normalized value, never raw fallback')
    clearance = rollout['robot_table_clearance']['distribution']['minimum_m']
    if complete:
        if normalization != sigma_min_normalization_metadata(get_robot_spec('panda').joint_velocity_limits):
            raise ValueError('Missing or changed velocity normalization metadata')
        if (not evaluation['trajectory_complete'] or not evaluation['optimizer_feasible']
                or not evaluation['kinematic_feasible_without_table']
                or not rollout['solver_completed']):
            raise ValueError('Complete trajectory disagrees with solver evidence')
        for value in (normalized, raw_sigma, metrics['velocity_rad_s'], clearance):
            if value is None or not math.isfinite(value):
                raise ValueError('Complete trajectory needs finite sigma, speed and clearance')
        if metrics['sigma_min'] < 0:
            raise ValueError('Singular values cannot be negative')
    randomization = result['domain_randomization']['seed_routing']
    if (randomization['environment_randomization_enabled'] is not True
            or randomization['environment_seed'] != config['case']['seed']):
        raise ValueError('Wrong frozen randomized seed')
    return dict(task_id=config['case']['task_id'], task_name=TASKS[config['case']['task_id']],
        seed=config['case']['seed'], trajectory_complete=complete,
        sigma_min=metrics['sigma_min'] if complete else None,
        sigma_min_raw=raw_sigma if complete else None,
        sigma_min_normalization=normalization,
        velocity_rad_s=metrics['velocity_rad_s'] if complete else None,
        acceleration_rad_s2=metrics['acceleration_rad_s2'] if complete else None,
        mY=metrics['mY'] if complete else None,
        minimum_clearance_m=clearance if complete else None,
        clearance_status=classify_clearance(clearance) if complete else 'incomplete_not_ranked',
        annotation_success=raw['success'], reason=raw['reason'], frames=rollout['frames'],
        prefix_diagnostic=(None if complete else dict(sigma_min=metrics.get('sigma_min'),
            sigma_min_raw=raw_sigma,
            minimum_clearance_m=clearance, failure_details=evaluation.get('hard_failure_details'))),
        pre_caps_deg=raw['pre_caps_deg'], post_caps_deg=raw['post_caps_deg'],
        actual_release=rollout['release_statistics'],
        nominal_plan_table=result['domain_randomization'].get('nominal_plan_table'),
        raw_trial_path=str(Path(raw_path).resolve()), raw_trial_sha256=sha(raw_path))


def rank_complete(rows, count=50):
    eligible = [row for row in rows if row['trajectory_complete']]
    if any(row['sigma_min'] is None or not math.isfinite(row['sigma_min']) for row in eligible):
        raise ValueError('Missing complete-trajectory sigma')
    if len({(row['task_id'], row['seed']) for row in rows}) != len(rows):
        raise ValueError('Duplicate task/seed')
    return [dict(row, rank=i+1) for i, row in enumerate(sorted(eligible,
        key=lambda row:(row['sigma_min'], row['task_id'], row['seed']))[:count])]


def prepare(output, limit=None, source_experiment=PREVIOUS_OUTPUT):
    source_experiment = Path(source_experiment).resolve()
    previous, done = read(source_experiment/'manifest.json'), read(source_experiment/'completion.json')
    if (not done['complete'] or done['manifest_sha256'] != sha(source_experiment/'manifest.json')
            or done['summary_sha256'] != sha(source_experiment/'summary.json')):
        raise ValueError('Require unchanged completed original full30 pool')
    candidates = previous['cases']
    if limit is not None:
        candidates = candidates[:limit]
    fingerprint = code_fingerprint()
    cases = []
    for old in candidates:
        task_id, seed = old['task_id'], old['seed']
        config = dict(old['config'], root=str((output/'cases'/task_id/f'seed_{seed:05d}').resolve()),
                      code_sha256=fingerprint)
        config.pop('config_sha256')
        config['config_sha256'] = digest(config)
        immutable_json(Path(config['root'])/'base_config.json', config)
        old_raw = Path(old['config']['root'])/'trials/baseline_30.json'
        cases.append(dict(old, config=config, previous_raw_path=str(old_raw),
                          previous_raw_sha256=sha(old_raw)))
    manifest = dict(cases=cases, total_cases=len(cases), backend_code_sha256=fingerprint,
        script_sha256=sha(__file__), uv_lock_sha256=sha('uv.lock'),
        source_pool='union of two completed, table-bounded ten-task screens and300 cohort',
        source_manifests={str(path/'manifest.json'):sha(path/'manifest.json') for path in SOURCES},
        source_cohort_path=str(COHORT.resolve()), source_cohort_sha256=sha(COHORT),
        execution_mode='kinematic', physics_steps=0, environment_randomization_probability=1.,
        objective='velocity only; exact squared_delta_q; no acceleration or sigma loss',
        bounds='PRE and POST all task-declared signed directions30deg; other directions0',
        ranking='ascending dimensionless sigma_min(Dx^-1 Jg Dq) minimum over full10Hz trajectory',
        sigma_min_normalization=sigma_min_normalization_metadata(get_robot_spec('panda').joint_velocity_limits),
        source_experiment=str(source_experiment),
        previous_manifest_sha256=sha(source_experiment/'manifest.json'),
        previous_summary_sha256=sha(source_experiment/'summary.json'),
        replay_policy='same frozen task/seed and bounds; require exact old trajectory scalar reproduction',
        acceptance='complete kinematically admissible trajectory; any table distance included and flagged',
        exclude='optimizer, planning, self-collision failures or any incomplete prefix',
        top_count=50, workers_default=10, shutdown=False)
    immutable_json(output/'manifest.json', manifest)
    return manifest


def verify_original_replay(old, new):
    """Only sigma reporting changes; the velocity-only trajectory must not."""
    for key in ('success', 'task_success', 'trajectory_complete', 'reason',
                'pre_caps_deg', 'post_caps_deg', 'velocity_rad_s'):
        if old[key] != new[key]:
            raise ValueError(f'Trajectory changed: {key}')
    a, b = old['rollout'], new['rollout']
    for key in ('frames', 'solver_completed', 'optimizer_rejected_frames',
                'robot_table_clearance', 'release_statistics', 'rotation_release'):
        if a[key] != b[key]:
            raise ValueError(f'Trajectory changed: rollout.{key}')
    for key in ('velocity_rad_s', 'acceleration_rad_s2', 'mY'):
        if a['standard_metrics'][key] != b['standard_metrics'][key]:
            raise ValueError(f'Trajectory changed: standard_metrics.{key}')
    for key, value in a['trajectory_metric_domains']['optimized_10hz'].items():
        if b['trajectory_metric_domains']['optimized_10hz'][key] != value:
            raise ValueError(f'Trajectory changed: optimized_10hz.{key}')
    if a['counterfactual_result']['domain_randomization'] != b['counterfactual_result']['domain_randomization']:
        raise ValueError('Scene or nominal branch changed')


def run_case(job):
    case, fingerprint = job
    os.environ.update(_THREAD_ENV)
    if code_fingerprint() != fingerprint:
        raise ValueError('Execution code changed during frozen experiment')
    config = case['config']
    started = time.monotonic()
    raw = run_trial(config, None, retry_runtime_errors=True)
    if raw['runtime_error']:
        raise RuntimeError(raw['error'])
    path = Path(config['root'])/'trials/baseline_30.json'
    if sha(case['previous_raw_path']) != case['previous_raw_sha256']:
        raise ValueError('Original raw trajectory changed')
    verify_original_replay(read(case['previous_raw_path']), raw)
    row = summarize_trial(config, raw, path)
    row.update(elapsed_seconds_this_invocation=time.monotonic()-started,
               exact_original_reproduction=True,
               previous_raw_path=case['previous_raw_path'], previous_raw_sha256=case['previous_raw_sha256'],
               source_pair_path=case['source_pair_path'], source_pair_sha256=case['source_pair_sha256'])
    write_json(Path(config['root'])/'sigma_summary.json', row)
    return row


def summarize(output, manifest, rows, errors, elapsed):
    ordered = sorted(rows, key=lambda row:(row['task_id'], row['seed']))
    top = rank_complete(ordered, manifest['top_count'])
    summary = dict(complete=len(rows)==manifest['total_cases'] and not errors,
        total_cases=manifest['total_cases'], completed_cases=len(rows), errors=errors,
        trajectory_complete_count=sum(row['trajectory_complete'] for row in rows),
        incomplete_count=sum(not row['trajectory_complete'] for row in rows),
        clearance_counts=dict(Counter(row['clearance_status'] for row in rows)),
        elapsed_seconds_this_invocation=elapsed, ranked_count=len(top), top50=top, rows=ordered,
        task_counts=dict(Counter(row['task_id'] for row in rows)))
    write_json(output/'summary.json', summary)
    write_json(output/'top50.json', dict(complete=summary['complete'],
        manifest_sha256=sha(output/'manifest.json'), scope=manifest['source_pool'],
        sigma_min_normalization=manifest['sigma_min_normalization'], points=top))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--source-experiment', type=Path, default=PREVIOUS_OUTPUT)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 10 or (args.limit is not None and args.limit <= 0):
        parser.error('workers1..10 and positive optional limit required')
    os.environ.update(_THREAD_ENV)
    output = args.output.resolve()
    manifest = prepare(output, args.limit, args.source_experiment)
    started, rows, errors = time.monotonic(), [], []
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = {pool.submit(run_case, (case, manifest['backend_code_sha256'])):case
                   for case in manifest['cases']}
        for future in as_completed(futures):
            case = futures[future]
            try:
                rows.append(future.result())
            except Exception as error:
                errors.append(dict(task_id=case['task_id'], seed=case['seed'],
                                   error=f'{type(error).__name__}: {error}'))
                print(errors[-1], flush=True)
            if (len(rows)+len(errors))%10==0 or len(rows)+len(errors)==len(futures):
                summary = summarize(output, manifest, rows, errors, time.monotonic()-started)
                print(dict(completed=len(rows), total=len(futures), errors=len(errors),
                    complete_trajectories=summary['trajectory_complete_count'],
                    minimum_sigma=summary['top50'][0]['sigma_min'] if summary['top50'] else None,
                    seconds=round(time.monotonic()-started,1)), flush=True)
    summary = summarize(output, manifest, rows, errors, time.monotonic()-started)
    if errors:
        raise RuntimeError('Runtime/provenance errors are not robot failures; see summary')
    write_json(output/'completion.json', dict(complete=summary['complete'], cases=len(rows),
        manifest_sha256=sha(output/'manifest.json'), summary_sha256=sha(output/'summary.json'),
        top50_sha256=sha(output/'top50.json'), elapsed_seconds=time.monotonic()-started))


if __name__ == '__main__':
    raise SystemExit(main())
