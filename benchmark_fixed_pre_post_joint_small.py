"""One POST refinement round with frozen PRE, using the existing joint CBO.

Experiment scheduling only; all points call run_trial's formal backend.
The generic BO class names its coordinate field pre_caps_deg. In checkpoints
that field is the POST model coordinate; actual_pre_caps_deg is the fixed PRE.
Public result rows restore the physical PRE/POST field meanings.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import write_json
from benchmark_continuous_t1_60 import point_config
from benchmark_custom_layout_pre_grid import effective_caps, run_trial
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_single30 import best_known_joint
from benchmark_joint_t1_small import add_joint_score
from benchmark_paper_cbo import pack, unpack, stable_seed
from benchmark_post_then_pre_clearance import immutable_json, trial_file
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_clearance_compare import rich_row
from benchmark_stage_joint_search import digest, read, sha
from benchmark_stage_tolerance_corners import stage_config
from benchmark_three_model_cbo import solver_outcome
from benchmark_three_model_uncensored import full_table_failure
from continuous_joint_t1_search import ContinuousJointT1Search
from continuous_tolerance_design import continuous_initial_design

SOURCE = Path('analysis_results/joint_t1_fifth_all60_extra16_20261013')
OUTPUT = Path('analysis_results/fixed_pre_post_joint10_extra16_20261014')
PROTOCOL = Path('experiment_records/2026-10-14_fixed_pre_post_joint_small/protocol_zh.md')
CODE_PATHS = (__file__, 'benchmark_joint_t1_small.py', 'benchmark_joint_single30.py',
    'benchmark_continuous_t1_60.py', 'continuous_joint_t1_search.py',
    'continuous_t1_search.py', 'continuous_tolerance_design.py',
    'benchmark_custom_layout_pre_grid.py', 'benchmark_stage_tolerance_corners.py',
    'benchmark_three_model_cbo.py', 'benchmark_three_model_uncensored.py',
    'tasktol/tolerance/metrics.py')


def select_cases(cases):
    chosen = []
    for task in sorted({c['task_id'] for c in cases}):
        rows = [c for c in cases if c['task_id'] == task]
        if task == 'geometry_region_cylinder_upright':
            chosen.append(next(c for c in rows if c['seed'] == 746))
        else:
            chosen.append(min(rows, key=lambda c:(-c['design']['effective_dimensions'], c['seed'])))
    return chosen


def refinement_design(peaks, mask, incumbent):
    """Raw probe maxima expanded only as needed to retain the known incumbent."""
    if effective_caps(incumbent, mask) != incumbent:
        raise ValueError('Incumbent has disabled POST coordinates')
    measured = continuous_initial_design(peaks, mask)
    maximum = [max(p, old) for p, old in zip(measured['maximum_caps_deg'], incumbent)]
    design = continuous_initial_design(maximum, mask)
    design['measured_peak_directional_deg'] = list(peaks)
    design['bounds_policy'] = 'max(raw_fixed_pre_post30_peak,old_post_cap); cap30; no rounding'
    if incumbent not in design['initial_caps_deg']:
        design['initial_caps_deg'].append(list(incumbent))
    design['unique_initial_count'] = len(design['initial_caps_deg'])
    design['initial_order'] += '; incumbent if not already present'
    return design


def model_row(row):
    return dict(row, actual_pre_caps_deg=list(row['pre_caps_deg']),
        pre_caps_deg=list(row['post_caps_deg']), model_coordinate_stage='postgrasp')


def physical_row(row):
    answer = dict(row, pre_caps_deg=list(row['actual_pre_caps_deg']))
    answer.pop('actual_pre_caps_deg', None)
    return answer


def prepare(source, output):
    source, output = source.resolve(), output.resolve()
    old, done = read(source/'manifest.json'), read(source/'completion.json')
    if (not done['complete'] or done['cases'] != 60 or
        done['manifest_sha256'] != sha(source/'manifest.json') or
        done['summary_sha256'] != sha(source/'summary.json') or
        old['backend_code_sha256'] != code_fingerprint() or
        any(sha(p) != h for p,h in old['code_sha256'].items())):
        raise ValueError('Changed or incomplete source experiment/backend')
    reports = {r['case']:r for r in read(source/'summary.json')['cases']}
    cases = []
    for case in select_cases(old['cases']):
        report = reports[case['case']]
        arm, baseline = best_known_joint(report)
        for result in report['arms'].values():
            if sha(result['search_path']) != result['search_sha256']:
                raise ValueError('Changed historical search')
        if (sha(baseline['raw_trial_path']) != baseline['raw_trial_sha256'] or
            sha(case['scene_witness_path']) != case['scene_witness_sha256']):
            raise ValueError('Changed original raw data')
        config = stage_config(case['config'], 'postgrasp', output/'cases'/case['case']/'oracle',
            fixed_pre=baseline['pre_caps_deg'], fixed_post=baseline['post_caps_deg'],
            allow_nonzero_fixed_pre=True)
        config.pop('config_sha256'); config['config_sha256'] = digest(config)
        immutable_json(Path(config['root'])/'base_config.json', config)
        cases.append(dict(case=case['case'], task_id=case['task_id'], seed=case['seed'],
            config=config, source_baseline=baseline, source_arm=arm,
            scene_witness_path=case['scene_witness_path'], scene_witness_sha256=case['scene_witness_sha256'],
            reference_velocity_rad_s=report['reference_velocity_rad_s'],
            search_seed=stable_seed(20261014, case['case'], 'fixed_pre_post_joint')))
    manifest = dict(cases=cases, settings=dict(old['settings'], additional_budget=16),
        source=str(source), source_manifest_sha256=sha(source/'manifest.json'),
        source_summary_sha256=sha(source/'summary.json'), source_completion_sha256=sha(source/'completion.json'),
        backend_code_sha256=code_fingerprint(), code_sha256={p:sha(p) for p in CODE_PATHS},
        protocol_sha256=sha(PROTOCOL), initial_budget_separate=True, shutdown=False)
    immutable_json(output/'manifest.json', manifest)
    return manifest


def observe_post(case, caps, manifest):
    config = point_config(case['config'], caps)
    immutable_json(Path(config['root'])/'base_config.json', config)
    path = trial_file(config, caps); hit = path.exists(); start = time.monotonic()
    raw = run_trial(config, caps, retry_runtime_errors=True)
    if raw['runtime_error']:
        raise RuntimeError(raw['error'])
    payload = raw['rollout']
    witness = read(case['scene_witness_path'])['rollout']['counterfactual_result']['domain_randomization']
    if (raw['config_sha256'] != config['config_sha256'] or raw['post_caps_deg'] != caps or
        raw['pre_caps_deg'] != case['config']['fixed_pre_caps_deg'] or
        payload['counterfactual_result']['domain_randomization'] != witness or
        payload['execution_mode'] != 'kinematic' or payload['physics_steps'] != 0):
        raise ValueError('Wrong scene, fixed PRE, POST, or execution context')
    keys = ('point_key', 'pre_caps_deg', 'post_caps_deg', 'success', 'task_success',
            'reason', 'velocity_rad_s', 'trajectory_complete')
    row = solver_outcome(rich_row({k:raw[k] for k in keys}, raw), raw)
    angular = payload['rotation_release']
    release = angular['whole_episode_release_deg']
    if angular['sampling_stride'] != 1 or (release is not None) != row['trajectory_complete']:
        raise ValueError('Partial/sparse trajectory objective')
    if row['trajectory_complete'] and (not math.isfinite(release) or release < 0):
        raise ValueError('Invalid full release')
    row.update(rotation_release_deg=release, stage_rotation_release=angular['subtasks'],
        actual_post_peak_deg=payload['release_statistics']['postgrasp']['peak_directional_deg'],
        post_samples=payload['release_statistics']['postgrasp']['samples'],
        raw_trial_path=str(path.resolve()), raw_trial_sha256=sha(path),
        point_config_sha256=config['config_sha256'])
    row = add_joint_score(row, case['reference_velocity_rad_s'], manifest['settings']['release_weight'])
    return row, dict(feedback_seconds=time.monotonic()-start, cache_hit=hit)


def audit(case, state, design, manifest):
    rows = state['observations']; n0 = len(design['initial_caps_deg'])
    expected = n0 + (16 if design['effective_dimensions'] else 0)
    if len(rows) != expected or [r['post_caps_deg'] for r in rows[:n0]] != design['initial_caps_deg']:
        raise ValueError('Wrong initial order/adaptive budget')
    for row in rows:
        if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
            raise ValueError('Changed search raw')
        raw = read(row['raw_trial_path'])
        if (row['actual_pre_caps_deg'] != case['config']['fixed_pre_caps_deg'] or
            raw['pre_caps_deg'] != row['actual_pre_caps_deg'] or
            row['pre_caps_deg'] != row['post_caps_deg'] or raw['post_caps_deg'] != row['post_caps_deg'] or
            raw['success'] != row['success'] or
            any(not 0 <= v <= u <= 30 for v,u in zip(row['post_caps_deg'], design['maximum_caps_deg']))):
            raise ValueError('Wrong physical/model coordinates or feasibility')
        if row['success'] and (not row['trajectory_complete'] or row['minimum_clearance_m'] < .005):
            raise ValueError('Unsafe incumbent')
        scored = add_joint_score(row, case['reference_velocity_rad_s'], manifest['settings']['release_weight'])
        if any(scored[k] != row[k] for k in ('joint_score','observed_joint_score')):
            raise ValueError('Changed J scale')
    for diagnostic in state['diagnostics']:
        prefix = rows[:diagnostic['after_queries']]
        if (set(diagnostic['objective_indices']) != {r['index'] for r in prefix if r['success'] or full_table_failure(r)} or
            set(diagnostic['clearance_indices']) != {r['index'] for r in prefix if r['trajectory_complete']} or
            set(diagnostic['solver_indices']) != {r['index'] for r in prefix if r['solver_pass'] is not None} or
            diagnostic['qualified_incumbent'] != min((r['joint_score'] for r in prefix if r['success']), default=None)):
            raise ValueError('Invalid GP training data or EI incumbent')


def run_case(job):
    case, manifest = job; settings = manifest['settings']; root = Path(case['config']['root']).parent
    identity = digest(dict(case=case, settings=settings, code=manifest['code_sha256']))
    if (code_fingerprint() != manifest['backend_code_sha256'] or
        any(sha(p) != h for p,h in manifest['code_sha256'].items())):
        raise ValueError('Changed running code')
    if (root/'report.json').exists():
        saved = read(root/'report.json')
        if saved['configuration_sha256'] != identity:
            raise ValueError('Changed completed case')
        audit(case, unpack(read(root/'search.json')['state']), saved['design'], manifest)
        return saved
    baseline, _ = observe_post(case, case['source_baseline']['post_caps_deg'], manifest)
    for key in ('success', 'trajectory_complete', 'velocity_rad_s', 'rotation_release_deg',
                'minimum_clearance_m', 'joint_score'):
        if baseline[key] != case['source_baseline'][key]:
            raise ValueError(f'Fresh baseline differs: {key}')
    probe, _ = observe_post(case, effective_caps([30.]*6, case['config']['post_mask']), manifest)
    design = refinement_design(probe['actual_post_peak_deg'], case['config']['post_mask'], baseline['post_caps_deg'])
    design.update(probe_success=probe['success'], probe_reason=probe['reason'],
        probe_complete=probe['trajectory_complete'], probe_post_samples=probe['post_samples'])
    immutable_json(root/'design.json', design)
    path = root/'search.json'; state = None; timings = []
    if path.exists():
        saved = read(path)
        if saved['configuration_sha256'] != identity or saved['design_sha256'] != digest(design):
            raise ValueError('Changed search checkpoint')
        state, timings = unpack(saved['state']), saved['query_timings']
    search = ContinuousJointT1Search(design['maximum_caps_deg'], case['search_seed'],
        initial_caps=design['initial_caps_deg'], state=state, cache=Path(settings['cache']),
        burnin=settings['burnin'], mcmc_iters=settings['mcmc_iters'],
        sobol_points=settings['sobol_points'], restarts=settings['restarts'],
        optimizer_maxiter=settings['optimizer_maxiter'], duplicate_tolerance=settings['duplicate_tolerance'],
        velocity_reference_rad_s=case['reference_velocity_rad_s'], release_weight=settings['release_weight'])
    n0 = len(design['initial_caps_deg']); extra = 16 if design['effective_dimensions'] else 0
    while len(search.state['observations']) < n0+extra:
        caps = search.ask(); row, timing = observe_post(case, caps, manifest)
        adapted = model_row(row); search.tell_outcome(caps, adapted)
        search.state['observations'][-1].update({k:v for k,v in adapted.items() if k != 'index'})
        timings.append(dict(query=len(search.state['observations']), **search.last_timing, **timing))
        write_json(path, dict(configuration_sha256=identity, design_sha256=digest(design),
            state=pack(search.state), query_timings=timings))
        if len(timings) > n0 and (len(timings)-n0)%4 == 0:
            print(dict(case=case['case'], adaptive=len(timings)-n0), flush=True)
    audit(case, search.state, design, manifest)
    curves = []
    for budget in (0,4,8,12,16):
        candidates = [r for r in search.state['observations'][:n0+budget] if r['success']]
        best = physical_row(min(candidates, key=lambda r:(r['joint_score'],r['rotation_release_deg'],r['index'])))
        curves.append(dict(extra_budget=min(budget,extra), best=best,
            J_improvement_pct=100*(1-best['joint_score']/baseline['joint_score']),
            velocity_improvement_pct=100*(1-best['velocity_rad_s']/baseline['velocity_rad_s'])))
    report = dict(case=case['case'], task_id=case['task_id'], seed=case['seed'],
        configuration_sha256=identity, complete=True, baseline=baseline, probe=probe, design=design,
        reference_velocity_rad_s=case['reference_velocity_rad_s'], curves=curves, best_after=curves[-1]['best'],
        initial_queries=n0, adaptive_queries=extra, failed_queries=sum(not r['success'] for r in search.state['observations']),
        search_sha256=sha(path), fit_seconds=sum(t['fit_seconds'] for t in timings),
        acquisition_seconds=sum(t['acquisition_seconds'] for t in timings))
    write_json(root/'report.json', report)
    print(dict(case=case['case'], complete=True, J_gain=curves[-1]['J_improvement_pct']), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    if args.workers < 1: parser.error('Positive workers required')
    os.environ.update(_THREAD_ENV)
    output = args.output.resolve(); manifest = prepare(args.source, output)
    if args.prepare_only: return
    if (output/'completion.json').exists():
        done = read(output/'completion.json')
        if done['manifest_sha256'] != sha(output/'manifest.json') or done['summary_sha256'] != sha(output/'summary.json'):
            raise ValueError('Changed completed summary')
        for case in manifest['cases']: run_case((case, manifest))
        print(dict(complete=True, resumed_without_new_replays=True), flush=True); return
    started = time.monotonic(); reports = []; errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case,(case,manifest)):case for case in manifest['cases']}
        for future in as_completed(futures):
            try: reports.append(future.result())
            except Exception as error:
                errors.append(dict(case=futures[future]['case'], error=f'{type(error).__name__}: {error}'))
                write_json(output/'errors.json', errors)
    reports.sort(key=lambda r:r['case']); complete = len(reports)==len(manifest['cases']) and not errors
    summary = dict(complete=complete, cases=reports, errors=errors, elapsed_seconds=time.monotonic()-started)
    write_json(output/'summary.json', summary)
    if not complete: raise RuntimeError(f'Incomplete test: {errors}')
    write_json(output/'completion.json', dict(complete=True, cases=len(reports),
        manifest_sha256=sha(output/'manifest.json'), summary_sha256=sha(output/'summary.json'), shutdown=False))
    print(dict(complete=True, cases=len(reports), elapsed_seconds=summary['elapsed_seconds']), flush=True)


if __name__ == '__main__': main()
