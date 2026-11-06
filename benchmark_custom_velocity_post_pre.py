"""Continuous speed-only T1, POST first then PRE, on one saved layout.

This is an experiment scheduler only: every evaluation uses the existing
run_trial -> run_counterfactual_trial execution chain. No new rollout loop.
"""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import discover, write_json
from benchmark_continuous_t1_60 import point_config
from benchmark_custom_layout_pre_grid import DIRECTIONS, run_trial
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import environment_manifest, pack, stable_seed, unpack
from benchmark_post_then_pre_clearance import best_observation, immutable_json, trial_file
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_clearance_compare import rich_row
from benchmark_stage_joint_search import digest, read, sha
from benchmark_stage_tolerance_corners import stage_config
from benchmark_three_model_cbo import solver_outcome
from continuous_t1_search import CONTINUOUS_CACHE, ContinuousT1Search
from continuous_tolerance_design import continuous_initial_design
from tasktol.simulation.layouts import CUSTOM_LAYOUT_ROOT
from tasktol.tolerance.labeling import label_from_observation


def physical_caps(config, caps):
    if config['search_stage'] == 'postgrasp':
        return list(config['fixed_pre_caps_deg']), list(caps)
    return list(caps), list(config['fixed_post_caps_deg'])


def observe_stage(base, caps):
    config = point_config(base, caps)
    immutable_json(Path(config['root'])/'base_config.json', config)
    raw = run_trial(config, caps, retry_runtime_errors=True)
    if raw['runtime_error']:
        raise RuntimeError(raw['error'])
    pre, post = physical_caps(base, caps)
    if (raw['pre_caps_deg'], raw['post_caps_deg']) != (pre, post):
        raise ValueError('Backend did not evaluate the requested stage boxes')
    keys = ('point_key', 'pre_caps_deg', 'post_caps_deg', 'success', 'task_success',
            'reason', 'velocity_rad_s', 'trajectory_complete')
    row = solver_outcome(rich_row({k:raw[k] for k in keys}, raw), raw)
    path = trial_file(config, caps)
    row.update(raw_trial_path=str(path.resolve()), raw_trial_sha256=sha(path))
    return row, raw


def attach_observation(model_row, physical_row, config, caps, raw):
    """Keep legacy GP coordinate field distinct from actual PRE/POST boxes.

    ContinuousT1Search internally calls any searched coordinate pre_caps_deg.
    Retain that field for deterministic resume; explicitly store physical boxes.
    """
    if model_row['pre_caps_deg'] != list(caps):
        raise ValueError('Model coordinate differs from the evaluated coordinate')
    model_row.update({k:v for k,v in physical_row.items()
                      if k not in ('index', 'pre_caps_deg', 'post_caps_deg')})
    model_row.update(search_stage=config['search_stage'], search_caps_deg=list(caps),
        actual_pre_caps_deg=list(physical_row['pre_caps_deg']),
        actual_post_caps_deg=list(physical_row['post_caps_deg']),
        metrics=raw['rollout']['standard_metrics'],
        actual_release=raw['rollout']['release_statistics'])


def exported(row):
    if row is None:
        return None
    result = dict(row)
    result['pre_caps_deg'] = result.pop('actual_pre_caps_deg')
    result['post_caps_deg'] = result.pop('actual_post_caps_deg')
    return result


def run_stage(config, settings, provenance):
    root = Path(config['root'])
    design = continuous_initial_design([30.]*6, config['stage_mask'])
    design['bounds_policy'] = 'full_declared30_continuous_no_rounding'
    immutable_json(root/'initial_design.json', design)
    identity = dict(config_sha256=config['config_sha256'], design=design,
                    settings=settings, provenance=provenance)
    target = root/'search.json'
    state, timings = None, []
    if target.exists():
        saved = read(target)
        if saved['configuration_sha256'] != digest(identity):
            raise ValueError('Changed stage checkpoint configuration')
        state, timings = unpack(saved['state']), saved['query_timings']
        for row in state['observations']:
            if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
                raise ValueError('Changed historical trial')
            if (row['actual_pre_caps_deg'], row['actual_post_caps_deg']) != physical_caps(
                    config, row['search_caps_deg']):
                raise ValueError('Changed fixed stage box in checkpoint')
    seed = stable_seed(settings['master_seed'], config['case_id'], config['search_stage'], 0)
    search = ContinuousT1Search(design['maximum_caps_deg'], seed,
        initial_caps=design['initial_caps_deg'], state=state, cache=CONTINUOUS_CACHE,
        burnin=settings['burnin'], mcmc_iters=settings['mcmc_iters'],
        sobol_points=settings['sobol_points'], restarts=settings['restarts'],
        optimizer_maxiter=settings['optimizer_maxiter'])
    n0 = len(design['initial_caps_deg'])
    budget = n0 + (settings['additional_budget'] if any(design['maximum_caps_deg']) else 0)
    witness = None
    if state and state['observations']:
        raw = read(state['observations'][0]['raw_trial_path'])
        witness = raw['rollout']['counterfactual_result']['domain_randomization']
    while len(search.state['observations']) < budget:
        started = time.monotonic()
        caps = search.ask()
        row, raw = observe_stage(config, caps)
        scene = raw['rollout']['counterfactual_result']['domain_randomization']
        if witness is None:
            witness = scene
        if scene != witness:
            raise ValueError('Scene or nominal branch changed between candidates')
        search.tell_outcome(caps, row)
        attach_observation(search.state['observations'][-1], row, config, caps, raw)
        timings.append(dict(query=len(search.state['observations']),
                            seconds=time.monotonic()-started, **search.last_timing))
        write_json(target, dict(configuration=identity, configuration_sha256=digest(identity),
            state=pack(search.state), query_timings=timings,
            coordinate_note='state.pre_caps_deg is legacy GP search coordinate; '
                            'actual_pre_caps_deg/actual_post_caps_deg are physical boxes'))
        best = best_observation(search.state['observations'])
        print(dict(stage=config['search_stage'], query=len(timings), total=budget,
            success=row['success'], reason=row['reason'], caps=caps,
            velocity=row['velocity_rad_s'], sigma_min=raw['rollout']['standard_metrics']['sigma_min'],
            best_velocity=None if best is None else best['velocity_rad_s']), flush=True)
    rows = search.state['observations']
    result = dict(stage=config['search_stage'], complete=True, initial_queries=n0,
        adaptive_queries=len(rows)-n0, queries=len(rows), search_seed=seed,
        best=exported(best_observation(rows)),
        zero=exported(rows[0]), full30=exported(rows[1] if len(rows)>1 else rows[0]),
        points=[exported(row) for row in rows],
        failure_reasons=dict(Counter(row['reason'] for row in rows if not row['success'])),
        search_path=str(target.resolve()), search_sha256=sha(target))
    result['tolerance_annotation'] = (
        None if result['best'] is None else label_from_observation(result['best']))
    write_json(root/'selection.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', default='geometry_region_cylinder_lying')
    parser.add_argument('--layout', default='layout_01')
    parser.add_argument('--output', type=Path,
        default=Path('analysis_results/custom_lying01_velocity_post_pre_20261015'))
    parser.add_argument('--additional-budget', type=int, default=16)
    args = parser.parse_args(argv)
    if args.additional_budget < 0:
        parser.error('additional budget must be nonnegative')
    os.environ.update(_THREAD_ENV)
    cases = [c for c in discover(CUSTOM_LAYOUT_ROOT)
             if c['task_id']==args.task and c['layout_name']==args.layout]
    if len(cases) != 1:
        raise ValueError('Expected one exact custom layout')
    case = cases[0]
    historical = Path('analysis_results/custom_layout_pre_grid_5deg_20261007')/args.task/args.layout/'grid_config.json'
    old = read(historical)
    if old['case']['layout_sha256'] != case['layout_sha256']:
        raise ValueError('Current layout differs from the mask provenance')
    output = args.output.resolve()
    snapshot = output/'layout.json'
    immutable_json(snapshot, read(case['source_path']))
    settings = dict(additional_budget=args.additional_budget, master_seed=20261012,
                    burnin=100, mcmc_iters=10, sobol_points=1024, restarts=8,
                    optimizer_maxiter=100)
    provenance = dict(backend=code_fingerprint(), script=sha(__file__),
        t1=sha('continuous_t1_search.py'), oracle=sha('benchmark_custom_layout_pre_grid.py'),
        historical_masks_path=str(historical.resolve()), historical_masks_sha256=sha(historical),
        author=environment_manifest(CONTINUOUS_CACHE))
    base = dict(case=case, case_id=f'{args.task}/{args.layout}', snapshot=str(snapshot),
        snapshot_sha256=sha(snapshot), pre_mask=old['pre_mask'], post_mask=old['post_mask'],
        clearance_m=.005, record_robot_table_clearance=True,
        constraint_only_clearance_recording=True, kinematic_continue_after_table_contact=True,
        execution_mode='kinematic', semantic_subtask_index=0, semantic_subtask_count=1,
        environment_seed=case['seed'], environment_randomization_probability=0.,
        direction_order=list(DIRECTIONS), frame_mode='realtime_nominal',
        objective='squared_delta_q_only; EMA release=0', preset_horizon=1,
        ipopt_max_iterations=20, ipopt_max_cpu_time_s=1e6, code_sha256=provenance['backend'])
    manifest = dict(case=case, settings=settings, provenance=provenance, base=base,
        method='T1_velocity_only', stage_order=['postgrasp','pregrasp'],
        bounds='full task-declared signed directions 0..30 continuously',
        constraints='complete kinematic admissibility and minimum table clearance >=5mm',
        sigma_policy='record only; no penalty/constraint', shutdown=False)
    immutable_json(output/'manifest.json', manifest)
    start = time.monotonic()
    post = stage_config(base, 'postgrasp', output/'post')
    post['config_sha256'] = digest(post)
    immutable_json(Path(post['root'])/'base_config.json', post)
    pr = run_stage(post, settings, provenance)
    result = dict(case=case, method='T1_velocity_only', post=pr, pre=None)
    if pr['best'] is not None:
        pre = stage_config(base, 'pregrasp', output/'pre', fixed_post=pr['best']['post_caps_deg'])
        pre['config_sha256'] = digest(pre)
        immutable_json(Path(pre['root'])/'base_config.json', pre)
        result['pre'] = run_stage(pre, settings, provenance)
        result['status'] = 'selected' if result['pre']['best'] is not None else 'no_feasible_pre'
    else:
        result['status'] = 'no_feasible_post'
    result.update(complete=True, elapsed_seconds=time.monotonic()-start,
                  manifest_sha256=sha(output/'manifest.json'))
    # Both stage labels come from the final PRE-best full rollout. The original
    # POST upper bounds used during PRE search remain unchanged above.
    result['tolerance_annotation'] = (
        result['pre']['tolerance_annotation'] if result['pre'] is not None else None)
    write_json(output/'result.json', result)
    print(dict(complete=True, status=result['status'], elapsed_seconds=result['elapsed_seconds'],
               result=str(output/'result.json')), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
