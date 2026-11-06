"""Measure passive release-coordinate drift using the maintained preset backend.

The physical spatial residual D is frozen. Only the nominal reference and its
real-time tolerance chart advance. No optimizer correction is counted as drift.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import json
import multiprocessing
from pathlib import Path

import numpy as np

from benchmark_geometry_metric_diagnostics import _run_condition
from tasktol.data.task_sets import training_tasks
from tasktol.geometry import (
    fixed_xyz_rotation_matrix,
    rotation_from_tolerance_coordinates,
    rotation_matrix,
    rotation_vector,
)
from tasktol.tolerance.frame import box_tolerance_frame, HEADING_CODE_EPSILON
from tasktol.tolerance.release_state import RotationReleaseState


def passive_transport(nominal0, nominal1, release_rad):
    """Use production release-state transport, without solving/committing anew."""
    frame0, frame1 = map(box_tolerance_frame, (nominal0, nominal1))
    state = RotationReleaseState()
    state.begin_stage("diagnostic", optimized_rotation=nominal0,
                      nominal_rotation=nominal0)
    mask, limits = np.ones(3, dtype=bool), np.full(3, np.pi)
    first = state.prepare_cycle(nominal0, frame0, mask, -limits, limits)
    accepted = rotation_from_tolerance_coordinates(nominal0, frame0, release_rad)
    state.commit(accepted, first)
    second = state.prepare_cycle(nominal1, frame1, mask, -limits, limits)
    return second.stage_relative_coordinates(second.carried_rotation), (
        second.carried_rotation @ second.stage_reference_rotation().T
    )


def acute_vertical_angle_deg(rotations):
    """Closing-axis line angle: Y and -Y have the same angle to vertical."""
    return np.degrees(np.arctan2(
        np.linalg.norm(rotations[..., :2, 1], axis=-1),
        np.abs(rotations[..., 2, 1]),
    ))


def reexpress(releases, yaw_delta_rad):
    """Vectorized production fixed-XYZ chart convention under frame yaw."""
    sx, sy, sz = np.sin(releases).T
    cx, cy, cz = np.cos(releases).T
    matrices = np.array((
        (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
        (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
        (-sy, cy * sx, cy * cx),
    )).transpose(2, 0, 1)
    q = rotation_matrix(np.array((0., 0., -yaw_delta_rad)))
    changed = q @ matrices @ q.T
    horizontal = np.hypot(changed[:, 0, 0], changed[:, 1, 0])
    result = np.column_stack((
        np.arctan2(changed[:, 2, 1], changed[:, 2, 2]),
        np.arctan2(-changed[:, 2, 0], horizontal),
        np.arctan2(changed[:, 1, 0], changed[:, 0, 0]),
    ))
    # Match geometry.fixed_xyz_rotation_angles at its deterministic gimbal branch.
    singular = horizontal <= 1.e-10
    result[singular, 2] = 0.
    sign = np.where(changed[:, 2, 0] < 0., 1., -1.)
    result[singular, 0] = np.arctan2(
        sign[singular] * changed[singular, 0, 1], changed[singular, 0, 2],
    )
    return result


def release_grid(mask, limit_deg=30., points=9):
    return np.radians(np.array(list(itertools.product(*[
        np.linspace(-limit_deg, limit_deg, points) if active else [0.]
        for active in mask
    ]))))


def delta_deg(new, old):
    """Signed shortest coordinate difference; raw branch jumps saved separately."""
    return np.degrees((new - old + np.pi) % (2. * np.pi) - np.pi)


def frame_yaw_delta(frame0, frame1):
    q = frame0.T @ frame1
    return float(np.arctan2(q[1, 0], q[0, 0]))


def endpoint_heading_bound_deg(theta_deg, step_deg):
    """Sharp bound when BOTH endpoints stay >=theta from the vertical line.

    The bound is 180 when opposite horizontal headings can fit inside the
    nominal step budget; these pairs can pass closer to vertical in between.
    """
    if theta_deg <= 0.:
        return 180.
    return float(np.degrees(2. * np.arcsin(min(
        1., np.sin(np.radians(step_deg) / 2.) / np.sin(np.radians(theta_deg)),
    ))))


def coordinate_drift_bound_deg(heading_delta_deg, limit_deg=30.):
    """Conservative continuous bound, separate from the finite grid maximum.

    For |roll|,|pitch|<=b, conjugation by world yaw keeps Ezz>=cos(b)^2.
    Hence cos(pitch')>=cos(b)^2 and ||omega||<=sqrt(2)*sin(b) per unit
    chart yaw. Every fixed-XYZ inverse-rate row has norm <=sec(pitch').
    The cube used here stays off both the gimbal and angle-wrap branches.
    """
    if not 0. <= limit_deg <= 30.:
        raise ValueError('This branch-safe bound is restricted to 0..30 degrees')
    b = np.radians(limit_deg)
    return float(np.sqrt(2.) * np.sin(b) / np.cos(b)**2 * abs(heading_delta_deg))


def witness_nominals(theta_deg, heading_delta_deg):
    """Endpoint rotations achieving the heading change with minimal SO(3) motion."""
    theta, heading = np.radians((theta_deg, heading_delta_deg))
    y0 = np.array((np.sin(theta), 0., np.cos(theta)))
    y1 = np.array((np.sin(theta) * np.cos(heading),
                   np.sin(theta) * np.sin(heading), np.cos(theta)))
    x0 = np.array((0., -1., 0.))
    r0 = np.column_stack((x0, y0, np.cross(x0, y0)))
    cross = np.cross(y0, y1)
    sine = np.linalg.norm(cross)
    angle = np.arctan2(sine, np.clip(y0 @ y1, -1., 1.))
    if sine < 1.e-14:
        # Only the antipodal horizontal endpoint needs a pi rotation here.
        axis = np.array((0., 0., 1.)) if angle > 1. else np.zeros(3)
    else:
        axis = cross / sine
    return r0, rotation_matrix(axis * angle) @ r0


def _save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _episode(task_index, seed, root):
    scene, task = training_tasks()[task_index]
    output = Path(root) / task.task_id / f"seed_{seed:02d}"
    cache = output / "trace.npz"
    if cache.exists():
        return str(cache)

    def capture(frames):
        np.savez_compressed(cache,
            nominal=np.array([rotation_matrix(np.array(f['vla_nominal_target_pose'][
                'rotation_vector_base_rad'])) for f in frames]),
            release=np.array([f['tolerance']['optimizer_release_error_rad'] for f in frames]),
            mask=np.array([f['tolerance']['ranged_axes'] for f in frames], dtype=bool),
            phase=np.array([f['phase'] for f in frames]),
            subtask=np.array([f['subtask_index'] for f in frames]),
            publishable=np.array([f['optimizer']['publishable'] for f in frames]),
        )

    summary = _run_condition(
        scene.scene_id, scene.runtime_scene, task.task_id, task.runtime_task,
        task.instructions[0], seed, "release_30deg", output,
        objective_profile="delta_q_conditioning", objective_motion_weight=1.,
        objective_sigma_min_weight=0., objective_ema_release_loss_weight=10.,
        record_media=False, environment_randomization=False, preset_speed_scale=1.,
        tolerance_frame_mode="realtime_nominal", trajectory_observer=capture,
    )
    _save_json(output / 'episode.json', summary)
    return str(cache)


def analyze_trace(path):
    data = np.load(path)
    nominal = data['nominal']
    frames = np.array([box_tolerance_frame(r) for r in nominal])
    angles = acute_vertical_angle_deg(nominal)
    tolerant = np.isin(data['phase'], ['pregrasp', 'postgrasp'])
    minimum = int(np.argmin(angles))
    valid_indices = np.flatnonzero(tolerant)
    result = {
        'task': Path(path).parent.parent.name, 'seed': Path(path).parent.name,
        'frames': len(nominal), 'minimum_closing_vertical_angle_deg': float(angles[minimum]),
        'minimum_angle_frame': minimum, 'minimum_angle_phase': str(data['phase'][minimum]),
        'minimum_tolerant_angle_deg': float(np.min(angles[tolerant])) if valid_indices.size else None,
        'lags': {},
    }
    grids = {}
    for lag in (1, 2):
        measurements = []
        for i in range(len(nominal) - lag):
            j = i + lag
            # Skip stage/subtask changes, where release is intentionally rebased.
            if (not np.all(tolerant[i:j+1])
                    or np.any(data['phase'][i:j+1] != data['phase'][i])
                    or np.any(data['subtask'][i:j+1] != data['subtask'][i])
                    or not data['publishable'][i]):
                continue
            yaw = frame_yaw_delta(frames[i], frames[j])
            old = data['release'][i]
            new = reexpress(old[None, :], yaw)[0]
            mask = tuple(data['mask'][i].tolist())
            if mask not in grids:
                grids[mask] = release_grid(mask)
            grid = grids[mask]
            changed = reexpress(grid, yaw)
            difference = delta_deg(changed, grid)
            index, axis = np.unravel_index(np.argmax(np.abs(difference)), difference.shape)
            measurements.append({
                'i': i, 'j': j, 'phase': str(data['phase'][i]),
                'angle_min_deg': float(np.min(angles[i:j+1])),
                'nominal_step_deg': float(np.degrees(np.linalg.norm(rotation_vector(nominal[j] @ nominal[i].T)))),
                'frame_step_deg': abs(float(np.degrees(yaw))),
                'continuous_cube_drift_bound_deg': coordinate_drift_bound_deg(np.degrees(yaw)),
                'actual_max_axis_change_deg': float(np.max(np.abs(delta_deg(new, old)))),
                'actual_max_magnitude_change_deg': float(np.degrees(np.max(np.abs(np.abs(new) - np.abs(old))))),
                'actual_before_deg': np.degrees(old).tolist(), 'actual_after_deg': np.degrees(new).tolist(),
                'grid_max_axis_change_deg': float(abs(difference[index, axis])),
                'grid_max_magnitude_change_deg': float(np.degrees(np.max(np.abs(np.abs(changed) - np.abs(grid))))),
                'grid_specific_axis_leak_deg': float(np.degrees(np.max(np.abs(changed[:, ~np.array(mask)])))) if not all(mask) else 0.,
                'grid_axis': int(axis), 'grid_before_deg': np.degrees(grid[index]).tolist(),
                'grid_after_deg': np.degrees(changed[index]).tolist(), 'mask': list(mask),
            })
        if not measurements:
            result['lags'][str(lag)] = {'pairs': 0}
            continue
        result['lags'][str(lag)] = {
            'pairs': len(measurements),
            'max_frame': max(measurements, key=lambda v: v['frame_step_deg']),
            'max_actual': max(measurements, key=lambda v: v['actual_max_axis_change_deg']),
            'max_grid': max(measurements, key=lambda v: v['grid_max_axis_change_deg']),
            'max_grid_magnitude': max(measurements, key=lambda v: v['grid_max_magnitude_change_deg']),
            'max_specific_leak': max(measurements, key=lambda v: v['grid_specific_axis_leak_deg']),
            'actual_p95_deg': float(np.percentile([v['actual_max_axis_change_deg'] for v in measurements], 95)),
        }
    return result


def controlled_sweep(extra_angles=()):
    """Geometric counterfactuals, not a second simulated rollout implementation."""
    grid = release_grid((True, True, True))
    records = []
    for theta in sorted(set((90., 60., 45., 30., 15., 10., 5., 2., 1., .1, .001, *extra_angles)), reverse=True):
        for step in (.1, .5, 1., 2., 4.5, 9.):
            bound = endpoint_heading_bound_deg(theta, step)
            # Search chart changes throughout the permitted yaw interval, not
            # only its endpoint: the largest coordinate change need not be there.
            best = None
            magnitude_best = None
            for heading in np.linspace(-bound, bound, 181):
                changed = reexpress(grid, np.radians(heading))
                differences = delta_deg(changed, grid)
                index, axis = np.unravel_index(np.argmax(np.abs(differences)), differences.shape)
                value = float(abs(differences[index, axis]))
                magnitude_differences = np.degrees(np.abs(np.abs(changed) - np.abs(grid)))
                mi, ma = np.unravel_index(np.argmax(magnitude_differences), magnitude_differences.shape)
                if magnitude_best is None or magnitude_differences[mi, ma] > magnitude_best['max_axis_magnitude_change_deg']:
                    magnitude_best = {
                        'max_axis_magnitude_change_deg': float(magnitude_differences[mi, ma]),
                        'heading_step_deg': float(heading),
                        'release_before_deg': np.degrees(grid[mi]).tolist(),
                        'release_after_deg': np.degrees(changed[mi]).tolist(),
                    }
                if best is None or value > best['max_axis_change_deg']:
                    best = {
                        'max_axis_change_deg': value, 'axis': int(axis),
                        'heading_step_deg': float(heading),
                        'release_before_deg': np.degrees(grid[index]).tolist(),
                        'release_after_deg': np.degrees(changed[index]).tolist(),
                    }
            r0, r1 = witness_nominals(theta, best['heading_step_deg'])
            production, residual = passive_transport(r0, r1, np.radians(best['release_before_deg']))
            old_residual = box_tolerance_frame(r0) @ fixed_xyz_rotation_matrix(
                np.radians(best['release_before_deg'])) @ box_tolerance_frame(r0).T
            np.testing.assert_allclose(residual, old_residual, atol=1.e-10)
            np.testing.assert_allclose(np.degrees(production), best['release_after_deg'], atol=1.e-7)
            records.append({
                'endpoint_angle_deg': theta, 'nominal_step_budget_deg': step,
                'heading_bound_deg': bound,
                'continuous_cube_drift_bound_deg': coordinate_drift_bound_deg(bound),
                'witness_nominal_step_deg': float(np.degrees(np.linalg.norm(rotation_vector(r1 @ r0.T)))),
                **best,
                'magnitude_witness': magnitude_best,
            })
    # Exercise the actual fallback switch at its implementation threshold.
    near0, _ = witness_nominals(1.e-8, 0.)
    far0, _ = witness_nominals(1.e-5, 0.)
    fallback = {
        'heading_projection_threshold': HEADING_CODE_EPSILON,
        'nominal_step_deg': float(np.degrees(np.linalg.norm(rotation_vector(far0 @ near0.T)))),
        'frame_step_deg': abs(float(np.degrees(frame_yaw_delta(box_tolerance_frame(near0), box_tolerance_frame(far0))))),
    }
    return records, fallback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('analysis_results/passive_frame_drift_20261023'))
    parser.add_argument('--seeds', type=int, default=1)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--task-id', action='append')
    parser.add_argument('--analyze-only', action='store_true')
    args = parser.parse_args()
    if args.seeds < 1 or args.workers < 1:
        parser.error('seeds and workers must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected = [(i, seed) for i, (_, task) in enumerate(training_tasks())
                if args.task_id is None or task.task_id in args.task_id
                for seed in range(args.seeds)]
    if not selected:
        parser.error('No matching training tasks')
    errors = []
    if not args.analyze_only:
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = {pool.submit(_episode, i, seed, str(args.output_dir)): (i, seed)
                       for i, seed in selected}
            for future in as_completed(futures):
                i, seed = futures[future]
                task_id = training_tasks()[i][1].task_id
                try:
                    future.result()
                    print(f'{task_id} seed={seed}: captured', flush=True)
                except Exception as error:
                    errors.append({'task': task_id, 'seed': seed, 'error': f'{type(error).__name__}: {error}'})
                    print(errors[-1], flush=True)
        _save_json(args.output_dir / 'errors.json', errors)
    else:
        errors_path = args.output_dir / 'errors.json'
        if errors_path.exists():
            errors = json.loads(errors_path.read_text())
    episodes = []
    for i, seed in selected:
        task_id = training_tasks()[i][1].task_id
        path = args.output_dir / task_id / f'seed_{seed:02d}' / 'trace.npz'
        if path.exists():
            episodes.append(analyze_trace(path))
    _save_json(args.output_dir / 'episodes.json', episodes)
    print(f'Analyzed {len(episodes)} episodes; controlled sweep starting', flush=True)
    sweep, fallback = controlled_sweep(
        [min(e['minimum_closing_vertical_angle_deg'] for e in episodes)] if episodes else (),
    )
    summary = {}
    for lag in ('1', '2'):
        present = [e for e in episodes if e['lags'][lag]['pairs']]
        summary[lag] = {'pairs': sum(e['lags'][lag]['pairs'] for e in present)}
        for key, field in [('max_frame', 'frame_step_deg'), ('max_actual', 'actual_max_axis_change_deg'),
                           ('max_grid', 'grid_max_axis_change_deg'),
                           ('max_grid_magnitude', 'grid_max_magnitude_change_deg'),
                           ('max_specific_leak', 'grid_specific_axis_leak_deg')]:
            if present:
                episode = max(present, key=lambda e: e['lags'][lag][key][field])
                summary[lag][key] = {'task': episode['task'], 'seed': episode['seed'], **episode['lags'][lag][key]}
    payload = {
        'configuration': {'hz': 10, 'seeds': args.seeds, 'tasks_requested': len(selected) // args.seeds,
                          'residual': 'D=R_accepted @ R_reference.T held constant',
                          'release_grid': '9 points/active axis in [-30,30] degrees; finite sampled maximum',
                          'sweep': 'both nominal endpoints >=theta from vertical; 181 yaw samples, 9^3 release samples',
                          'objective_ema_release_weight': 10., 'environment_randomization': False},
        'episodes': len(episodes), 'errors': errors, 'empirical': summary,
        'minimum_angle': min(episodes, key=lambda e: e['minimum_closing_vertical_angle_deg']) if episodes else None,
        'controlled_sweep': sweep, 'fallback': fallback,
    }
    _save_json(args.output_dir / 'results.json', payload)
    print(json.dumps({'empirical': summary, 'fallback': fallback}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
