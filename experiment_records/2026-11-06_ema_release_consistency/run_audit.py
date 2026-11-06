"""Small read-only EMA audit using the existing formal physics rollout.

Run from the repository root with PYTHONPATH=. uv run python <this file>.
No alternative planner, control, physics, interpolation or evaluation loop is
implemented here. Each condition delegates to the maintained _run_condition.
"""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from benchmark_full_tolerance_success import task_config
from benchmark_geometry_metric_diagnostics import _run_condition
from tasktol.control.ipopt import IpoptSettings
from tasktol.control.task_space.objective import DEFAULT_EMA_RELEASE_LOSS_WEIGHT, ObjectiveSettings
from tasktol.geometry import rotation_matrix
from tasktol.tolerance.frame import TOLERANCE_FRAME_MODE_REALTIME_NOMINAL, box_tolerance_frame
from tasktol.tolerance.runtime import advance_reference_pose
from tasktol.tolerance.state import RotationalToleranceState


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + '\n')


def synthetic_samples():
    results = []
    for angle in (30., 60., 80., 89.):
        nominal = rotation_matrix(np.radians((angle, 0., 0.)))
        tolerance = RotationalToleranceState(frame=box_tolerance_frame(nominal))
        action = np.radians((0., 4.5, 0.))
        _, advanced = advance_reference_pose(
            np.zeros(3), nominal, np.r_[np.zeros(3), action, -1.], tolerance=tolerance, dt=.1,
        )
        current_frame = box_tolerance_frame(advanced)
        oracle = RotationalToleranceState(frame=current_frame)
        oracle.update_intent(action, .1)
        results.append(dict(nominal_rx_deg=angle,
                            sampled_action_deg=np.degrees(tolerance._instant_action[0]).tolist(),
                            current_frame_action_deg=np.degrees(current_frame.T @ action).tolist(),
                            used_ema=tolerance.nominal_action_ema.tolist(),
                            current_frame_ema=oracle.nominal_action_ema.tolist()))
    return results


def trajectory_audit(frames):
    oracle = RotationalToleranceState()
    phases = dict(pregrasp=0, grasp=1, postgrasp=2, release=3)
    previous_key = None
    maximum_difference = 0.
    maximum_tolerant_difference = 0.
    samples = []
    for frame in frames:
        key = (frame['subtask_index'], frame['phase'])
        if key != previous_key:
            oracle.reset_intent()
            previous_key = key
        oracle.active_stage = phases[frame['phase']]
        oracle.frame = np.asarray(frame['tolerance']['tolerance_frame_rotation_matrix'])
        oracle.update_intent(np.asarray(frame['action'][3:6]), .1)
        actual = np.asarray(frame['tolerance']['nominal_action_ema'])
        expected = oracle.nominal_action_ema
        difference = np.abs(actual - expected)
        mask = np.asarray(frame['tolerance']['ranged_axes'], dtype=bool)
        maximum_difference = max(maximum_difference, float(np.max(difference)))
        maximum_tolerant_difference = max(maximum_tolerant_difference, float(np.max(np.where(mask, difference, 0.))))
        samples.append(dict(index=frame['index'], phase=frame['phase'],
                            used_ema=actual.tolist(), current_frame_ema=expected.tolist(),
                            ranged_axes=mask.tolist()))
    publishable = [f for f in frames if f['optimizer']['publishable']]
    return dict(samples=len(frames),
                max_ema_difference_from_current_frame=maximum_difference,
                max_tolerant_axis_ema_difference=maximum_tolerant_difference,
                max_published_strict_rotation_residual_rad=max((f['optimizer']['strict_rotation_residual'] for f in publishable), default=None),
                max_published_constraint_violation=max((f['optimizer']['effective_constraint_violation'] for f in publishable), default=None),
                ema_frame_comparison=samples)


def main(output_root):
    output_root.mkdir(parents=True, exist_ok=True)
    sources = ('tasktol/tolerance/runtime.py', 'tasktol/tolerance/state.py',
               'tasktol/tolerance/release_state.py', 'tasktol/tolerance/projection.py',
               'tasktol/control/task_space/objective.py', 'tasktol/benchmark/environment.py',
               'tasktol/simulation/preset_runtime.py', 'tasktol/simulation/libero.py', 'uv.lock')
    write(output_root / 'manifest.json', dict(
        tasks=['adjust_rectangular_bottle', 'adjust_cylindrical_bottle'], seeds=[0],
        ema_weights=[0., DEFAULT_EMA_RELEASE_LOSS_WEIGHT], environment_randomization=False,
        frame_mode=TOLERANCE_FRAME_MODE_REALTIME_NOMINAL, control_hz=10,
        physics_backend='PresetSimulationBackend', record_media=False,
        source_sha256={name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in sources},
    ))
    write(output_root / 'synthetic_frame_samples.json', synthetic_samples())
    rows = []
    for task_id in ('adjust_rectangular_bottle', 'adjust_cylindrical_bottle'):
        task = task_config(task_id)
        for weight in (0., DEFAULT_EMA_RELEASE_LOSS_WEIGHT):
            output = output_root / 'raw' / task_id / f'ema_{weight:g}'
            started = time.monotonic()
            print(f'START {task_id} EMA={weight:g}', flush=True)
            row = dict(task_id=task_id, seed=0, ema_weight=weight)
            def observer(frames):
                write(output / 'frames.json', frames)
                write(output / 'frame_audit.json', trajectory_audit(frames))
            try:
                result = _run_condition(
                    task['scene_id'], task['runtime_scene'], task_id, task['runtime_task'],
                    task['instruction'], 0, 'release_30deg', output / 'runtime',
                    objective_settings_override=replace(ObjectiveSettings.delta_q_squared_only(), ema_release_loss_weight=weight),
                    oracle_stage_tolerance_limits_rad=(np.radians(30.), np.radians(30.)),
                    tolerance_frame_mode=TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
                    ipopt_settings=IpoptSettings(max_iterations=20, max_cpu_time_s=1e6),
                    trajectory_observer=observer, record_media=False,
                )
                write(output / 'result.json', result)
                row.update({k: result[k] for k in ('frames', 'executor_finished', 'task_success',
                    'termination_reason', 'optimizer_rejected_frames', 'ema_release_cost_sum',
                    'declared_stage_rotation_masks', 'standard_metrics')})
                audit = json.loads((output / 'frame_audit.json').read_text())
                row['frame_audit'] = {k: v for k, v in audit.items() if k != 'ema_frame_comparison'}
            except Exception as error:
                row.update(error=repr(error), traceback=traceback.format_exc())
            row['elapsed_s'] = time.monotonic() - started
            rows.append(row)
            write(output_root / 'summary.json', rows)
            print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    main(parser.parse_args().output)
