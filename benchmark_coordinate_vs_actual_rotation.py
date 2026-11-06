"""Compare carry-coordinate limits with consecutive physical FK orientations.

Geometry witnesses and isolated same-state probes of the shared IPOPT solver;
no rollout or physics loop, and no changes to the production governor.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import mujoco
import numpy as np

from tasktol.control.ipopt import IpoptIK, IpoptSettings
from tasktol.control.pose import TargetPose
from tasktol.control.task_space.objective import ObjectiveSettings
from tasktol.control.task_space.types import AxisTask, TaskKind
from tasktol.geometry import rotation_from_tolerance_coordinates, rotation_matrix, rotation_vector
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.scenes import SceneManager
from tasktol.tolerance.frame import box_tolerance_frame
from tasktol.tolerance.release_state import RotationReleaseState


def angle_deg(current, previous):
    return float(np.degrees(np.linalg.norm(rotation_vector(current @ previous.T))))


def nominal_pair():
    """Closing/vertical angle stays >45 degrees, nominal SO(3) step=4.5 deg."""
    alpha = np.radians(45.1)
    before = rotation_matrix(np.array((np.pi/2-alpha, 0., 0.))) @ np.diag((-1., 1., -1.))
    heading = 2*np.arcsin(np.sin(np.radians(4.5)/2)/np.sin(alpha))
    y0 = before[:, 1]
    y1 = np.array((np.sin(alpha)*np.sin(heading), np.sin(alpha)*np.cos(heading), np.cos(alpha)))
    axis = np.cross(y0, y1)
    increment = axis / np.linalg.norm(axis) * np.arctan2(np.linalg.norm(axis), y0@y1)
    after = rotation_matrix(increment) @ before
    path_min = min(float(np.degrees(np.arccos(abs((rotation_matrix(t*increment)@before)[2, 1]))))
                   for t in np.linspace(0., 1., 1001))
    assert path_min > 45.
    return before, after, path_min


def frozen_step(before, after, accepted, latest):
    state = RotationReleaseState()
    state.begin_stage('pre', optimized_rotation=before, nominal_rotation=before)
    initial = state.prepare_cycle(before, box_tolerance_frame(before), np.array((False, True, False)),
                                  -np.radians((0., 30., 0.)), np.radians((0., 30., 0.)))
    state.commit(accepted, initial)
    state.maximum_release_coordinate_step_rad = np.radians(4.5)
    upper = np.radians(latest)
    step = state.prepare_cycle(after, box_tolerance_frame(after), upper > 0., -upper, upper)
    # This probe intentionally uses the exact latest box: remove BOTH the
    # coordinate cap and temporary recovery envelope, keeping all pose history.
    direct = replace(step, mask=upper > 0., effective_lower_limits=-upper,
                     effective_upper_limits=upper, maximum_release_coordinate_step_rad=None)
    return step, direct


def candidate_metrics(rotation, previous, step, latest):
    e = step.stage_relative_coordinates(rotation)
    coordinates = np.degrees(e-step.effective_box_baseline_error)
    physical_vector = np.degrees(step.tolerance_frame.T @ rotation_vector(rotation@previous.T))
    upper = np.radians(latest)
    return dict(actual_so3_step_deg=angle_deg(rotation, previous),
                closing_vertical_angle_deg=float(np.degrees(np.arccos(np.clip(abs(rotation[2, 1]), 0., 1.)))),
                actual_rotation_vector_current_frame_deg=physical_vector.tolist(),
                actual_max_rotation_vector_component_deg=float(np.max(abs(physical_vector))),
                carry_coordinate_change_deg=coordinates.tolist(),
                max_carry_coordinate_change_deg=float(np.max(abs(coordinates))),
                command_xyz_deg=np.degrees(e).tolist(),
                latest_box_violation_deg=float(np.degrees(max(0., np.max(abs(e)-upper)))))


def geometric_examples():
    before, after, path_min = nominal_pair()
    previous = rotation_from_tolerance_coordinates(before, box_tolerance_frame(before), np.radians((0., 30., 0.)))
    rows = []
    for latest_y in (30., 28., 25., 20., 0.):
        latest = (0., latest_y, 0.)
        governed, direct = frozen_step(before, after, previous, latest)
        c = governed.effective_box_baseline_error
        exact = np.clip(c, direct.effective_lower_limits, direct.effective_upper_limits)
        limited = np.clip(exact, c-np.radians(4.5), c+np.radians(4.5))
        limited[~governed.governor_mask] = 0.
        row = dict(latest_y_deg=latest_y, carry_xyz_deg=np.degrees(c).tolist(), modes={})
        for mode, coords in (('direct_latest', exact), ('coordinate_governor', limited)):
            rotation = rotation_from_tolerance_coordinates(after, governed.tolerance_frame, coords)
            row['modes'][mode] = candidate_metrics(rotation, previous, governed, latest)
        rows.append(row)
    return dict(minimum_closing_vertical_angle_deg=path_min,
                nominal_step_deg=angle_deg(after, before),
                frame_step_deg=angle_deg(box_tolerance_frame(after), box_tolerance_frame(before)),
                previous_xyz_deg=[0., 30., 0.],
                previous_closing_vertical_angle_deg=float(np.degrees(np.arccos(abs(previous[2, 1])))), examples=rows)


def shared_solver_probes():
    before, after, _ = nominal_pair()
    desired_previous = rotation_from_tolerance_coordinates(before, box_tolerance_frame(before), np.radians((0., 30., 0.)))
    model = load_scene_model(SceneManager.EMPTY_SCENE, 'panda')
    handles = find_handles(model)
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    position, _ = ee_pose(data, handles)
    objective = ObjectiveSettings.delta_q_squared_conditioning_safeguard(
        motion_weight=1., conditioning_weight=0., ema_release_loss_weight=10.)
    controller = IpoptIK(model, handles, IpoptSettings(max_iterations=200, max_cpu_time_s=2.),
                         objective_settings=objective)
    q0, diagnostics = controller.solve(data, TargetPose(position, desired_previous), np.ones(6, dtype=bool))
    assert diagnostics.feasible, diagnostics.status
    # Establish an achievable common q/pose. No simulated settling or task
    # success is claimed; each fork performs just one canonical IK solve.
    data.qpos[handles.qpos_ids] = q0
    mujoco.mj_forward(model, data)
    _, previous = ee_pose(data, handles)
    rows = []
    for latest_y in (30., 28., 25., 20., 0.):
        latest = (0., latest_y, 0.)
        governed, direct = frozen_step(before, after, previous, latest)
        row = dict(latest_y_deg=latest_y, modes={})
        for mode, step in (('direct_latest', direct), ('coordinate_governor', governed)):
            probe = controller.fork()
            for axis in range(3):
                task = AxisTask(TaskKind.FLAT_RANGE, lower=float(step.effective_lower_limits[axis]),
                                upper=float(step.effective_upper_limits[axis])) if step.mask[axis] else AxisTask(TaskKind.SPECIFIC)
                probe.set_axis_task(axis+3, task)
            active = np.r_[np.ones(3, dtype=bool), ~step.mask]
            q, diag = probe.solve(data, TargetPose(position.copy(), after.copy()), active,
                                  step.tolerance_frame, rotation_release_step=step)
            candidate = probe.kinematics.evaluate(q).rotation
            row['modes'][mode] = dict(feasible=bool(diag.feasible), status=diag.status,
                q=q.tolist(), **candidate_metrics(candidate, previous, step, latest))
        rows.append(row)
    return dict(initial_q=q0.tolist(), initial_pose_error_deg=angle_deg(previous, desired_previous),
                physics_steps=0, examples=rows)


def audit_saved_trajectories(root):
    """Accepted FK target steps and measured EE steps are different metrics."""
    records = []
    paths = sorted(root.glob('tasks/**/trace.json')) + sorted(root.glob('empty/**/rollout.json'))
    for path in paths:
        frames = json.loads(path.read_text())['rollout']
        prev_command = prev_measured = None
        previous_key = None
        for frame in frames:
            command = rotation_matrix(np.array(frame['controller_target_pose']['rotation_vector_base_rad']))
            measured = rotation_matrix(np.array(frame['ee_state']['rotation_vector_base_rad']))
            record = frame['tolerance'].get('coordinate_governor')
            key = (frame['subtask_index'], frame['phase'])
            if (record is not None and prev_command is not None and previous_key == key
                    and frame['phase'] in ('pregrasp','postgrasp') and frame['optimizer']['publishable']):
                extra = float(np.degrees(np.max(abs(np.array(record['extra_coordinate_change_rad'])))))
                physical = angle_deg(command, prev_command)
                chart = np.array(frame['tolerance']['tolerance_frame_rotation_matrix'])
                vector = np.degrees(chart.T@rotation_vector(command@prev_command.T))
                mode = path.parts[-3]
                records.append(dict(trace=str(path), frame=frame['index'], mode=mode,
                    coordinate_extra_deg=extra, command_so3_step_deg=physical,
                    command_max_rotvec_component_deg=float(np.max(abs(vector))),
                    measured_so3_step_deg=angle_deg(measured, prev_measured)))
            prev_command, prev_measured, previous_key = command, measured, key
    groups = []
    for mode in ('raw','ema','governed'):
        selected = [r for r in records if r['mode']==mode]
        flagged = [r for r in selected if r['coordinate_extra_deg']>4.5001]
        groups.append(dict(mode=mode, accepted_same_stage_steps=len(selected),
            coordinate_over_budget=len(flagged),
            coordinate_over_but_actual_so3_within=sum(r['command_so3_step_deg']<=4.5001 for r in flagged),
            coordinate_over_but_actual_components_within=sum(r['command_max_rotvec_component_deg']<=4.5001 for r in flagged),
            coordinate_within_but_actual_so3_over=sum(r['coordinate_extra_deg']<=4.5001 and r['command_so3_step_deg']>4.5001 for r in selected),
            coordinate_within_but_actual_components_over=sum(r['coordinate_extra_deg']<=4.5001 and r['command_max_rotvec_component_deg']>4.5001 for r in selected),
            max_actual_so3_step_deg=max((r['command_so3_step_deg'] for r in selected),default=0.),
            max_actual_component_deg=max((r['command_max_rotvec_component_deg'] for r in selected),default=0.)))
    return dict(groups=groups, coordinate_over_actual_small_examples=[r for r in records
        if r['coordinate_extra_deg']>4.5001 and r['command_so3_step_deg']<=4.5001][:20])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('experiment_records/2026-10-24_coordinate_vs_actual_rotation'))
    parser.add_argument('--trace-root',type=Path,default=Path('analysis_results/coordinate_governor_closed_loop_20261024'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    result = dict(geometry=geometric_examples(), shared_solver=shared_solver_probes(),
                  saved_trajectories=audit_saved_trajectories(args.trace_root))
    (args.output_dir/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result['shared_solver'],ensure_ascii=False,indent=2))
    print(json.dumps(result['saved_trajectories']['groups'],ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
