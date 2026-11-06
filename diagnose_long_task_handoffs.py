"""Record a seeded long-task replay through the production collector/backend."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tasktol.data import collector
from tasktol.geometry import rotation_matrix, rotation_tolerance_coordinates, rotation_vector
from tasktol.simulation.robot import ee_pose
from tasktol.tolerance.frame import box_tolerance_frame


def angle(first, second):
    return float(np.degrees(np.linalg.norm(rotation_vector(first @ second.T))))


def audit_apple_banana(dataset_root):
    """Read stored observations; thresholds here diagnose, never accept rollouts."""
    root = Path(dataset_root) / 'panda/banana_apple_to_tray/apple_then_banana_to_tray'
    rows = []
    for path in sorted(root.glob('episode_*/trajectory.json')):
        payload = json.loads(path.read_text())
        meta, frames = payload['episode'], payload['trajectory']
        execution = meta.get('tolerance_execution', {})
        actual = [rotation_matrix(np.asarray(f['ee_state']['rotation_vector_base_rad']))
                  for f in frames]
        nominal = [rotation_matrix(np.asarray(f['nominal_target_pose']['rotation_vector_base_rad']))
                   for f in frames]
        moves = [0.] + [angle(actual[i], actual[i - 1]) for i in range(1, len(frames))]
        grasp = next((i for i in range(len(frames) - 1, -1, -1)
                      if frames[i]['subtask_index'] == 1 and frames[i]['phase'] == 'grasp'), None)
        coordinates = (np.degrees(rotation_tolerance_coordinates(
            actual[grasp], nominal[grasp], box_tolerance_frame(nominal[grasp]))).tolist()
            if grasp is not None else None)
        jumps = []
        for i in range(1, len(frames)):
            delta = angle(nominal[i], nominal[i - 1])
            if delta > 1. and np.linalg.norm(frames[i]['action'][3:6]) < 1e-10:
                previous, current = frames[i - 1], frames[i]
                jumps.append(dict(frame=i, nominal_jump_deg=delta,
                    unchanged_phase_and_subtask=(previous['phase'], previous['subtask_index'])
                        == (current['phase'], current['subtask_index']),
                    next_five_max_actual_step_deg=max(moves[i:i + 5])))
        rows.append(dict(seed=meta['seed'], path=str(path), tolerance=bool(execution.get('enabled')),
            success=meta['result']['success'], recorded_subtask_count=meta['subtask_count'],
            phantom_subtask=any(f['subtask_index'] > 1 for f in frames),
            banana_grasp_realtime_xyz_deg=coordinates, maximum_actual_step_deg=max(moves),
            reference_rebases=jumps))
    groups = {}
    for name, is_tolerance in (('nominal', False), ('tolerance', True)):
        group = [r for r in rows if r['tolerance'] == is_tolerance]
        groups[name] = dict(count=len(group),
            phantom_subtask_seeds=[r['seed'] for r in group if r['phantom_subtask']],
            banana_grasp_abs_rz_over_0_1_deg_seeds=[r['seed'] for r in group
                if r['banana_grasp_realtime_xyz_deg'] is not None
                and abs(r['banana_grasp_realtime_xyz_deg'][2]) > .1],
            maximum_actual_step_deg=max((r['maximum_actual_step_deg'] for r in group), default=0.))
    return dict(dataset_root=str(dataset_root), expected_semantic_subtasks=2,
                diagnostic_rz_threshold_deg=.1, groups=groups, episodes=rows)


def replay_case(task_name, seed, output, *, nominal=False, width=320, height=240):
    task = {
        'stack': 'color_block_stack/stack_yellow_red_purple',
        'pot': 'round_handle_pot_pear_sequence/round_handle_pot_pear_sequence',
        'apple_banana': 'banana_apple_to_tray/apple_then_banana_to_tray',
    }[task_name]
    source = next((Path('datasets/franka_nominal80_tolerance20/panda') / task).glob(
        f'episode_*_seed_{seed}/trajectory.json'))
    original = json.loads(source.read_text())
    meta = original['episode']
    root = Path(output) / f'{task_name}_seed_{seed}_' / ('nominal' if nominal else 'tolerance')
    root.mkdir(parents=True, exist_ok=True)
    caps = None if nominal else meta['tolerance_execution']['subtask_rotation_tolerance_rad']
    config = collector.CollectionConfig(scene=meta['scene'], task=meta['task_id'],
        robot_uid=meta['robot_uid'], output_dir=root, width=width, height=height,
        maximum_frames=10000, environment_randomization_probability=1.,
        subtask_rotation_tolerance_rad=caps)
    trace = []
    solve = collector.solve_stage_relative_target
    previous_nominal = previous_command = previous_actual = None

    def observed_solve(controller, data, target, tolerance, release, active_dofs, **kwargs):
        nonlocal previous_nominal, previous_command, previous_actual
        _, actual = ee_pose(data, controller.handles)
        result = solve(controller, data, target, tolerance, release, active_dofs, **kwargs)
        command, diagnostics, _, _, step = result
        accepted = release.rotation_for_joint(command)
        coordinates = np.degrees(step.stage_relative_coordinates(accepted))
        violation = np.where(step.mask,
            np.maximum(np.maximum(np.degrees(step.effective_lower_limits) - coordinates,
                                  coordinates - np.degrees(step.effective_upper_limits)), 0.),
            np.abs(coordinates))
        trace.append(dict(control_index=len(trace), stage_key=list(release.stage_key),
            feasible=bool(diagnostics.feasible),
            realtime_frame_error_deg=angle(step.tolerance_frame, box_tolerance_frame(target.rotation)),
            handoff_anchor_mismatch_deg=angle(step.stage_handoff_rotation, step.stage_handoff_nominal_rotation),
            release_xyz_deg=coordinates.tolist(),
            nominal_relative_xyz_deg=np.degrees(rotation_tolerance_coordinates(
                accepted, target.rotation, box_tolerance_frame(target.rotation))).tolist(),
            constraint_violation_deg=float(np.max(violation)),
            nominal_step_deg=0. if previous_nominal is None else angle(target.rotation, previous_nominal),
            command_step_deg=0. if previous_command is None else angle(accepted, previous_command),
            actual_step_deg=0. if previous_actual is None else angle(actual, previous_actual)))
        previous_nominal, previous_command, previous_actual = (
            target.rotation.copy(), accepted.copy(), actual.copy())
        return result

    # Instrument the existing solve; all planning/control/physics stay in the
    # same production collector and PresetSimulationBackend used by the UI.
    with patch.object(collector, 'solve_stage_relative_target', observed_solve):
        result = collector._collect_episode(config, 0, seed,
            meta['instruction_index'], meta['instruction'])
    boundaries = [i for i in range(1, len(trace))
                  if trace[i]['stage_key'][1] != trace[i - 1]['stage_key'][1]]
    stages = {}
    for row in trace:
        key = f"{row['stage_key'][1]}/{row['stage_key'][0]}"
        stages.setdefault(key, []).append(row)
    summaries = {key: dict(
        controls=len(rows),
        max_constraint_violation_deg=max(r['constraint_violation_deg'] for r in rows),
        final_nominal_relative_xyz_deg=rows[-1]['nominal_relative_xyz_deg'],
        max_command_step_deg=max(r['command_step_deg'] for r in rows),
    ) for key, rows in stages.items()}
    summary = dict(source=str(source), source_success=meta['result']['success'], recording_root=str(root),
        result=result, stages=summaries,
        boundaries=[dict(trace[i],
            nearby_max_actual_step_deg=max(r['actual_step_deg'] for r in trace[max(0,i-12):i+13]))
            for i in boundaries],
        all_solve_feasible=all(r['feasible'] for r in trace),
        maximum_realtime_frame_error_deg=max((r['realtime_frame_error_deg'] for r in trace), default=0.),
        maximum_constraint_violation_deg=max((r['constraint_violation_deg'] for r in trace), default=0.))
    (root / 'control_trace.json').write_text(json.dumps(trace, indent=2))
    (root / 'summary.json').write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('stack', 'pot', 'apple_banana'), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--nominal', action='store_true')
    parser.add_argument('--output', type=Path,
                        default=Path('analysis_results/long_task_handoff_fix_20261027'))
    args = parser.parse_args()
    summary = replay_case(args.task, args.seed, args.output, nominal=args.nominal)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
