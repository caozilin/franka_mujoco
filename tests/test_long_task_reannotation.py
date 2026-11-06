from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import benchmark_long_task_reannotation as experiment


def test_three_training_sequences_and_deterministic_domain_randomization():
    assert {k: len(v[2]) for k, v in experiment.tasks().items()} == {
        'apple_then_banana_to_tray': 2, 'stack_yellow_red_purple': 2,
        'round_handle_pot_pear_sequence': 3}
    spec = experiment.base_spec('apple_then_banana_to_tray', 7)
    assert spec.environment_seed == spec.seed == 7
    assert spec.environment_randomization_probability == 1.
    assert spec.execution_mode == 'kinematic'
    assert spec.sqp_loss_weights == (1., 0., 10.)
    assert spec.kinematic_record_robot_table_clearance
    assert spec.kinematic_continue_after_table_contact


def test_each_subtask_keeps_its_own_pre_post_caps_and_signed_order():
    spec = experiment.base_spec('stack_yellow_red_purple', 0)
    descriptors = experiment.tasks()['stack_yellow_red_purple'][2]
    points = [[0., 0., 11., 12., 0., 0.] + [0.]*6,
              [0., 0., 21., 22., 0., 0.] + [0.]*6]
    carrier = experiment.carrier_spec(spec, points, descriptors)
    assert carrier.sqp_subtask_stage_negative_limits_deg[0][0] == (0., 11., 0.)
    assert carrier.sqp_subtask_stage_positive_limits_deg[1][0] == (0., 22., 0.)
    single = experiment.stage_caps(carrier, points[1], descriptors[1][1])
    assert not single.sqp_subtask_stage_rotation_masks
    assert single.sqp_stage_negative_limits_deg[0] == (0., 21., 0.)
    with pytest.raises(ValueError, match='authored mask'):
        experiment.stage_caps(spec, [1.]*12, descriptors[0][1])
    with pytest.raises(ValueError, match='domain'):
        experiment.stage_caps(spec, [31.]*12, ((1, 1, 1),)*2)


def test_pose_and_label_differences_not_confused_with_release_diagnostics():
    from scipy.spatial.transform import Rotation
    a = dict(initial_q=[0.]*7, entry_position_m=[0., 0., 0.],
        entry_rotation=np.eye(3).tolist(), frames=[dict(rotation=np.eye(3).tolist())])
    b = dict(a, initial_q=[.1]*7, entry_rotation=Rotation.from_euler('z', 20, degrees=True).as_matrix().tolist())
    delta = experiment.compare_snapshots(a, b)
    assert delta['entry_rotation_difference_deg'] == pytest.approx(20.)
    assert delta['entry_joint_l2_difference_rad'] == pytest.approx(np.sqrt(7)*.1)
    label = dict(pre_caps_deg=[20.]*6, post_caps_deg=[30.]*6, velocity_rad_s=.2,
                 actual_pre_release_peaks_deg=[1.]*6)
    old = dict(tolerance_annotation=label, metrics={})
    new = dict(tolerance_annotation=dict(label, pre_caps_deg=[22.]*6, velocity_rad_s=.22), metrics={})
    result = experiment.compare_annotations(old, new)
    assert result['max_caps_change_deg'] == 2.
    assert result['velocity_change_pct'] == pytest.approx(10.)
    assert not experiment.compare_annotations(old, dict(tolerance_annotation=None))['both_have_feasible_label']


def test_boundary_snapshot_is_read_only_and_replay_uses_public_backend():
    from pathlib import Path
    text = Path(experiment.__file__).read_text()
    assert 'mujoco.mj_step(' not in text
    assert 'solve_stage_relative_target(' not in text
    assert 'kinematic_step_observer=observer' in text
    assert 'prepared_nominal=prepared' in text
    observer = experiment.CaptureSubtasks()
    observer(SimpleNamespace(subtask_nominal_frames=()))
    assert not observer.snapshots


def test_formal_backend_supplies_first_step_plan_for_frozen_replay():
    from tasktol.counterfactual.runner import run_counterfactual_trial
    from tasktol.data.task_sets import training_tasks
    scene, task = next((s,t) for s,t in training_tasks() if t.task_id == 'geometry_region_cylinder_upright')
    spec = experiment.CounterfactualTrialSpec(scene=scene.runtime_scene, task=task.runtime_task,
        angle_deg=0, execution_mode='kinematic', maximum_frames=2,
        nominal_plan_selection_enabled=False, kinematic_record_robot_table_clearance=True)
    observer = experiment.CaptureSubtasks()
    result = run_counterfactual_trial(spec, kinematic_step_observer=observer)
    assert result.evaluation['physics_steps'] == 0
    assert len(observer.snapshots) == 1
    snapshot = observer.snapshots[0]
    assert snapshot['global_frame'] == 0 and len(snapshot['frames']) > 2
    assert len(snapshot['initial_q']) == 7


def test_dynamic_boundaries_freeze_and_restore_each_subtask_independently(tmp_path):
    spec = experiment.base_spec('stack_yellow_red_purple', 0)
    descriptors = experiment.tasks()['stack_yellow_red_purple'][2]
    spec = experiment.carrier_spec(spec, np.zeros((2, 12)), descriptors)
    record = experiment.collect_carrier(tmp_path, spec)
    assert record['result']['evaluation']['trajectory_complete']
    assert [s['subtask_index'] for s in record['snapshots']] == [0, 1]
    assert record['snapshots'][1]['global_frame'] == len(record['snapshots'][0]['frames'])
    snapshot = record['snapshots'][1]
    prepared = experiment.prepared_snapshot(tmp_path, record, snapshot)
    handles = experiment.find_handles(prepared.model)
    np.testing.assert_array_equal(prepared.data.qpos[handles.qpos_ids], snapshot['initial_q'])
    assert len(prepared.frames) == len(snapshot['frames'])
    assert experiment.digest(experiment.collect_carrier(tmp_path, spec)) == experiment.digest(record)
