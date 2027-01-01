from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch
from types import SimpleNamespace
import pytest

import numpy as np
import mujoco

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    _setup_trial,
    run_counterfactual_trial,
    _kinematic_collision_failure,
    _kinematic_sample_indices,
    PreparedNominalTrial,
)
from tasktol.tasks.planning.types import TaskAction, TaskFrame
from tasktol.simulation.robot import ee_pose
from tasktol.geometry import axis_angle_matrix
from tasktol.simulation.layouts import capture_custom_layout, save_custom_layout
from tasktol.simulation.scenes import SceneManager


def test_recorded_bounds_do_not_filter_the_executed_limits_twice():
    from tasktol.geometry import rotation_vector

    spec = CounterfactualTrialSpec(
        scene="Geometry Plate - Upright Box", task="Blue block -> plate",
        execution_mode="kinematic", angle_deg=0, maximum_frames=4,
        nominal_plan_selection_enabled=False,
    )
    model, data, handles, plan, _, meta = _setup_trial(spec, kinematic_only=True)
    position, rotation = ee_pose(data, handles)
    frames = tuple({
        "action": [0.] * 6 + [-1.],
        "phase": "pregrasp",
        "nominal_target_pose": {
            "position_m": position.tolist(),
            "rotation_vector_base_rad": rotation_vector(rotation).tolist(),
        },
        "joint_state": {"position_rad": data.qpos[handles.qpos_ids].tolist()},
        "gripper_state": {"finger_positions_m": [.04, .04]},
    } for _ in range(4))
    prepared = PreparedNominalTrial(model, data, "panda", tuple(plan.frames), meta)
    bounds = np.array([[.1, .2, 0., 0., 0., 0.], [.4, .1, .2, 0., 0., 0.],
                       [0.] * 6, [.1] * 6])
    seen = []

    def observe(ctx):
        state = ctx.tolerance
        assert state.bounds_only
        seen.append(np.column_stack((state.negative_limits, state.positive_limits)).ravel())

    with patch("mujoco.mj_step", side_effect=AssertionError("No physics")):
        result = run_counterfactual_trial(
            spec, prepared_nominal=prepared, dataset_nominal_frames=frames,
            kinematic_executed_bounds_rad=bounds, kinematic_step_observer=observe,
        )
    assert result.success, result.evaluation
    np.testing.assert_allclose(seen, bounds, atol=1e-12)
    assert result.evaluation["kinematic_executed_bounds_rad"] == bounds.tolist()
    assert not result.evaluation["zero_tolerance_nominal_reference"]


@pytest.mark.parametrize("bad", [np.zeros((2, 6)), [[0.] * 5], [[-0.1] * 6],
                                 [[np.nan] * 6], [[.6] * 6]])
def test_reject_invalid_executed_bounds(bad):
    spec = CounterfactualTrialSpec(execution_mode="kinematic")
    with pytest.raises(ValueError, match="six finite"):
        run_counterfactual_trial(spec, dataset_nominal_frames=({},),
                                 kinematic_executed_bounds_rad=bad)
    with pytest.raises(ValueError, match="full-rate"):
        run_counterfactual_trial(spec, kinematic_executed_bounds_rad=bad)


@pytest.mark.parametrize("action_damping_mode", ("ema", "leaky-envelope"))
def test_kinematic_counterfactual_has_no_task_interaction(action_damping_mode) -> None:
    observed_modes = []
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene="Geometry Plate - Upright Box",
        task="Blue block -> plate",
        execution_mode="kinematic",
        angle_deg=0,
        maximum_frames=8,
        action_damping_mode=action_damping_mode,
    ), kinematic_step_observer=lambda context: observed_modes.append(context.tolerance.action_damping_mode))
    assert observed_modes == [action_damping_mode] * 8
    assert result.success
    assert result.evaluation["backend"] == "kinematic_collision_checked"
    assert result.evaluation["physics_steps"] == 0
    assert result.evaluation["task_interaction"] is False
    assert result.evaluation["objects_considered"] is False
    assert result.evaluation["collision_scope"] == [
        "robot_self", "robot_table",
    ]
    assert result.evaluation["collision_condition"] == (
        "actual_geometry_contact_distance_m <= 0"
    )
    assert result.domain_randomization["execution_mode"] == "kinematic"
    final_release = result.evaluation["sqp_subtask_stage_final_release_deg"]
    assert final_release == [dict(subtask_index=0, pregrasp=[0.0, 0.0, 0.0],
                                  postgrasp=[0.0, 0.0, 0.0])]
    angular=result.evaluation['sqp_rotation_release']
    assert angular['whole_episode_release_deg'] is None  # Only an 8-frame prefix.
    assert angular['subtasks'][0]['pregrasp']['samples']==8


def test_unknown_execution_mode_is_rejected() -> None:
    try:
        run_counterfactual_trial(CounterfactualTrialSpec(
            execution_mode="not-a-backend",
        ))
    except ValueError as error:
        assert "execution_mode" in str(error)
    else:
        raise AssertionError("unknown execution mode should fail")


def test_fk_clearance_recording_never_steps_physics_or_terminates_at_5mm():
    spec = CounterfactualTrialSpec(
        scene="Geometry Plate - Upright Box", task="Blue block -> plate",
        execution_mode="kinematic", angle_deg=0, maximum_frames=8,
        kinematic_record_robot_table_clearance=True,
    )
    with patch("tasktol.counterfactual.runner.mujoco.mj_step", side_effect=AssertionError("physics stepped")), \
         patch("tasktol.tasks.evaluation.predicates.contact.RobotTableClearanceRecorder.minimum", return_value=(0.003, 0, 1)):
        result = run_counterfactual_trial(spec)
    assert result.success
    assert result.evaluation["physics_steps"] == 0
    assert result.evaluation["robot_table_clearance"]["distribution"]["samples"] == 8
    assert result.evaluation["robot_table_clearance"]["distribution"]["minimum_m"] == 0.003
    # A frame cap is not a complete task trajectory, despite local success.
    assert result.evaluation["trajectory_complete"] is False


def test_counterfactual_setup_restores_custom_snapshot_without_settle(tmp_path):
    spec = CounterfactualTrialSpec(
        scene="Geometry Plate - Upright Box", task="Blue block -> plate",
        execution_mode="kinematic", angle_deg=0, seed=0,
    )
    model, data, _, _, _, _ = _setup_trial(spec, kinematic_only=True)
    manager = SceneManager(model, loaded_scene=spec.scene)
    manager.activate(data, spec.scene)
    item = manager.layout_objects(data)[0]
    position = item.position.copy()
    position[:2] += (0.012, -0.015)
    manager.set_layout_pose(data, item.body_name, position, item.quaternion)
    path = tmp_path/"layout.json"
    snapshot = capture_custom_layout(manager, data, robot="panda", source_seed=0)
    save_custom_layout(path, snapshot)
    with patch("tasktol.counterfactual.runner.mujoco.mj_step", side_effect=AssertionError("physics stepped")):
        restored_model, restored_data, _, _, _, metadata = _setup_trial(
            replace(spec, seed=43, custom_layout_path=str(path)), kinematic_only=True,
        )
    for saved in snapshot.objects:
        body_id = mujoco.mj_name2id(restored_model, mujoco.mjtObj.mjOBJ_BODY, saved["name"])
        np.testing.assert_allclose(restored_data.xpos[body_id], saved["position"], atol=1e-12)
        np.testing.assert_allclose(restored_data.xquat[body_id], saved["quaternion_wxyz"], atol=1e-12)
    assert metadata["custom_layout_path"] == str(path.resolve())


def test_soft_table_contact_does_not_hide_self_contact():
    model=SimpleNamespace(geom_bodyid=np.array([1,2,3,4]))
    data=SimpleNamespace(ncon=2,contact=[
        SimpleNamespace(dist=-.001,geom1=0,geom2=1),
        SimpleNamespace(dist=-.002,geom1=2,geom2=3)])
    contacts=[]
    with patch('tasktol.counterfactual.runner.mujoco.mj_id2name',return_value='geom'):
        collision=_kinematic_collision_failure(model,data,{1,3,4},{2},set(),
                                              recorded_table_contacts=contacts)
    assert contacts[0]['category']=='robot_table_collision'
    assert contacts[0]['distance_m']==-.001
    assert collision['category']=='robot_self_collision'


@pytest.mark.parametrize('continue_table',[False,True])
def test_table_contact_only_truncates_the_default_backend(continue_table):
    spec=CounterfactualTrialSpec(scene='Geometry Plate - Upright Box',
        task='Blue block -> plate',execution_mode='kinematic',angle_deg=0,
        maximum_frames=600,kinematic_record_robot_table_clearance=True,
        kinematic_continue_after_table_contact=continue_table)
    event=dict(category='robot_table_collision',distance_m=-.001,penetration_m=.001)
    def contact(*args,recorded_table_contacts=None):
        if recorded_table_contacts is not None:
            recorded_table_contacts.append(event)
            return None
        return event
    with patch('tasktol.counterfactual.runner._kinematic_collision_failure',side_effect=contact), \
         patch('tasktol.counterfactual.runner.mujoco.mj_step',side_effect=AssertionError('physics stepped')), \
         patch('tasktol.tasks.evaluation.predicates.contact.RobotTableClearanceRecorder.minimum',
               return_value=(-.001,0,1)):
        result=run_counterfactual_trial(spec)
    assert not result.success and not result.task_success
    assert result.termination_reason=='robot_table_collision'
    assert result.evaluation['trajectory_complete'] is continue_table
    assert result.evaluation['physics_steps']==0
    if continue_table:
        assert result.evaluation['kinematic_feasible_without_table'] is True
        assert result.evaluation['executed_frames']==result.evaluation['planned_frames']
        assert result.trajectory_kinematics['samples']==result.evaluation['planned_frames']
        assert result.evaluation['robot_table_clearance']['distribution']['minimum_m']==-.001
        assert result.evaluation['table_contact_count']>0
        angular=result.evaluation['sqp_rotation_release']
        assert angular['whole_episode_release_deg'] is not None
        for stage in ('pregrasp','postgrasp'):
            assert angular['subtasks'][0][stage]['samples']==result.evaluation['sqp_subtask_stage_release_sample_counts'][0][stage]
    else:
        assert result.evaluation['executed_frames']==0
        assert result.evaluation['sqp_rotation_release']['whole_episode_release_deg'] is None


def test_continuing_table_contacts_is_not_permitted_in_physics_or_without_recording():
    for kwargs in (dict(execution_mode='simulation',kinematic_record_robot_table_clearance=True),
                   dict(execution_mode='kinematic',kinematic_record_robot_table_clearance=False)):
        with pytest.raises(ValueError,match='pure kinematic'):
            run_counterfactual_trial(CounterfactualTrialSpec(
                kinematic_continue_after_table_contact=True,**kwargs))


def test_unconstrained_table_mode_still_stops_at_optimizer_failure():
    diagnostics=SimpleNamespace(feasible=False,status='test_infeasible',position_residual=1.,
        strict_rotation_residual=1.,effective_constraint_violation=1.)
    with patch('tasktol.counterfactual.runner.solve_stage_relative_target',
               return_value=(None,diagnostics,None,None,None)):
        result=run_counterfactual_trial(CounterfactualTrialSpec(
            scene='Geometry Plate - Upright Box',task='Blue block -> plate',
            execution_mode='kinematic',angle_deg=0,maximum_frames=8,
            kinematic_record_robot_table_clearance=True,
            kinematic_continue_after_table_contact=True))
    assert not result.evaluation['optimizer_feasible']
    assert not result.evaluation['kinematic_feasible_without_table']
    assert not result.evaluation['trajectory_complete']
    assert result.evaluation['executed_frames']==0


def test_sparse_indices_keep_endpoints_and_both_sides_of_transitions():
    def action(phase='approach', closed=False):
        return TaskAction(np.array([0.,0.,0.,0.,0.,0.,float(closed)]),phase,'')
    actions=[action() for _ in range(10)]
    actions[3]=action('grasp',True)
    actions[4:]=[action('grasp',True) for _ in range(6)]
    assert _kinematic_sample_indices(actions,2)=={0,2,3,4,6,8,9}
    assert _kinematic_sample_indices(actions,1)==set(range(10))
    assert _kinematic_sample_indices([],2)==set()


def test_sparse_nominal_uses_original_targets_and_time_without_physics():
    from tasktol.counterfactual import runner
    spec=CounterfactualTrialSpec(scene='Geometry Plate - Upright Box',
        task='Blue block -> plate',execution_mode='kinematic',angle_deg=0,
        maximum_frames=8,kinematic_record_robot_table_clearance=True,
        nominal_plan_selection_enabled=False,kinematic_sampling_stride=2)
    model,data,handles,plan,_,_=_setup_trial(replace(spec,kinematic_sampling_stride=1),kinematic_only=True)
    position,rotation=ee_pose(data,handles)
    frames=[]
    for index in range(8):
        axis=np.array([1.,0.,0.]) if index%2 else np.array([0.,1.,0.])
        rotation=axis_angle_matrix(axis,.001)@rotation
        frames.append(TaskFrame(position+np.array([.0002*index,0.,0.]),rotation.copy(),False,'Approach'))
    targets=[]
    original_solve=runner.solve_stage_relative_target
    def solve(controller,data,target,*args):
        targets.append((target.position.copy(),target.rotation.copy()))
        return original_solve(controller,data,target,*args)
    with patch('tasktol.counterfactual.runner.solve_stage_relative_target',side_effect=solve), \
         patch('tasktol.counterfactual.runner.mujoco.mj_step',side_effect=AssertionError('physics')):
        result=run_counterfactual_trial(spec,prepared_nominal=PreparedNominalTrial(
            model,data,'panda',tuple(frames)+tuple(plan.frames)))
    assert result.success and not result.evaluation['trajectory_complete'], result.evaluation
    assert result.evaluation['executed_frames']==8
    assert result.evaluation['sampled_frame_indices']==[0,2,4,6,7]
    assert result.trajectory_kinematics['samples']==5
    assert result.evaluation['robot_table_clearance']['distribution']['samples']==5
    for (p,r),index in zip(targets,[0,2,4,6,7]):
        np.testing.assert_allclose(p,frames[index].position,atol=1e-12)
        np.testing.assert_allclose(r,frames[index].rotation,atol=1e-12)
    assert 'sparse' in result.evaluation['clearance_domain']


@pytest.mark.parametrize('stride',[0,-1,True,1.5])
def test_invalid_sampling_stride_rejected(stride):
    with pytest.raises(ValueError,match='positive integer'):
        run_counterfactual_trial(CounterfactualTrialSpec(kinematic_sampling_stride=stride))


def test_sparse_sampling_does_not_silently_change_formal_replay():
    with pytest.raises(ValueError,match='prepared zero-tolerance'):
        run_counterfactual_trial(CounterfactualTrialSpec(kinematic_sampling_stride=2))
