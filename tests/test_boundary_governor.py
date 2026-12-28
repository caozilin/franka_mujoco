"""Boundary correction invariants and shared IPOPT integration."""
import mujoco
import numpy as np
import pytest

from tasktol.control.ipopt import IpoptIK, IpoptSettings
from tasktol.control.pose import TargetPose
from tasktol.control.task_space.types import AxisTask, TaskKind
from tasktol.geometry import (
    rotation_from_tolerance_coordinates, rotation_matrix,
    rotation_tolerance_coordinates, rotation_vector,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.tolerance.boundary_governor import govern_rotation_box, govern_coordinate_box
from tasktol.tolerance.frame import box_tolerance_frame
from tasktol.tolerance.release_state import RotationReleaseState
from tasktol.tolerance.runtime import solve_stage_relative_target
from tasktol.tolerance.state import RotationalToleranceState


def test_large_bound_changes_are_immediate_when_current_pose_fits():
    anchor = rotation_matrix(np.radians((0., 0., 5.)))
    lower, upper = np.radians((-30., -30., -10.)), np.radians((30., 30., 10.))
    result = govern_rotation_box(anchor, np.eye(3), np.eye(3), lower, upper, np.radians(3.))
    np.testing.assert_array_equal(result.lower, lower)
    np.testing.assert_array_equal(result.upper, upper)
    assert result.projection_distance_rad == pytest.approx(0., abs=1.e-12)


def test_scalar_extreme_collapse_recovers_without_relaxing_opposite_face():
    anchor = rotation_matrix(np.radians((0., 0., 30.)))
    upper_trace = []
    for _ in range(10):
        result = govern_rotation_box(anchor, np.eye(3), np.eye(3),
                                     np.zeros(3), np.zeros(3), np.radians(3.))
        upper_trace.append(np.degrees(result.upper[2]))
        np.testing.assert_allclose(result.lower, 0., atol=1.e-12)
        anchor = result.witness_rotation
    np.testing.assert_allclose(upper_trace, np.arange(27., -1., -3.), atol=1.e-9)


def test_asymmetric_boundary_only_extends_the_violated_side():
    anchor = rotation_matrix(np.radians((0., 0., -30.)))
    lower, upper = np.radians((0., 0., -2.)), np.radians((0., 0., 30.))
    result = govern_rotation_box(anchor, np.eye(3), np.eye(3), lower, upper, np.radians(3.))
    np.testing.assert_allclose(np.degrees(result.lower), (0., 0., -27.), atol=1.e-10)
    np.testing.assert_array_equal(result.upper, upper)


def test_random_boxes_contain_a_bounded_physical_witness():
    rng = np.random.default_rng(71)
    for _ in range(500):
        nominal = rotation_matrix(rng.normal(size=3))
        frame = box_tolerance_frame(nominal)
        release = np.radians(rng.uniform(-60., 60., 3))
        anchor = rotation_from_tolerance_coordinates(nominal, frame, release)
        lower = -np.radians(rng.uniform(0., 30., 3))
        upper = np.radians(rng.uniform(0., 30., 3))
        result = govern_rotation_box(anchor, nominal, frame, lower, upper, np.radians(3.))
        measured = rotation_tolerance_coordinates(result.witness_rotation, nominal, frame)
        assert np.all(measured >= result.lower - 1.e-10)
        assert np.all(measured <= result.upper + 1.e-10)
        assert np.all(result.lower <= lower) and np.all(result.upper >= upper)
        assert np.linalg.norm(rotation_vector(result.witness_rotation @ anchor.T)) <= np.radians(3.) + 1.e-10


def test_simultaneous_nominal_motion_is_included_in_total_step_budget():
    anchor = np.eye(3)
    nominal = rotation_matrix(np.radians((0., 0., 10.)))
    result = govern_rotation_box(anchor, nominal, np.eye(3), np.zeros(3), np.zeros(3), np.radians(3.))
    assert np.degrees(result.projection_distance_rad) == pytest.approx(10.)
    np.testing.assert_allclose(np.degrees(result.lower), (0., 0., -7.), atol=1.e-10)
    assert np.degrees(np.linalg.norm(rotation_vector(result.witness_rotation))) == pytest.approx(3.)


def test_box_feasibility_alone_does_not_limit_selected_optimizer_pose():
    result = govern_rotation_box(np.eye(3), np.eye(3), np.eye(3),
                                 -np.radians((30., 30., 30.)), np.radians((30., 30., 30.)), np.radians(3.))
    candidate = np.radians((0., 0., 30.))
    assert np.all(candidate <= result.upper) and np.all(candidate >= result.lower)
    assert np.linalg.norm(rotation_vector(rotation_from_tolerance_coordinates(
        np.eye(3), np.eye(3), candidate))) > np.radians(3.)


def test_chart_rotation_and_fixed_bounds_still_trigger_state_aware_correction():
    anchor = rotation_matrix(np.radians((0., 30., 0.)))
    frame = rotation_matrix(np.radians((0., 0., 10.)))
    lower, upper = -np.radians((0., 30., 0.)), np.radians((0., 30., 0.))
    result = govern_rotation_box(anchor, np.eye(3), frame, lower, upper, np.radians(1.))
    assert result.lower[0] < 0. or result.upper[0] > 0.
    assert result.witness_step_rad <= np.radians(1.)


@pytest.mark.parametrize('bad', [0., -1., np.nan, np.inf, np.pi])
def test_invalid_rotation_budgets_rejected(bad):
    with pytest.raises(ValueError, match='budget'):
        govern_rotation_box(np.eye(3), np.eye(3), np.eye(3), -np.ones(3), np.ones(3), bad)


def _robot_problem(release_deg=(0., 0., 30.), eligible=(False, False, True)):
    model = load_scene_model('Blocks', 'panda')
    handles = find_handles(model)
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    position, physical = ee_pose(data, handles)
    nominal = rotation_matrix(-np.radians(release_deg)) @ physical
    state = RotationReleaseState()
    state.begin_stage('pre', optimized_rotation=nominal, nominal_rotation=nominal)
    initial = state.prepare_cycle(nominal, box_tolerance_frame(nominal), np.array(eligible),
                                  -np.radians((30., 30., 30.)), np.radians((30., 30., 30.)))
    state.commit(physical, initial)
    state.maximum_release_coordinate_step_rad = np.radians(4.5)
    tolerance = RotationalToleranceState(negative_limits=np.zeros(3), positive_limits=np.zeros(3))
    controller = IpoptIK(model, handles, IpoptSettings(max_iterations=100, max_cpu_time_s=.5))
    state.rotation_for_joint = lambda q: controller.kinematics.evaluate(q).rotation
    return data, handles, controller, TargetPose(position, nominal), tolerance, state, physical


def test_shared_solver_recovers_zero_mask_without_a_30_degree_jump():
    data, handles, controller, target, tolerance, state, physical = _robot_problem()
    q, diagnostics, tasks, mask, step = solve_stage_relative_target(
        controller, data, target, tolerance, state, np.ones(6, dtype=bool),
        tolerance_frame_mode='realtime_nominal',
    )
    assert diagnostics.feasible, diagnostics.status
    assert mask[2] and not tolerance.ranged[2]
    assert tasks[2].kind is TaskKind.FLAT_RANGE
    assert not step.governor_mask.flags.writeable
    np.testing.assert_array_equal(step.governor_mask, (False, False, True))
    assert np.degrees(step.effective_upper_limits[2]) == pytest.approx(25.5, abs=1.e-7)
    rotation = controller.kinematics.evaluate(q).rotation
    delta = step.stage_relative_coordinates(rotation) - step.effective_box_baseline_error
    assert np.max(np.abs(np.degrees(delta))) <= 4.50001


def test_step_constraint_analytic_gradient_matches_finite_differences():
    data, handles, controller, target, tolerance, state, physical = _robot_problem()
    step = state.prepare_cycle(target.rotation, box_tolerance_frame(target.rotation),
                               np.zeros(3, dtype=bool), np.zeros(3), np.zeros(3))
    tasks = tuple(AxisTask(TaskKind.SPECIFIC) for _ in range(6))
    probe = data.qpos[handles.qpos_ids] + np.array((.01, -.02, .015, -.01, .01, -.01, .02))
    values, (_, rows) = controller._constraint_values_and_jacobian(probe, target, tasks, step.tolerance_frame, step)
    epsilon = 1.e-7
    numeric = np.zeros((6, len(probe)))
    for i in range(len(probe)):
        delta = np.zeros_like(probe)
        delta[i] = epsilon
        a = controller._constraint_values_and_jacobian(probe + delta, target, tasks, step.tolerance_frame, step)[0].inequality[-6:]
        b = controller._constraint_values_and_jacobian(probe - delta, target, tasks, step.tolerance_frame, step)[0].inequality[-6:]
        numeric[:, i] = (a - b) / (2. * epsilon)
    np.testing.assert_allclose(rows[-6:], numeric, atol=2.e-6, rtol=2.e-6)


def test_semantic_grasp_specific_constraints_are_not_softened():
    data, handles, controller, target, tolerance, state, physical = _robot_problem()
    tolerance.active_stage = 1
    _, _, _, mask, step = solve_stage_relative_target(
        controller, data, target, tolerance, state, np.ones(6, dtype=bool),
        tolerance_frame_mode='realtime_nominal',
    )
    assert not np.any(mask)
    assert step.maximum_release_coordinate_step_rad is None


def test_governor_uses_latest_bounds_instead_of_ema_delayed_bounds():
    data, handles, controller, target, tolerance, state, physical = _robot_problem()
    tolerance = RotationalToleranceState(tolerance_prediction_ema_alpha=.25)
    for limit in (30., 25.):
        tolerance.configure_stage(0, target.rotation, box_tolerance_frame(target.rotation),
                                  np.radians(np.full(3, limit)), stage_key='pre')
    tolerance.ranged[:] = True
    assert np.degrees(tolerance.positive_limits[2]) == pytest.approx(28.75)
    _, diagnostics, _, _, step = solve_stage_relative_target(
        controller, data, target, tolerance, state, np.ones(6, dtype=bool),
        tolerance_frame_mode='realtime_nominal',
    )
    assert diagnostics.feasible, diagnostics.status
    assert np.degrees(step.upper_limits[2]) == pytest.approx(25.)
    assert np.degrees(step.effective_upper_limits[2]) == pytest.approx(25.5)


def test_unreachable_translation_is_rejected_without_advancing_accepted_pose():
    data, handles, controller, target, tolerance, state, physical = _robot_problem()
    target.position += np.array((10., 0., 0.))
    q, diagnostics, _, _, step = solve_stage_relative_target(
        controller, data, target, tolerance, state, np.ones(6, dtype=bool),
        tolerance_frame_mode='realtime_nominal',
    )
    assert not diagnostics.feasible
    np.testing.assert_allclose(state.accepted_rotation, physical, atol=1.e-12)
    rotation = controller.kinematics.evaluate(q).rotation
    assert np.linalg.norm(rotation_vector(rotation @ physical.T)) < 1.e-8


def test_reference_motion_can_make_release_reading_change_more_than_command_cap():
    nominal0 = np.eye(3)
    nominal1 = rotation_matrix(np.radians((0., 0., 4.5)))
    anchor = rotation_matrix(np.radians((0., 0., 30.)))
    result = govern_rotation_box(anchor, nominal1, box_tolerance_frame(nominal1),
                                 np.zeros(3), np.zeros(3), np.radians(3.))
    before = rotation_tolerance_coordinates(anchor, nominal0, box_tolerance_frame(nominal0))
    change = np.degrees(result.witness_coordinates - before)
    np.testing.assert_allclose(change, (0., 0., -7.5), atol=1.e-10)
    assert np.degrees(np.linalg.norm(rotation_vector(result.witness_rotation @ anchor.T))) == pytest.approx(3.)


def test_near_vertical_chart_jump_does_not_imply_large_command_rotation():
    theta = np.radians(2.)
    x = np.array((0., -1., 0.))
    y = np.array((np.sin(theta), 0., np.cos(theta)))
    nominal0 = np.column_stack((x, y, np.cross(x, y)))
    before = np.radians((-30., -30., -30.))
    anchor = rotation_from_tolerance_coordinates(nominal0, box_tolerance_frame(nominal0), before)
    increment = np.radians((2.184184420011058, -3.9325959800629877, .11843680582228809))
    nominal1 = rotation_matrix(increment) @ nominal0
    result = govern_rotation_box(anchor, nominal1, box_tolerance_frame(nominal1),
                                 np.zeros(3), np.zeros(3), np.radians(3.))
    assert np.degrees(np.max(np.abs(result.witness_coordinates - before))) > 70.
    assert np.degrees(np.linalg.norm(rotation_vector(result.witness_rotation @ anchor.T))) <= 3.000001


@pytest.mark.parametrize('carry', [(0., 0., 30.), (0., 0., -30.)])
def test_coordinate_zero_request_retains_only_unrecoverable_face(carry):
    c = np.radians(carry)
    g = govern_coordinate_box(c, np.zeros(3), np.zeros(3), (False, False, True), np.radians(4.5))
    np.testing.assert_allclose(np.degrees(g.witness_coordinates[2]), np.sign(carry[2])*25.5)
    assert np.max(np.abs(g.witness_coordinates-c)) <= np.radians(4.5)+1.e-12
    assert g.lower[0] == g.upper[0] == g.lower[1] == g.upper[1] == 0.


def test_coordinate_governor_does_not_delay_harmless_large_bounds_change():
    g = govern_coordinate_box(np.radians((0., 0., 5.)), -np.radians((0., 0., 10.)),
                              np.radians((0., 0., 10.)), (False, False, True), np.radians(4.5))
    np.testing.assert_allclose(np.degrees(g.lower), (0., 0., -10.))
    np.testing.assert_allclose(np.degrees(g.upper), (0., 0., 10.))


def test_coordinate_strict_axis_conflict_never_unlocks_it():
    g = govern_coordinate_box(np.radians((8., 30., 0.)), np.zeros(3), np.zeros(3),
                              (False, True, False), np.radians(4.5))
    np.testing.assert_array_equal(g.strict_step_conflict, (True, False, False))
    assert g.lower[0] == g.upper[0] == 0.


def test_shared_solver_rejects_frame_crosstalk_that_conflicts_with_strict_axis():
    # Left transport preserves a pure body spin. Tilt an existing spatial
    # yaw instead so the transported residual conflicts with a locked axis.
    data, handles, controller, target, tolerance, state, physical = _robot_problem()
    target.rotation = rotation_matrix(np.radians((20., 0., 0.))) @ target.rotation
    _, diagnostics, _, mask, step = solve_stage_relative_target(
        controller, data, target, tolerance, state, np.ones(6, dtype=bool),
        tolerance_frame_mode='realtime_nominal',
    )
    strict = ~step.governor_mask
    assert np.max(np.abs(np.degrees(step.effective_box_baseline_error[strict]))) > 4.5
    assert not diagnostics.feasible
    assert not mask[0] and not mask[1]
    np.testing.assert_array_equal(step.effective_lower_limits[strict], 0.)
    np.testing.assert_array_equal(step.effective_upper_limits[strict], 0.)
    np.testing.assert_array_equal(state.accepted_rotation, physical)


def test_extra_coordinate_budget_is_after_current_nominal_action():
    data, handles, controller, target, tolerance, state, physical = _robot_problem()
    target.rotation = rotation_matrix(np.radians((0., 0., -4.5))) @ target.rotation
    q, diag, _, _, step = solve_stage_relative_target(
        controller, data, target, tolerance, state, np.ones(6, dtype=bool),
        tolerance_frame_mode='realtime_nominal')
    assert diag.feasible, diag.status
    command = controller.kinematics.evaluate(q).rotation
    extra = step.stage_relative_coordinates(command) - step.effective_box_baseline_error
    assert np.max(np.abs(np.degrees(extra))) <= 4.50001
    assert np.degrees(np.linalg.norm(rotation_vector(command@physical.T))) == pytest.approx(9., abs=1.e-4)


def test_stage_eligibility_survives_zero_width_recovery_and_reexpansion():
    state = RotationReleaseState(maximum_release_coordinate_step_rad=np.radians(4.5))
    state.begin_stage('pre', optimized_rotation=np.eye(3), nominal_rotation=np.eye(3))
    initial = state.prepare_cycle(np.eye(3), np.eye(3), np.array((False, False, True)),
                                  -np.radians((0., 0., 30.)), np.radians((0., 0., 30.)))
    state.commit(np.eye(3), initial)
    for mask, upper in [(np.zeros(3,dtype=bool),np.zeros(3)),
                        (np.ones(3,dtype=bool),np.radians((30.,30.,30.)))]:
        step = state.prepare_cycle(np.eye(3), np.eye(3), mask, -upper, upper)
        np.testing.assert_array_equal(step.governor_mask, (False, False, True))
        assert step.effective_upper_limits[0] == step.effective_upper_limits[1] == 0.
        state.commit(np.eye(3), step)


def test_so3_preprocessor_uses_no_extra_nlp_rows_and_keeps_stage_mask():
    from tasktol.tolerance.so3_preprocessor import SO3PreprocessorSettings
    data, handles, controller, target, tolerance, state, physical = _robot_problem()
    state.maximum_release_coordinate_step_rad = None
    state.so3_preprocessor = SO3PreprocessorSettings(acceptance_mode='reject')
    q, diag, _, _, step = solve_stage_relative_target(
        controller, data, target, tolerance, state, np.ones(6, dtype=bool),
        tolerance_frame_mode='realtime_nominal')
    assert diag.feasible, diag.status
    assert step.maximum_release_coordinate_step_rad is None
    assert step.so3_result.usable
    assert np.degrees(step.effective_upper_limits[2]) == pytest.approx(30.-np.sqrt(3.)*4.5,abs=1.e-6)
    np.testing.assert_array_equal(step.governor_mask,(False,False,True))
    assert diag.candidate_rotation_step_rad <= state.so3_preprocessor.maximum_step_rad+1.e-8
    np.testing.assert_allclose(state.accepted_rotation,controller.kinematics.evaluate(q).rotation)


@pytest.mark.parametrize('mode',('monitor','reject'))
def test_so3_final_fk_gate_checks_before_controller_and_release_commit(mode):
    from tasktol.tolerance.so3_preprocessor import SO3PreprocessorSettings
    data, handles, controller, target, tolerance, state, physical = _robot_problem(release_deg=(0.,0.,5.))
    state.maximum_release_coordinate_step_rad=None
    state.so3_preprocessor=SO3PreprocessorSettings(maximum_step_rad=np.radians(.001),acceptance_mode=mode)
    tolerance=RotationalToleranceState(negative_limits=np.radians((0.,0.,30.)),positive_limits=np.radians((0.,0.,30.)))
    target.position += (.02, .02, 0.)
    initial_q=data.qpos[handles.qpos_ids].copy()
    q,diag,_,_,step=solve_stage_relative_target(controller,data,target,tolerance,state,np.ones(6,dtype=bool),
                                               tolerance_frame_mode='realtime_nominal')
    assert step.so3_result.latest_compatible
    assert diag.so3_budget_exceeded
    if mode=='reject':
        assert not diag.feasible
        assert diag.prepublication_rejection_reason=='so3_command_budget_exceeded'
        np.testing.assert_array_equal(q,initial_q)
        np.testing.assert_array_equal(controller._xopt,initial_q)
        np.testing.assert_array_equal(state.accepted_rotation,physical)
    else:
        assert diag.feasible
        assert diag.prepublication_rejection_reason is None
        assert not np.array_equal(q,initial_q)


def test_so3_empty_geometry_never_unlocks_a_strict_axis_or_commits():
    from tasktol.tolerance.so3_preprocessor import SO3PreprocessorSettings
    data,handles,controller,target,tolerance,state,physical=_robot_problem()
    state.maximum_release_coordinate_step_rad=None
    state.so3_preprocessor=SO3PreprocessorSettings()
    state._coordinate_governor_mask=np.zeros(3,dtype=bool)
    _,diag,_,mask,step=solve_stage_relative_target(controller,data,target,tolerance,state,np.ones(6,dtype=bool),
                                                 tolerance_frame_mode='realtime_nominal')
    assert not diag.feasible
    assert step.so3_result.status=='semantic_set_empty'
    assert not np.any(mask)
    np.testing.assert_array_equal(state.accepted_rotation,physical)


def test_so3_geometry_witness_does_not_guarantee_joint_position_feasibility():
    from tasktol.tolerance.so3_preprocessor import SO3PreprocessorSettings
    data,handles,controller,target,tolerance,state,physical=_robot_problem()
    state.maximum_release_coordinate_step_rad=None
    state.so3_preprocessor=SO3PreprocessorSettings(acceptance_mode='reject')
    target.position += (10.,0.,0.)
    q,diag,_,_,step=solve_stage_relative_target(controller,data,target,tolerance,state,np.ones(6,dtype=bool),
                                               tolerance_frame_mode='realtime_nominal')
    assert step.so3_result.usable
    assert not diag.feasible
    np.testing.assert_array_equal(state.accepted_rotation,physical)
    np.testing.assert_array_equal(q,data.qpos[handles.qpos_ids])


def test_so3_latest_bounds_bypass_magnitude_ema_and_keep_loss_weight():
    from tasktol.tolerance.so3_preprocessor import SO3PreprocessorSettings
    data,handles,controller,target,tolerance,state,physical=_robot_problem()
    state.maximum_release_coordinate_step_rad=None
    state.so3_preprocessor=SO3PreprocessorSettings()
    tolerance=RotationalToleranceState(tolerance_prediction_ema_alpha=.25)
    for limit in (30.,25.):
        tolerance.configure_stage(0,target.rotation,box_tolerance_frame(target.rotation),
            np.radians(np.full(3,limit)),stage_key='pre')
    previous_settings=controller.objective_settings
    _,diag,_,_,step=solve_stage_relative_target(controller,data,target,tolerance,state,np.ones(6,dtype=bool),
                                               tolerance_frame_mode='realtime_nominal')
    assert diag.feasible
    assert np.degrees(tolerance.positive_limits[2])==pytest.approx(28.75)
    assert np.degrees(step.effective_upper_limits[2])==pytest.approx(25.)
    assert controller.objective_settings==previous_settings


@pytest.mark.parametrize('phase',(1,3))
def test_so3_bypasses_grasp_and_release_protocols(phase):
    from tasktol.tolerance.so3_preprocessor import SO3PreprocessorSettings
    data,handles,controller,target,tolerance,state,_=_robot_problem()
    state.maximum_release_coordinate_step_rad=None
    state.so3_preprocessor=SO3PreprocessorSettings(acceptance_mode='reject')
    tolerance.active_stage=phase
    _,_,_,mask,step=solve_stage_relative_target(controller,data,target,tolerance,state,np.ones(6,dtype=bool),
                                               tolerance_frame_mode='realtime_nominal')
    assert step.so3_result is None
    assert step.previous_accepted_rotation is None
    assert not np.any(mask)
