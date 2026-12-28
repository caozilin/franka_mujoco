"""Regression checks for shared post-action-axis EMA release semantics."""

from dataclasses import replace
import itertools
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from tasktol.control.ipopt import IpoptIK, IpoptSettings
from tasktol.control.pose import TargetPose
from tasktol.control.task_space.objective import (
    MotionState, ObjectiveSettings, make_controller_objective,
)
from tasktol.control.task_space.types import AxisTask, TaskKind
from tasktol.geometry import (
    rotation_from_tolerance_coordinates, rotation_matrix, rotation_vector,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.tolerance.frame import (
    TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
    TOLERANCE_FRAME_MODE_STAGE_ENDPOINT,
    box_tolerance_frame,
)
from tasktol.tolerance.release_state import RotationReleaseState
from tasktol.tolerance.runtime import advance_reference_pose, solve_stage_relative_target
from tasktol.tolerance.state import RotationalToleranceState


MASKS = tuple(itertools.product((False, True), repeat=3))


def test_leaky_envelope_uses_absolute_axis_actions_and_caps_before_decay():
    state = RotationalToleranceState(
        ranged=np.ones(3, dtype=bool),
        frame=rotation_matrix(np.radians((0., 0., 90.))),
    )
    # Exercise a rotated X axis, idle noise on Y, and independent Z.
    command = np.radians((.225, .020, 0.))
    for i in range(120):
        state.update_intent(state.frame @ ((-1) ** i * command), .1)
    assert state.action_damping_activation == pytest.approx((.4465196793, 0., 0.))
    assert state.task(0).ema_nominal_action == state.action_damping_activation[0]
    assert state.nominal_action_ema[0] == 0.0

    state.update_intent(state.frame @ np.radians((4.5, 0., 0.)), .1)
    assert state.action_damping_activation[0] == 1.0
    state.update_intent(state.frame @ np.radians((-4.5, 0., 0.)), .1)
    assert state.action_damping_activation[0] == 1.0
    state.update_intent(np.zeros(3), .1)
    normalized = (3.0 * .85 - .20) / (3.00 - .20)
    assert state.action_damping_activation[0] == pytest.approx(normalized**2 * (3 - 2 * normalized))
    for _ in range(16):
        state.update_intent(np.zeros(3), .1)
    assert state.action_damping_activation[0] == 0.0


def test_leaky_envelope_resets_on_phase_and_semantic_changes():
    state = RotationalToleranceState(action_damping_mode="leaky-envelope")
    target = np.eye(3)
    limits = np.radians((0., 0., 30.))
    command = np.radians((0., 0., 4.5))
    state.configure_stage(0, target, target, limits, stage_key=("task", 0))
    state.update_intent(command, .1)
    state.configure_stage(0, target, target, limits, stage_key=("task", 0))
    assert state.action_damping_activation[2] == 1.
    state.configure_stage(0, target, target, limits, stage_key=("task", 1))
    assert state.action_damping_activation[2] == 0.
    state.update_intent(command, .1)
    state.active_stage = 1
    assert state.action_damping_activation[2] == 0.
    state.update_intent(np.zeros(3), .1)
    state.active_stage = 0
    state.update_intent(np.zeros(3), .1)
    assert state.action_damping_activation[2] == 0.
    state.update_intent(command, .1)
    state.reset_intent()
    assert state.action_damping_activation[2] == 0.


def _cycle(release, nominal, mask, frame=None):
    return release.prepare_cycle(
        nominal, np.eye(3) if frame is None else frame, np.array(mask),
        -np.radians(np.array(mask) * 30.), np.radians(np.array(mask) * 30.),
    )


def _released(mask):
    release = RotationReleaseState()
    release.begin_stage('pre', optimized_rotation=np.eye(3), nominal_rotation=np.eye(3))
    actual = rotation_from_tolerance_coordinates(
        np.eye(3), np.eye(3), np.radians((15., -10., 8.)) * mask,
    )
    release.commit(actual, _cycle(release, np.eye(3), mask))
    return release


def _objective(step, signals, weight):
    tolerance = RotationalToleranceState(ranged=step.mask)
    tasks = tuple(replace(tolerance.task(i), ema_nominal_action=float(signals[i])) for i in range(3))
    kinematics = SimpleNamespace(evaluate=lambda q, **kwargs: SimpleNamespace(
        position=np.zeros(3), rotation=rotation_matrix(q),
    ))
    return make_controller_objective(
        kinematics, TargetPose(np.zeros(3), step.nominal_rotation),
        np.r_[np.ones(3, dtype=bool), ~step.mask],
        MotionState(np.zeros(3), np.zeros(3), np.zeros(3)),
        replace(ObjectiveSettings.delta_q_squared_only(), squared_delta_q_weight=0.,
                ema_release_loss_weight=weight),
        (AxisTask(TaskKind.SPECIFIC),) * 3 + tasks, step.tolerance_frame, step,
    )


@pytest.mark.parametrize('mask', MASKS)
@pytest.mark.parametrize('weight', (0., .1, 10.))
def test_existing_release_has_zero_ema_cost_for_every_mask(mask, weight):
    release = _released(mask)
    nominal = rotation_matrix(np.radians((0., 4.5, 0.)))
    step = _cycle(release, nominal, mask)
    coordinates = step.stage_relative_coordinates(step.carried_rotation)
    np.testing.assert_allclose(step.carried_rotation, nominal @ release.accepted_rotation, atol=1e-12)
    np.testing.assert_allclose(step.release_loss_baseline, np.where(mask, coordinates, 0.), atol=1e-12)
    cost = _objective(step, (.2, .7, 1.), weight).evaluate(rotation_vector(step.carried_rotation))
    assert cost == pytest.approx(0., abs=1e-25)


@pytest.mark.parametrize('mask', MASKS)
def test_extra_release_cost_matches_weighted_axis_definition(mask):
    step = _cycle(_released(mask), np.eye(3), mask)
    delta = np.radians((1., -2., .5)) * mask
    candidate = rotation_from_tolerance_coordinates(
        step.stage_reference_rotation(), step.tolerance_frame, step.release_loss_baseline + delta,
    )
    signals = np.array((.2, .7, 1.))
    cost, parts = _objective(step, signals, 10.).evaluate(rotation_vector(candidate), include_breakdown=True)
    assert cost == pytest.approx(10. * np.sum(signals * delta**2), abs=1e-14)
    for axis, tolerant in enumerate(mask):
        assert (f'pose_{axis + 3}_ema_release' in parts) == tolerant


@pytest.mark.parametrize('axis', range(3))
def test_ema_is_axis_local_magnitude_based_and_decays(axis):
    state = RotationalToleranceState(ranged=np.ones(3, dtype=bool))
    action = np.eye(3)[axis] * np.radians(4.5)
    history = []
    for _ in range(20):
        state.update_intent(action, .1)
        history.append(state.nominal_action_ema[axis])
    assert np.all(np.diff(history) >= 0.)
    assert history[-1] > .99
    np.testing.assert_array_equal(np.delete(state.nominal_action_ema, axis), 0.)
    alternating = RotationalToleranceState()
    for i in range(20):
        alternating.update_intent(action * (-1 if i % 2 else 1), .1)
    np.testing.assert_allclose(alternating.nominal_action_ema, state.nominal_action_ema)
    for _ in range(50):
        state.update_intent(np.zeros(3), .1)
    np.testing.assert_array_equal(state.nominal_action_ema, 0.)
    for _ in range(50):
        state.update_intent(action * .01, .1)
    np.testing.assert_array_equal(state.nominal_action_ema, 0.)


@pytest.mark.parametrize('mask', MASKS)
def test_moving_chart_projects_strict_axes_without_resetting_stage(mask):
    release = _released(mask)
    original_handoff = release.stage_handoff_rotation.copy()
    frame = rotation_matrix(np.radians((0., 0., 35.)))
    step = _cycle(release, np.eye(3), mask, frame)
    total = step.stage_relative_coordinates(step.carried_rotation)
    projected = step.stage_relative_coordinates(step.release_loss_reference_rotation)
    np.testing.assert_allclose(projected, np.where(mask, total, 0.), atol=1e-12)
    np.testing.assert_allclose(
        step.incremental_release_coordinates(step.release_loss_reference_rotation), 0., atol=1e-12,
    )
    np.testing.assert_array_equal(release.stage_handoff_rotation, original_handoff)
    np.testing.assert_array_equal(step.lower_limits, -np.radians(np.array(mask) * 30.))
    np.testing.assert_array_equal(step.upper_limits, np.radians(np.array(mask) * 30.))


def _capture_runtime(nominal, action, mode, future_actions=(), *, action_damping_mode="ema"):
    frame = box_tolerance_frame(nominal)
    tolerance = RotationalToleranceState(
        frame=frame, raw_tolerance_frame=frame, ranged=np.ones(3, dtype=bool),
        action_damping_mode=action_damping_mode,
    )
    release = RotationReleaseState()
    release.begin_stage('pre', optimized_rotation=nominal, nominal_rotation=nominal)
    position, advanced = advance_reference_pose(
        np.zeros(3), nominal, np.r_[np.zeros(3), action, -1.], tolerance=tolerance, dt=.1,
        tolerance_frame_mode=mode,
    )
    captured = {}
    def solve(data, target, active_dofs, tolerance_rotation, **kwargs):
        captured['step'] = kwargs['rotation_release_step']
        captured['tasks'] = tuple(controller.tasks)
        captured['options'] = kwargs
        return captured['step'].release_loss_reference_rotation, SimpleNamespace(feasible=True)
    controller = SimpleNamespace(
        tasks=[AxisTask(TaskKind.SPECIFIC)] * 6, solve=solve, has_pending_block=False,
    )
    controller.set_axis_task = lambda i, task: controller.tasks.__setitem__(i, task)
    controller._resolve_axis_tasks = lambda active_dofs: tuple(controller.tasks)
    solve_stage_relative_target(
        controller, None, TargetPose(position, advanced), tolerance, release,
        np.ones(6, dtype=bool), tolerance_frame_mode=mode, future_actions=future_actions,
    )
    return tolerance, captured


@pytest.mark.parametrize('mode', (TOLERANCE_FRAME_MODE_STAGE_ENDPOINT, TOLERANCE_FRAME_MODE_REALTIME_NOMINAL))
def test_runtime_samples_nominal_action_in_the_same_axes_as_release_loss(mode):
    nominal = rotation_matrix(np.radians((60., 0., 0.)))
    action = np.radians((0., 4.5, 0.))
    tolerance, captured = _capture_runtime(nominal, action, mode)
    frame = captured['step'].tolerance_frame
    advanced = rotation_matrix(action) @ nominal
    expected_sample = np.linalg.solve(np.column_stack((frame[:, 0], advanced[:, 1], frame[:, 2])), action)
    np.testing.assert_allclose(
        tolerance._instant_action[tolerance.active_stage], expected_sample, atol=1e-12,
        err_msg='Nominal action was sampled in different axes from the release loss',
    )
    oracle = RotationalToleranceState(frame=captured['step'].tolerance_frame)
    oracle.update_intent(action, .1, nominal_rotation=advanced)
    np.testing.assert_allclose(
        [task.ema_nominal_action for task in captured['tasks'][3:]], oracle.nominal_action_ema,
        atol=1e-12,
    )


@pytest.mark.parametrize('mode', (TOLERANCE_FRAME_MODE_STAGE_ENDPOINT, TOLERANCE_FRAME_MODE_REALTIME_NOMINAL))
@pytest.mark.parametrize('action_damping_mode', ('ema', 'leaky-envelope'))
def test_every_preview_knot_uses_post_action_axes_without_advancing_live_activation(mode, action_damping_mode):
    nominal = rotation_matrix(np.radians((60., 0., 0.)))
    current_action = np.radians((0., 4.5, 0.))
    future = tuple(np.r_[np.zeros(3), np.radians(a), -1.] for a in (
        (1., 0., 4.), (0., -3., 1.), (2., 1., -2.),
    ))
    tolerance, captured = _capture_runtime(
        nominal, current_action, mode, future, action_damping_mode=action_damping_mode,
    )
    oracle = RotationalToleranceState(
        frame=box_tolerance_frame(nominal), action_damping_mode=action_damping_mode,
    )
    tasks = captured['options']['horizon_tasks']
    steps = captured['options']['horizon_release_steps']
    targets = captured['options']['horizon_targets']
    first_activation = None
    for i, action in enumerate((current_action, *(a[3:6] for a in future))):
        nominal = rotation_matrix(action) @ nominal
        if mode == TOLERANCE_FRAME_MODE_REALTIME_NOMINAL:
            oracle.frame = box_tolerance_frame(nominal)
        oracle.update_intent(action, .1, nominal_rotation=nominal)
        np.testing.assert_allclose(targets[i].rotation, nominal, atol=1e-12)
        np.testing.assert_allclose(steps[i].tolerance_frame, oracle.frame, atol=1e-12)
        np.testing.assert_allclose(
            [task.ema_nominal_action for task in tasks[i][3:]],
            oracle.action_damping_activation, atol=1e-12,
        )
        if i == 0:
            first_activation = oracle.action_damping_activation
    np.testing.assert_allclose(tolerance.action_damping_activation, first_activation, atol=1e-12)


@pytest.mark.parametrize('mode', (TOLERANCE_FRAME_MODE_STAGE_ENDPOINT, TOLERANCE_FRAME_MODE_REALTIME_NOMINAL))
def test_ui_action_samples_the_same_cycle_axes_as_shared_runtime(mode):
    from tasktol.teleop.app import _apply_target_action
    nominal = rotation_matrix(np.radians((60., 0., 0.)))
    target = TargetPose(np.zeros(3), nominal.copy())
    tolerance = RotationalToleranceState(frame=box_tolerance_frame(nominal))
    action = np.r_[np.zeros(3), np.radians((0., 4.5, 0.))]
    _apply_target_action(
        target, action, np.ones(6, dtype=bool), tolerance, tolerance_frame_mode=mode,
    )
    frame = box_tolerance_frame(target.rotation) if mode == TOLERANCE_FRAME_MODE_REALTIME_NOMINAL else box_tolerance_frame(nominal)
    np.testing.assert_allclose(tolerance.frame, frame, atol=1e-12)
    basis = np.column_stack((frame[:, 0], target.rotation[:, 1], frame[:, 2]))
    np.testing.assert_allclose(basis @ tolerance._instant_action[0], action[3:6], atol=1e-12)


@pytest.mark.parametrize('weight', (0., 10.))
def test_real_ipopt_enforces_only_rx_tolerance_after_noncommuting_motion(weight):
    model = load_scene_model('Blocks', 'panda')
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, nominal = ee_pose(data, handles)
    controller = IpoptIK(model, handles, IpoptSettings(max_iterations=100, max_cpu_time_s=2.))
    controller.set_loss_profile('delta_q_squared_ema_release', np.array((1., weight)))
    frame = box_tolerance_frame(nominal)
    mask = np.array((True, False, False))
    tolerance = RotationalToleranceState(frame=frame, raw_tolerance_frame=frame, ranged=mask)
    release = RotationReleaseState(rotation_for_joint=lambda q: controller.kinematics.evaluate(q).rotation)
    release.begin_stage('pre', optimized_rotation=nominal, nominal_rotation=nominal)
    # First let the real solver accept an Rx offset; seed FK and solver history
    # from that same accepted command before the next nominal action.
    initial = _cycle(release, nominal, mask, frame)
    desired = rotation_from_tolerance_coordinates(nominal, frame, np.radians((15., 0., 0.)))
    command, diagnostics = controller.solve(data, TargetPose(position, desired), np.ones(6, dtype=bool))
    assert diagnostics.feasible, diagnostics.status
    release.commit(command, initial)
    np.testing.assert_allclose(
        initial.stage_relative_coordinates(release.accepted_rotation),
        np.radians((15., 0., 0.)), atol=controller.settings.rotation_tolerance,
    )
    data.qpos[handles.qpos_ids] = command
    mujoco.mj_forward(model, data)
    action = np.r_[np.zeros(3), frame @ np.radians((0., 4.5, 0.)), -1.]
    position, advanced = advance_reference_pose(
        position, nominal, action, tolerance=tolerance, dt=.1,
        tolerance_frame_mode=TOLERANCE_FRAME_MODE_STAGE_ENDPOINT,
    )
    _, diagnostics, _, _, step = solve_stage_relative_target(
        controller, data, TargetPose(position, advanced), tolerance, release,
        np.ones(6, dtype=bool), tolerance_frame_mode=TOLERANCE_FRAME_MODE_STAGE_ENDPOINT,
    )
    assert diagnostics.feasible, diagnostics.status
    coordinates = step.stage_relative_coordinates(release.accepted_rotation)
    assert np.max(np.abs(coordinates[1:])) <= controller.settings.rotation_tolerance
    assert abs(coordinates[0]) <= np.radians(30.) + controller.settings.rotation_tolerance


def test_stage_switch_resets_ema_and_preserves_boundary_pose():
    state = RotationalToleranceState(ranged=np.array((True, False, False)))
    state.configure_stage(0, np.eye(3), np.eye(3), np.radians((30., 0., 0.)), stage_key=('task', 0))
    for _ in range(20):
        state.update_intent(np.radians((4.5, 0., 0.)), .1)
    assert state.nominal_action_ema[0] > .99
    release = _released((True, False, False))
    boundary = release.accepted_rotation.copy()
    for phase in (1, 2):
        state.configure_stage(phase, np.eye(3), np.eye(3), np.radians((30., 0., 0.)), stage_key=('task', phase))
        np.testing.assert_array_equal(state.nominal_action_ema, 0.)
        release.begin_stage(phase, optimized_rotation=boundary, nominal_rotation=np.eye(3))
        step = _cycle(release, np.eye(3), (phase == 2, False, False))
        np.testing.assert_allclose(step.stage_reference_rotation(), boundary, atol=1e-12)


@pytest.mark.parametrize("tilt", (-30., 30.))
def test_app_spin_does_not_activate_yaw_and_exec_keeps_orthogonal_components(tilt):
    nominal = rotation_matrix(np.radians((tilt, 0., 0.)))
    spin = nominal[:, 1] * np.radians(4.)
    state = RotationalToleranceState()
    advance_reference_pose(np.zeros(3), nominal, np.r_[np.zeros(3), spin], tolerance=state, dt=.1)
    np.testing.assert_allclose(state._instant_action[0], np.radians((0., 4., 0.)), atol=1e-12)
    np.testing.assert_allclose(state.action_damping_activation, (0., 1., 0.))
    state.active_stage = 2
    state.update_intent(spin, .1, nominal_rotation=nominal)
    np.testing.assert_allclose(state._instant_action[2], spin, atol=1e-12)
    assert state.action_damping_activation[2] > 0.
    state.update_intent(spin, .1, nominal_rotation=rotation_matrix(np.radians((80., 0., 0.))))
    np.testing.assert_array_equal(state.action_damping_activation, np.zeros(3))


@pytest.mark.parametrize("phase", ("app", "exec"))
def test_chart_difference_has_no_spurious_y_damping(phase):
    release = RotationReleaseState()
    release.begin_stage(phase, optimized_rotation=np.eye(3), nominal_rotation=np.eye(3))
    mask = np.ones(3, bool)
    release.commit(rotation_matrix(np.radians((0., 0., 20.))), _cycle(release, np.eye(3), mask))
    step = _cycle(release, np.eye(3), mask)
    q = np.radians((10., 0., 0.))
    np.testing.assert_allclose(
        step.incremental_release_coordinates(rotation_matrix(q)), np.radians((10., 0., -20.)), atol=1e-12,
    )
    assert _objective(step, (0., 1., 0.), 10.).evaluate(q) == pytest.approx(0., abs=1e-25)


@pytest.mark.parametrize("recover, expected", [(False, -10.), (True, -20.)])
def test_damping_clips_to_final_asymmetric_box_after_recovery(recover, expected):
    release = RotationReleaseState(allow_bound_contraction_recovery=recover)
    release.begin_stage("exec", optimized_rotation=np.eye(3), nominal_rotation=np.eye(3))
    mask = np.array((False, False, True))
    release.commit(rotation_matrix(np.radians((0., 0., -20.))), _cycle(release, np.eye(3), mask))
    step = release.prepare_cycle(
        np.eye(3), np.eye(3), mask, np.radians((0., 0., -10.)), np.radians((0., 0., 3.)),
    )
    assert not step.release_loss_baseline.flags.writeable
    np.testing.assert_allclose(step.effective_box_baseline_error, np.radians((0., 0., -20.)))
    np.testing.assert_allclose(step.release_loss_baseline, np.radians((0., 0., expected)))
    assert _objective(step, (1., 1., 1.), 10.).evaluate(np.radians((0., 0., expected))) < 1e-24


@pytest.mark.parametrize("phase", ("app", "exec"))
def test_nonzero_carry_objective_gradient_matches_finite_differences(phase):
    from tasktol.geometry import stage_tolerance_rotation

    model = load_scene_model('Blocks', 'panda')
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    controller = IpoptIK(model, handles)
    q = data.qpos[handles.qpos_ids].copy()
    _, nominal = ee_pose(data, handles)
    frame = box_tolerance_frame(nominal)
    release = RotationReleaseState()
    release.begin_stage(phase, optimized_rotation=nominal, nominal_rotation=nominal)
    mask = np.ones(3, bool)
    accepted = stage_tolerance_rotation(nominal, frame, np.radians((4., -7., 20.)), phase=phase)
    release.commit(accepted, _cycle(release, nominal, mask, frame))
    step = _cycle(release, nominal, mask, frame)
    objective = _objective(step, (.2, .5, .9), 10.)
    objective.kinematics = controller.kinematics
    objective.motion = MotionState(q, q, q)
    gradient = objective.gradient(q, 1e-7, handles.joint_lower, handles.joint_upper)
    numerical = [(objective.evaluate(q + h) - objective.evaluate(q - h)) / 2e-6
                 for h in 1e-6 * np.eye(len(q))]
    np.testing.assert_allclose(gradient, numerical, atol=1e-7, rtol=1e-6)
