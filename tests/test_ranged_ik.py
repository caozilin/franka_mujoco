"""Dependency-free numerical regression checks for the local RangedIK port."""

from __future__ import annotations

import numpy as np
import mujoco

from tasktol.control.ranged_ik import AxisTask, RangedIK, TaskKind
from tasktol.control.ranged_ik.losses import (
    groove,
    groove_derivative,
    swamp,
    wall,
)
from tasktol.control.ranged_ik.objective import ObjectiveSettings
from tasktol.control.ranged_ik.solver import PANOCSolver
from tasktol.control.ranged_ik.types import LossParameters, OptimizerSettings
from tasktol.config import FRANKA_HOME_Q, SCENE_PATH
from tasktol.control.dls import NullspaceIK, TargetPose
from tasktol.control.impedance import OperationalSpaceImpedance
from tasktol.geometry import (
    axis_angle_matrix,
    rotation_matrix,
    rotation_vector,
    update_target,
)
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.loader import load_scene_model
from tasktol.benchmark.metrics import (
    EvaluationRecorder,
    MultiRateEvaluationRecorder,
    interpolate_pose_reference,
)
from tasktol.teleop.recording import TrajectoryRecorder
from tasktol.simulation.scenes import SceneManager


def test_losses() -> None:
    parameters = LossParameters(a1=2.0, n=20)
    # Equation (7)'s calibration places 95% of the wall height at the bound.
    assert np.isclose(wall(1.0, -1.0, 1.0, parameters), 1.9, atol=2e-6)
    assert groove(0.0, 0.0, parameters) < groove(0.3, 0.0, parameters)
    values = swamp(np.array((-0.5, 0.0, 0.5)), -1.0, 1.0, parameters)
    assert np.ptp(values) < 1e-5, values


def test_open_panoc_lbfgs_and_lipschitz_ports() -> None:
    """Regression cases copied from the upstream lbfgs 0.2 documentation."""
    solver = PANOCSolver()
    # The crate documentation's rejection example configures this value to 1e-4
    # (PANOCCache itself uses 1e-8, which the production solver retains).
    solver._CBFGS_EPSILON = 1e-4
    s_history: list[np.ndarray] = []
    y_history: list[np.ndarray] = []
    rho_history: list[float] = []
    old_g, old_x, accepted = solver._lbfgs_update(
        np.zeros(3), np.zeros(3), None, None, s_history, y_history, rho_history
    )
    assert accepted
    # This pair is rejected by Li--Fukushima's C-BFGS condition upstream.
    old_g_after, old_x_after, accepted = solver._lbfgs_update(
        np.array((-0.838, 0.260, 0.479)), np.array((-0.5, 0.6, -1.2)),
        old_g, old_x, s_history, y_history, rho_history,
    )
    assert not accepted
    assert np.array_equal(old_g_after, old_g)
    assert np.array_equal(old_x_after, old_x)
    # The next reference pair is accepted and yields the documented H*g.
    old_g, old_x, accepted = solver._lbfgs_update(
        np.array((-0.5, 0.6, -1.2)), np.array((0.1, 0.2, -0.3)),
        old_g_after, old_x_after, s_history, y_history, rho_history,
    )
    assert accepted
    direction = solver._lbfgs_apply(np.array((-3.1, 1.5, 2.1)), s_history, y_history, rho_history)
    assert np.allclose(direction, (-1.100601247872944, -0.086568349404424, 0.948633011911515), atol=1e-12)

    class Quadratic:
        def evaluate(self, q: np.ndarray, include_breakdown: bool = False):
            value = 5.0 * float(q[0] ** 2)
            return (value, {}) if include_breakdown else value

    objective = Quadratic()
    q = np.array((1.0,))
    gradient = np.array((10.0,))
    gamma, lip, _, _, _, changed = solver._update_lipschitz(
        objective, q, 5.0, gradient, 9.5, 0.1, np.array((-100.0,)), np.array((100.0,))
    )
    assert changed and lip > 0.1 and gamma < 9.5


def test_task_objective_is_zero_based() -> None:
    """Task parts are now already shifted to their theoretical minima."""
    from tasktol.control.ranged_ik.objective import ObjectiveSettings, RangedObjective

    settings = ObjectiveSettings.reference_defaults()
    parts = {
        **{f"pose_{index}_specific": 0.0 for index in range(6)},
        "velocity": 0.0,
        "acceleration": 0.0,
        "jerk": 0.0,
        "joint_limits": 0.0,
        "manipulability": 0.0,
        "self_collision": 0.0,
    }
    # Call the method without a kinematics instance: it depends only on settings.
    breakdown = RangedObjective.penalty_breakdown(type("DiagnosticObjective", (), {"settings": settings})(), parts)
    assert all(np.isclose(value, 0.0) for value in breakdown.values()), breakdown


def test_tolerance_loss_has_its_own_weighted_chart_term() -> None:
    from tasktol.control.ranged_ik.objective import RangedObjective

    parts = {
        "pose_5_flat_range": 2.0,
        "pose_5_instantaneous_release": 3.0,
        "velocity": 4.0,
    }
    breakdown = RangedObjective.penalty_breakdown(
        type("DiagnosticObjective", (), {})(), parts,
    )
    assert breakdown["Pose tracking"] == 2.0
    assert breakdown["Tolerance loss"] == 3.0
    assert breakdown["Motion smoothness"] == 4.0


def test_ranged_objective_uses_standard_joint_jerk_difference() -> None:
    from tasktol.control.ranged_ik.objective import joint_jerk_step

    # A quadratic position sequence has constant acceleration and zero jerk.
    # This catches the former q[t] - 2*q[t-1] + q[t-3] expression.
    assert joint_jerk_step(
        np.full(7, 9.0),
        np.full(7, 4.0),
        np.full(7, 1.0),
        np.zeros(7),
    ) == 0.0

    q = np.array((0.7, -0.2, 0.5))
    q1 = np.array((0.4, -0.1, 0.2))
    q2 = np.array((0.2, 0.0, 0.1))
    q3 = np.array((0.1, 0.1, -0.1))
    expected = np.linalg.norm(q - 3.0 * q1 + 3.0 * q2 - q3)
    assert np.isclose(joint_jerk_step(q, q1, q2, q3), expected)


def test_symmetric_tolerance_penalty_uses_instant_action_and_ema_memory() -> None:
    """EMA changes only tolerance cost and cannot delay a fresh command."""
    from tasktol.control.ranged_ik.objective import (
        MotionState,
        RangedObjective,
    )

    objective = RangedObjective(
        None,
        TargetPose(np.zeros(3), np.eye(3)),
        np.ones(6, dtype=bool),
        MotionState(np.zeros(1), np.zeros(1), np.zeros(1)),
        ObjectiveSettings(),
        dynamic_tolerance_penalty=True,
    )
    idle = AxisTask(
        TaskKind.FLAT_RANGE,
        lower=-0.5,
        upper=0.5,
    )
    remembered = AxisTask(
        TaskKind.FLAT_RANGE,
        lower=-0.5,
        upper=0.5,
        preference_weight=0.6,
    )
    fresh = AxisTask(
        TaskKind.FLAT_RANGE,
        lower=-0.5,
        upper=0.5,
        preference_weight=0.1,
        instantaneous_activity=1.0,
    )
    idle_loss, _, idle_weight = objective._instantaneous_release_loss(0.1, idle)
    remembered_loss, _, remembered_weight = objective._instantaneous_release_loss(
        0.1, remembered,
    )
    fresh_loss, _, fresh_weight = objective._instantaneous_release_loss(0.1, fresh)
    assert 0.0 < idle_weight < remembered_weight < fresh_weight
    assert idle_loss < remembered_loss < fresh_loss
    assert np.isclose(
        fresh_weight,
        objective.settings.tolerance_ema_offset
        + objective.settings.tolerance_ema_gain,
    )
    expected_specific_loss = float(
        groove(0.1, 0.0, objective.groove_loss)
    ) + 1.0
    expected_specific_derivative = float(
        groove_derivative(0.1, 0.0, objective.groove_loss)
    )
    assert np.isclose(fresh_loss, expected_specific_loss)
    assert np.isclose(
        objective._instantaneous_release_loss(0.1, fresh)[1],
        expected_specific_derivative,
    )
    holding = AxisTask(
        TaskKind.FLAT_RANGE,
        lower=-0.5,
        upper=0.5,
        instantaneous_release_goal=0.2,
    )
    hold_loss, hold_derivative, _ = objective._instantaneous_release_loss(
        0.2, holding,
    )
    centre_loss, _, _ = objective._instantaneous_release_loss(0.0, holding)
    assert hold_loss == 0.0
    assert hold_derivative == 0.0
    assert centre_loss > 0.0


def test_symmetric_tolerance_penalty_matches_specific_loss_at_same_error() -> None:
    from tasktol.control.ranged_ik.objective import MotionState, RangedObjective

    objective = RangedObjective(
        None,
        TargetPose(np.zeros(3), np.eye(3)),
        np.ones(6, dtype=bool),
        MotionState(np.zeros(1), np.zeros(1), np.zeros(1)),
        ObjectiveSettings(),
        dynamic_tolerance_penalty=True,
    )
    narrow = AxisTask(TaskKind.FLAT_RANGE, lower=-0.2, upper=0.2)
    wide = AxisTask(TaskKind.FLAT_RANGE, lower=-1.0, upper=1.0)
    narrow_loss, narrow_derivative, _ = objective._instantaneous_release_loss(
        0.1, narrow,
    )
    wide_loss, wide_derivative, _ = objective._instantaneous_release_loss(0.1, wide)
    assert np.isclose(narrow_loss, wide_loss)
    assert np.isclose(narrow_derivative, wide_derivative)
    epsilon = 1e-7
    loss_plus = objective._instantaneous_release_loss(0.1 + epsilon, narrow)[0]
    loss_minus = objective._instantaneous_release_loss(0.1 - epsilon, narrow)[0]
    assert np.isclose(
        narrow_derivative,
        (loss_plus - loss_minus) / (2.0 * epsilon),
        rtol=1e-7,
    )


def test_rangedik_uses_absolute_bounds_without_double_subtraction() -> None:
    controller = object.__new__(RangedIK)
    controller._axis_tasks = [None] * 6
    controller._axis_tasks[3] = AxisTask(
        TaskKind.FLAT_RANGE,
        # Legacy per-cycle interval at x=+15 deg for tau=30 deg.
        lower=np.radians(-45.0),
        upper=np.radians(15.0),
        # RangedIK must instead constrain its already-absolute pose error.
        absolute_lower=np.radians(-30.0),
        absolute_upper=np.radians(30.0),
    )
    task = controller._resolve_axis_tasks(np.ones(6, dtype=bool))[3]
    assert np.isclose(task.lower, np.radians(-30.0))
    assert np.isclose(task.upper, np.radians(30.0))


def test_tolerance_record_uses_fixed_stage_target() -> None:
    from types import SimpleNamespace

    from tasktol.benchmark.environment import MuJoCoVLABenchmarkEnvironment
    from tasktol.tolerance.state import RotationalToleranceState

    environment = object.__new__(MuJoCoVLABenchmarkEnvironment)
    environment.config = SimpleNamespace(tolerance_mode="test")
    environment._rotational_tolerance = RotationalToleranceState()
    environment.target = TargetPose(
        np.zeros(3),
        rotation_matrix(np.array((0.0, 0.0, 0.20))),
    )
    environment._instantaneous_rotation_target = rotation_matrix(
        np.array((0.0, 0.0, 0.10)),
    )
    measured = rotation_matrix(np.array((0.0, 0.0, 0.05)))
    record = environment._tolerance_frame_record(
        SimpleNamespace(key="pregrasp"),
        measured,
        np.zeros(3),
    )
    # Task error uses actual versus the fixed stage target (identity here),
    # never either moving target. Those comparisons have distinct keys.
    assert np.isclose(record["actual_task_error_rad"][2], 0.05)
    assert np.isclose(record["boundary_error_rad"][2], 0.05)
    assert np.isclose(record["controller_target_error_rad"][2], 0.05)
    assert np.isclose(record["nominal_task_error_rad"][2], -0.15)


def test_batched_self_collision_matches_scalar_geometry() -> None:
    from tasktol.control.ranged_ik.objective import RangedObjective

    rng = np.random.default_rng(42)
    points = np.cumsum(rng.normal(size=(8, 3)), axis=0)
    batched = RangedObjective._segment_distances(points)
    scalar = np.array([
        RangedObjective._segment_distance(points[first], points[first + 1], points[second], points[second + 1])
        for first in range(6)
        for second in range(first + 2, 7)
    ])
    assert np.allclose(batched, scalar, atol=1e-12), (batched, scalar)


def test_base_frame_rotation_toggle() -> None:
    rotation = axis_angle_matrix(np.array((0.0, 0.0, 1.0)), 0.4)
    position = np.zeros(3)
    active = np.ones(6, dtype=bool)
    _, tool_rotation = update_target(position, rotation, {"q"}, active, 0.1, rotation_in_base=False)
    _, base_rotation = update_target(position, rotation, {"q"}, active, 0.1, rotation_in_base=True)
    assert not np.allclose(tool_rotation, base_rotation)
    assert np.allclose(tool_rotation @ tool_rotation.T, np.eye(3), atol=1e-12)
    assert np.allclose(base_rotation @ base_rotation.T, np.eye(3), atol=1e-12)


def test_evaluation_and_trajectory_recording() -> None:
    evaluator = EvaluationRecorder()
    evaluator.start()
    assert evaluator.recording
    idle = evaluator.sample(np.zeros(3), np.eye(3), np.zeros(3), np.eye(3), np.zeros(7), 0.1, 0.1, commanded=False)
    assert idle.samples == 1
    summary = evaluator.sample(np.zeros(3), np.eye(3), np.array((0.02, 0.0, 0.0)), np.eye(3), np.zeros(7), 0.1, 0.1, commanded=True)
    assert summary.samples == 2 and summary.exceed_tolerances == 1
    evaluator.stop()
    assert not evaluator.recording
    assert evaluator.summary == summary
    evaluator.start()
    assert evaluator.recording and evaluator.summary.samples == 0
    evaluator.stop()

    trajectory = TrajectoryRecorder()
    assert trajectory.toggle_recording()
    raw_action = np.array((0.01, 0.02, 0.03, 0.1, 0.2, 0.3))
    trajectory.append(raw_action, True, False)
    assert not trajectory.toggle_recording()
    assert trajectory.start_playback()
    step = trajectory.next_step()
    assert step is not None and step.gripper_closed and np.array_equal(step.action, raw_action)
    assert trajectory.next_step() is None and not trajectory.playing


def test_evaluation_uses_physics_timestep() -> None:
    evaluator = EvaluationRecorder()
    assert evaluator.toggle()
    zeros = np.zeros(3)
    identity = np.eye(3)
    evaluator.sample(
        zeros, identity, zeros, identity, np.zeros(7), 0.1, 0.001,
        commanded=True,
    )
    summary = evaluator.sample(
        zeros, identity, zeros, identity,
        np.array((0.001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
        0.1,
        0.001,
        commanded=True,
    )
    assert summary.samples == 2
    assert np.isclose(summary.mean_joint_velocity_rad_s, 0.5)
    assert np.isclose(summary.mean_joint_acceleration_rad_s2, 500.0)
    assert np.isclose(summary.mean_joint_jerk_rad_s3, 500_000.0)


def test_cartesian_reference_interpolation() -> None:
    start_position = np.zeros(3)
    goal_position = np.array((0.1, -0.2, 0.3))
    start_rotation = np.eye(3)
    goal_rotation = rotation_matrix(np.array((0.0, 0.0, 0.4)))
    position, rotation = interpolate_pose_reference(
        start_position,
        start_rotation,
        goal_position,
        goal_rotation,
        0.25,
    )
    assert np.allclose(position, 0.25 * goal_position)
    assert np.allclose(
        rotation_vector(start_rotation.T @ rotation),
        np.array((0.0, 0.0, 0.1)),
        atol=1e-12,
    )


def test_multirate_evaluation_is_controller_independent() -> None:
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    mujoco.mj_forward(model, data)
    position, rotation = ee_pose(data, handles)
    evaluator = MultiRateEvaluationRecorder(model, handles, 0.1)
    evaluator.start()
    evaluator.begin_control_interval(
        position, rotation, position, rotation,
        data.qpos[handles.qpos_ids],
    )
    physics_steps = round(0.1 / float(model.opt.timestep))
    for index in range(physics_steps):
        evaluator.sample_physics(
            data, (index + 1) / physics_steps, commanded=True,
        )
    summary = evaluator.summary
    assert summary.optimized_10hz.samples == 1
    assert summary.actual_10hz.samples == 1
    assert summary.actual_100hz.samples == physics_steps // 10
    assert summary.filtered_100hz.samples == physics_steps // 10
    assert summary.actual_1khz.samples == physics_steps
    assert np.isclose(summary.optimized_10hz.mean_position_error_m, 0.0)
    assert np.isclose(summary.actual_10hz.mean_position_error_m, 0.0)
    assert np.isclose(summary.actual_100hz.mean_position_error_m, 0.0)
    assert np.isclose(summary.filtered_100hz.mean_position_error_m, 0.0)
    assert np.isclose(summary.actual_1khz.mean_position_error_m, 0.0)


def test_joint_movement_uses_common_point_one_second_scale() -> None:
    zeros = np.zeros(3)
    identity = np.eye(3)
    q0 = np.zeros(7)
    q1 = q0.copy()
    q1[0] = 0.1
    recorder_10hz = EvaluationRecorder(movement_time_scale_s=0.1)
    recorder_10hz.start()
    recorder_10hz.sample(
        zeros, identity, zeros, identity, q0, 0.0, 0.1, commanded=True,
    )
    summary_10hz = recorder_10hz.sample(
        zeros, identity, zeros, identity, q1, 0.0, 0.1, commanded=True,
    )
    recorder_100hz = EvaluationRecorder(movement_time_scale_s=0.1)
    recorder_100hz.start()
    for index in range(11):
        q = q0.copy()
        q[0] = 0.01 * index
        summary_100hz = recorder_100hz.sample(
            zeros, identity, zeros, identity, q, 0.0, 0.01,
            commanded=True,
        )
    assert np.isclose(summary_10hz.mean_joint_movement_rad, 0.1)
    assert np.isclose(summary_100hz.mean_joint_movement_rad, 0.1)


def test_panda_solver() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    active = np.ones(6, dtype=bool)
    controller = RangedIK(model, handles, OptimizerSettings(max_iterations=4, max_time_s=1.0))
    q_star, diagnostics = controller.solve(data, TargetPose(position, rotation), active)
    assert np.all(np.isfinite(q_star))
    assert np.all(q_star >= handles.joint_lower)
    assert np.all(q_star <= handles.joint_upper)
    assert np.isfinite(diagnostics.cost)
    assert diagnostics.manipulability is not None and diagnostics.manipulability > 0.0

    # Traditional DLS can sample the exact same objective without invoking
    # the optimizer; this supplies meaningful UI bars in comparison mode.
    sampled = controller.evaluate_objective(q_star, TargetPose(position, rotation), active)
    assert sampled.controller_mode == "dls" and sampled.iterations == 0
    assert np.isfinite(sampled.cost)

    # A released X axis must have no pose-loss dependence on the X target.
    released_x = np.array((False, True, True, True, True, True))
    target_a = TargetPose(position.copy(), rotation.copy())
    target_b = TargetPose(position + np.array((0.15, 0.0, 0.0)), rotation.copy())
    controller_a = RangedIK(model, handles, OptimizerSettings(max_iterations=4, max_time_s=1.0))
    controller_b = RangedIK(model, handles, OptimizerSettings(max_iterations=4, max_time_s=1.0))
    q_a, _ = controller_a.solve(data, target_a, released_x)
    q_b, _ = controller_b.solve(data, target_b, released_x)
    assert np.allclose(q_a, q_b, atol=1e-7)

    # A Cartesian tolerance is a real ranged-goal task, not a special-case
    # discontinuous dead zone.
    controller_a.set_axis_task(0, AxisTask(TaskKind.PREFERRED_RANGE, lower=-0.02, upper=0.02, goal=0.0))
    q_c, diag_c = controller_a.solve(data, target_b, active)
    assert np.all(np.isfinite(q_c))
    assert any("preferred_range" in name for name in diag_c.task_costs)


def test_specific_counterfactual_does_not_advance_live_solver_state() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    active = np.ones(6, dtype=bool)
    controller = RangedIK(
        model, handles,
        OptimizerSettings(max_iterations=4, max_time_s=1.0),
    )
    controller.set_axis_task(
        5, AxisTask(TaskKind.FLAT_RANGE, lower=-0.3, upper=0.3),
    )
    target = TargetPose(position, rotation)
    controller.solve(data, target, active)
    saved = tuple(
        None if value is None else value.copy()
        for value in (
            controller._xopt,
            controller._previous_state,
            controller._previous_state2,
        )
    )
    q_specific, diagnostics = controller.solve_specific_counterfactual(
        data, target, active, rotation,
    )
    assert np.all(np.isfinite(q_specific))
    assert diagnostics.controller_mode == "ranged"
    for actual, expected in zip(
        (
            controller._xopt,
            controller._previous_state,
            controller._previous_state2,
        ),
        saved,
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)
    assert controller._axis_tasks[5] is not None
    assert controller._axis_tasks[5].kind is TaskKind.FLAT_RANGE


def test_one_sided_step_tolerance() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = RangedIK(model, handles)
    controller.set_axis_task(3, AxisTask(
        TaskKind.FLAT_RANGE,
        lower=0.0,
        upper=np.pi / 2.0,
    ))
    active = np.array((True, True, True, False, False, False))
    def cost_for_step(step: float) -> float:
        # At Home, this target construction makes the evaluated candidate's
        # fixed-frame single-step error equal to ``step`` about Rx.
        target = TargetPose(
            position.copy(),
            rotation @ rotation_matrix(np.array((-step, 0.0, 0.0))),
        )
        diagnostics = controller.evaluate_objective(
            data.qpos[handles.qpos_ids], target, active,
            tolerance_rotation=rotation,
        )
        return diagnostics.task_costs["pose_3_flat_range"]

    # Holding and every inward step are equally valid; only a newly proposed
    # outward step receives loss. Existing out-of-range magnitude is absent.
    assert cost_for_step(0.0) == 0.0
    assert cost_for_step(0.10) == 0.0
    assert 0.0 < cost_for_step(-0.10) < 10.0


def test_direct_objective_weights() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    controller = RangedIK(model, find_handles(model), objective_settings=ObjectiveSettings.reference_defaults())
    controller.set_objective_weights(np.array((100.0, 20.0, 2.1, 1.5, 0.9, 0.4, 5.0, 0.06)))
    weights = controller.objective_settings
    assert weights.position_weight == 100.0 and weights.rotation_weight == 20.0
    assert np.isclose(weights.velocity_weight, 2.1) and np.isclose(weights.acceleration_weight, 1.5)
    assert np.isclose(weights.manipulability_weight, 5.0) and np.isclose(weights.self_collision_weight, 0.06)


def test_operational_space_impedance() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = OperationalSpaceImpedance(model, handles)
    original_gain = model.actuator_gainprm[handles.actuator_ids].copy()
    controller.set_enabled(True)
    torque, diagnostics = controller.torque(data, TargetPose(position, rotation), np.ones(6, dtype=bool))
    assert np.all(np.isfinite(torque)) and np.all(np.abs(torque) <= controller._TORQUE_LIMITS)
    assert diagnostics.controller_mode == "impedance" and diagnostics.sigma_min > 0.0
    controller.set_enabled(False)
    assert np.array_equal(model.actuator_gainprm[handles.actuator_ids], original_gain)


def test_hierarchical_nullspace_tasks() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = NullspaceIK(model, handles)

    # At a fully constrained Home target, the posture-only secondary task is
    # already satisfied and therefore produces no null-space motion.
    velocity, diagnostics = controller.solve(data, TargetPose(position, rotation), np.ones(6, dtype=bool))
    assert np.isclose(diagnostics.nullspace_speed, 0.0, atol=1e-12)
    assert np.linalg.norm(controller._full_jacobian(data) @ velocity) < 1e-10
    assert np.isfinite(controller._collision_cost(data.qpos[handles.qpos_ids]))

    # Releasing every Cartesian row expands the null space to joint space, but
    # Home remains stationary because the sole secondary task is satisfied.
    released_velocity, released_diagnostics = controller.solve(data, TargetPose(position, rotation), np.zeros(6, dtype=bool))
    assert released_diagnostics.sigma_min is None
    assert np.isclose(released_diagnostics.nullspace_speed, 0.0, atol=1e-12)
    assert np.all(np.isfinite(released_velocity))


def test_object_only_scene_switching() -> None:
    combined = load_scene_model("Ball + Paper Placement")
    blocks = load_scene_model("Blocks")
    assert mujoco.mj_name2id(
        combined, mujoco.mjtObj.mjOBJ_GEOM, "teleop_cube_geom",
    ) < 0
    assert mujoco.mj_name2id(
        combined, mujoco.mjtObj.mjOBJ_GEOM, "teleop_ball_geom",
    ) >= 0
    assert mujoco.mj_name2id(
        blocks, mujoco.mjtObj.mjOBJ_GEOM, "teleop_cube_geom",
    ) >= 0


if __name__ == "__main__":
    test_losses()
    test_open_panoc_lbfgs_and_lipschitz_ports()
    test_task_objective_is_zero_based()
    test_ranged_objective_uses_standard_joint_jerk_difference()
    test_batched_self_collision_matches_scalar_geometry()
    test_base_frame_rotation_toggle()
    test_evaluation_and_trajectory_recording()
    test_direct_objective_weights()
    test_operational_space_impedance()
    test_hierarchical_nullspace_tasks()
    test_object_only_scene_switching()
    test_one_sided_step_tolerance()
    test_panda_solver()
    test_specific_counterfactual_does_not_advance_live_solver_state()
    print("RangedIK loss and Panda solver checks passed")
