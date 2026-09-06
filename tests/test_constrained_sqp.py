from __future__ import annotations

import mujoco
import numpy as np

from tasktol.control.constrained_sqp import (
    ConstrainedSQPIK,
    RotationReleaseStep,
    SQPSettings,
)
from tasktol.control.constrained_sqp.qp import SmallActiveSetQP
from tasktol.control.constrained_sqp.solver import (
    ConstraintValues,
    FullSpaceSQPSolver,
)
from tasktol.config import scaled_solver_time_budget, TELEOP_DT
from tasktol.control.dls import NullspaceIK, TargetPose
from tasktol.control.ranged_ik import AxisTask, RangedIK, TaskKind
from tasktol.control.ranged_ik.types import OptimizerSettings
from tasktol.control.ranged_ik.objective import (
    MotionState,
    ObjectiveSettings,
    RangedObjective,
    make_controller_objective,
)
from tasktol.geometry import (
    rotation_error_in_frame,
    rotation_from_tolerance_coordinates,
    rotation_matrix,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.tolerance.projection import (
    projected_release_target,
    stage_handoff_target,
)
from tasktol.tolerance.state import RotationalToleranceState
from tasktol.tolerance.release_state import RotationReleaseState


def _home():
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    return model, data, handles, position, rotation


def test_solver_time_budget_tracks_speed_scale() -> None:
    assert scaled_solver_time_budget(0.095, 1.0) == 0.095
    assert scaled_solver_time_budget(0.095, 2.0) == 0.0475
    assert scaled_solver_time_budget(0.095, 0.5) == 0.19
    assert np.isinf(scaled_solver_time_budget(float("inf"), 5.0))


def test_small_active_set_qp_handles_equalities_and_bounds() -> None:
    # min 0.5 ||x||^2, x0+x1=1, x0>=0.8 -> (0.8, 0.2)
    solver = SmallActiveSetQP()
    result = solver.solve(
        np.eye(2),
        np.zeros(2),
        np.array(((1.0, 1.0),)),
        np.array((1.0,)),
        np.array(((-1.0, 0.0),)),
        np.array((-0.8,)),
    )
    assert result.success, result.status
    np.testing.assert_allclose(result.step, (0.8, 0.2), atol=1e-9)


def test_box_qp_path_satisfies_projected_kkt_conditions() -> None:
    solver = SmallActiveSetQP()
    hessian = np.array(((3.0, 1.0), (1.0, 2.0)))
    gradient = np.array((-4.0, 1.0))
    lower = np.array((-0.2, -0.3))
    upper = np.array((0.8, 0.4))
    result = solver.solve_box(
        hessian, gradient, lower, upper, tolerance=1e-9,
    )
    assert result.success, result.status
    projected = result.step - np.clip(
        result.step - (hessian @ result.step + gradient), lower, upper,
    )
    assert np.linalg.norm(projected, ord=np.inf) <= 1e-7


def test_elastic_phase_one_reaches_a_hard_equality_over_bounded_steps() -> None:
    solver = FullSpaceSQPSolver(SQPSettings(
        max_iterations=10,
        max_time_s=2.0,
        trust_region=0.2,
        position_tolerance=1e-6,
    ))

    def objective(value: np.ndarray, breakdown: bool):
        cost = 0.0
        return (cost, {}) if breakdown else cost

    def constraints(value: np.ndarray) -> ConstraintValues:
        error = np.array((value[0] - 1.0,))
        return ConstraintValues(
            equality=error,
            inequality=np.empty(0),
            position_residual=abs(float(error[0])),
            rotation_residual=0.0,
            inequality_violation=0.0,
        )

    result = solver.solve(
        objective,
        constraints,
        np.array((0.0,)),
        np.array((-2.0,)),
        np.array((2.0,)),
        constraint_jacobian=lambda _q, _v: (
            np.ones((1, 1)), np.empty((0, 1)),
        ),
        objective_gradient=lambda _q: np.zeros(1),
        elastic_phase_one=True,
    )

    assert result.feasible, result.status
    np.testing.assert_allclose(result.q, (1.0,), atol=1e-6)


def test_analytic_pose_error_jacobian_matches_finite_difference() -> None:
    model, data, handles, _, _ = _home()
    controller = ConstrainedSQPIK(model, handles)
    q = data.qpos[handles.qpos_ids].copy() + np.array(
        (0.10, -0.05, 0.07, 0.03, -0.08, 0.05, -0.04),
    )
    state = controller.kinematics.evaluate(
        q,
        include_manipulability=False,
        include_link_points=False,
    )
    goal = state.rotation @ rotation_matrix(
        np.array((0.12, -0.08, 0.05)),
    )
    tolerance_frame = state.rotation @ rotation_matrix(
        np.array((-0.20, 0.15, 0.10)),
    )
    analytic = controller.kinematics.pose_error_jacobian(
        state, goal, tolerance_frame,
    )
    error = controller.kinematics.pose_error(
        state, state.position, goal, tolerance_frame,
    )
    numeric = np.empty_like(analytic)
    epsilon = 1e-7
    for index in range(q.size):
        probe = q.copy()
        probe[index] += epsilon
        probe_state = controller.kinematics.evaluate(
            probe,
            include_manipulability=False,
            include_link_points=False,
        )
        probe_error = controller.kinematics.pose_error(
            probe_state, state.position, goal, tolerance_frame,
        )
        numeric[:, index] = (probe_error - error) / epsilon
    np.testing.assert_allclose(analytic, numeric, atol=5e-8)


def test_all_specific_pose_keeps_so3_log_when_tolerance_frame_exists() -> None:
    model, data, handles, position, rotation = _home()
    controller = RangedIK(model, handles)
    q = data.qpos[handles.qpos_ids].copy() + np.array(
        (0.04, -0.03, 0.02, 0.01, -0.02, 0.03, -0.01),
    )
    target = TargetPose(
        position + np.array((0.002, -0.001, 0.003)),
        rotation @ rotation_matrix(np.array((0.12, -0.08, 0.05))),
    )
    frame = rotation @ rotation_matrix(np.array((-0.20, 0.15, 0.10)))
    active = np.ones(6, dtype=bool)
    strict = controller.evaluate_objective(
        q, target, active, tolerance_rotation=None,
    )
    framed = controller.evaluate_objective(
        q, target, active, tolerance_rotation=frame,
    )
    assert framed.cost == strict.cost
    assert framed.task_costs == strict.task_costs


def test_mask_011_runtime_specific_roll_uses_nominal_goal_in_stage_chart() -> None:
    model, data, handles, position, actual = _home()
    controller = ConstrainedSQPIK(model, handles)
    frame = rotation_matrix(np.array((0.0, 0.0, 0.41)))
    stage_target = actual.copy()
    nominal_coordinates = np.radians((17.0, 25.0, 38.0))
    raw_cycle_target = rotation_from_tolerance_coordinates(
        stage_target,
        frame,
        nominal_coordinates,
    )
    tolerance = RotationalToleranceState(
        target=stage_target,
        frame=frame,
        ranged=np.array((False, True, True)),
    )
    rotation_tasks = tuple(
        tolerance.task(
            axis, raw_cycle_target, raw_cycle_target, raw_cycle_target,
        )
        for axis in range(3)
    )
    tasks = (
        *(AxisTask(TaskKind.SPECIFIC) for _ in range(3)),
        *rotation_tasks,
    )
    assert rotation_tasks[0].kind is TaskKind.SPECIFIC
    assert np.isclose(rotation_tasks[0].goal, nominal_coordinates[0])
    np.testing.assert_allclose(
        rotation_tasks[0].absolute_rotation_reference, stage_target,
    )
    q = data.qpos[handles.qpos_ids].copy()
    values, _ = controller._constraint_values_and_jacobian(
        q,
        TargetPose(position, raw_cycle_target),
        tasks,
        frame,
    )
    # The actual pose is still at the stage target. The hard residual is the
    # nominal roll coordinate, proving that the constraint is evaluated in the
    # fixed-stage chart rather than silently re-zeroed at the moving nominal.
    assert np.isclose(values.rotation_residual, nominal_coordinates[0])


def test_hybrid_objective_gradient_matches_full_finite_difference() -> None:
    model, data, handles, position, rotation = _home()
    controller = ConstrainedSQPIK(model, handles)
    q = data.qpos[handles.qpos_ids].copy() + np.array(
        (0.03, -0.02, 0.01, 0.015, -0.01, 0.02, -0.025),
    )
    target = TargetPose(
        position + np.array((0.002, -0.001, 0.003)),
        rotation @ rotation_matrix(np.array((0.04, -0.03, 0.02))),
    )
    tasks = (
        *(AxisTask(TaskKind.FREE) for _ in range(3)),
        AxisTask(
            TaskKind.FLAT_RANGE,
            lower=-0.2,
            upper=0.2,
            preference_weight=0.7,
        ),
        AxisTask(
            TaskKind.PREFERRED_RANGE,
            lower=-0.15,
            upper=0.2,
            goal=0.01,
        ),
        AxisTask(TaskKind.SPECIFIC),
    )
    motion = MotionState(
        q - np.array((0.002, -0.001, 0.001, 0.0, 0.001, -0.002, 0.001)),
        q - np.array((0.003, -0.001, 0.002, 0.001, 0.002, -0.003, 0.002)),
        q - np.array((0.004, -0.002, 0.003, 0.002, 0.003, -0.004, 0.003)),
    )
    objective = RangedObjective(
        controller.kinematics,
        target,
        np.ones(6, dtype=bool),
        motion,
        ObjectiveSettings.reference_defaults(),
        tasks,
        rotation,
    )
    epsilon = 1e-7
    hybrid = objective.gradient(
        q, epsilon, handles.joint_lower, handles.joint_upper,
    )
    numeric = controller.solver._gradient(
        lambda value: float(objective.evaluate(value)),
        q,
        handles.joint_lower,
        handles.joint_upper,
    )
    np.testing.assert_allclose(hybrid, numeric, atol=1e-3, rtol=5e-6)


def test_panoc_and_sqp_share_tolerance_losses_and_weights() -> None:
    model, data, handles, position, rotation = _home()
    ranged = RangedIK(model, handles)
    sqp = ConstrainedSQPIK(model, handles)
    task = AxisTask(
        TaskKind.FLAT_RANGE,
        lower=-0.05,
        upper=0.05,
        preference_goal=0.01,
        preference_weight=0.6,
        instantaneous_activity=0.8,
        instantaneous_release_goal=-0.02,
        absolute_lower=-0.2,
        absolute_upper=0.2,
    )
    ranged.set_axis_task(3, task)
    sqp.set_axis_task(3, task)
    active = np.array((True, True, True, False, True, True))
    ranged_tasks = ranged._resolve_axis_tasks(active)
    sqp_tasks = sqp._resolve_axis_tasks(active)
    assert ranged_tasks == sqp_tasks
    assert ranged.objective_settings == sqp.objective_settings
    sqp_soft_tasks = sqp._objective_tasks(sqp_tasks)
    assert all(
        task.kind is TaskKind.FREE for task in sqp_soft_tasks[:3]
    )
    assert sqp_soft_tasks[3] == sqp_tasks[3]
    assert sqp_soft_tasks[4].kind is TaskKind.FREE
    q0 = data.qpos[handles.qpos_ids].copy()
    motion = MotionState(q0, q0.copy(), q0.copy())
    target = TargetPose(
        position,
        rotation @ rotation_matrix(np.array((0.04, 0.01, -0.02))),
    )
    ranged_objective = make_controller_objective(
        ranged.kinematics, target, active, motion,
        ranged.objective_settings, ranged_tasks, rotation,
    )
    sqp_objective = make_controller_objective(
        sqp.kinematics, target, active, motion,
        sqp.objective_settings, sqp_tasks, rotation,
    )
    candidate = q0 + np.array(
        (0.01, -0.02, 0.015, -0.01, 0.012, -0.008, 0.006),
    )
    ranged_cost, ranged_parts = ranged_objective.evaluate(
        candidate, include_breakdown=True,
    )
    sqp_cost, sqp_parts = sqp_objective.evaluate(
        candidate, include_breakdown=True,
    )
    assert ranged_parts.keys() == sqp_parts.keys()
    assert np.isclose(ranged_cost, sqp_cost, atol=1e-12)
    for name in ranged_parts:
        assert np.isclose(ranged_parts[name], sqp_parts[name], atol=1e-12)
    ranged_gradient = ranged_objective.gradient(
        candidate, 1e-7, handles.joint_lower, handles.joint_upper,
    )
    sqp_gradient = sqp_objective.gradient(
        candidate, 1e-7, handles.joint_lower, handles.joint_upper,
    )
    np.testing.assert_allclose(ranged_gradient, sqp_gradient, atol=1e-10)


def test_sqp_hard_pose_constraints_reach_target() -> None:
    model, data, handles, position, rotation = _home()
    controller = ConstrainedSQPIK(
        model,
        handles,
        SQPSettings(max_iterations=20, max_time_s=2.0),
    )
    target = TargetPose(
        position + np.array((0.003, -0.002, 0.001)),
        rotation,
    )
    q, diagnostics = controller.solve(
        data,
        target,
        np.ones(6, dtype=bool),
        rotation,
    )
    assert diagnostics.feasible, diagnostics.status
    assert diagnostics.position_residual <= controller.solver.settings.position_tolerance
    assert diagnostics.strict_rotation_residual <= controller.solver.settings.rotation_tolerance
    assert not any(name.startswith("pose_") for name in diagnostics.task_costs)
    assert np.all(q >= handles.joint_lower)
    assert np.all(q <= handles.joint_upper)


def test_sqp_weighted_objective_optimizes_inside_rotation_tolerance() -> None:
    model, data, handles, position, rotation = _home()
    controller = ConstrainedSQPIK(
        model,
        handles,
        SQPSettings(max_iterations=30, max_time_s=2.0),
    )
    controller.set_axis_task(
        3,
        AxisTask(
            TaskKind.FLAT_RANGE,
            lower=-0.02,
            upper=0.02,
            preference_goal=0.0,
            preference_weight=1.0,
        ),
    )
    target = TargetPose(
        position,
        rotation @ rotation_matrix(np.array((0.08, 0.0, 0.0))),
    )
    active = np.array((True, True, True, False, True, True))
    q, diagnostics = controller.solve(
        data, target, active, rotation,
    )
    state = controller.kinematics.evaluate(
        q,
        include_manipulability=False,
        include_link_points=False,
    )
    error = controller.kinematics.pose_error(
        state, target.position, target.rotation, rotation,
    )
    assert diagnostics.feasible, diagnostics.status
    assert -0.020001 <= error[3] <= 0.020001
    assert "pose_3_instantaneous_release" in diagnostics.task_costs
    assert "Tolerance loss" in diagnostics.task_penalties
    assert np.max(np.abs(error[:3])) <= 0.01
    assert np.max(np.abs(error[4:])) <= 0.01


def test_release_objective_uses_anchored_increment_not_stage_target() -> None:
    model, data, handles, position, rotation = _home()
    controller = ConstrainedSQPIK(model, handles)
    target = TargetPose(
        position,
        rotation @ rotation_matrix(np.array((1.0, 0.0, 0.0))),
    )
    active = np.ones(6, dtype=bool)
    task = AxisTask(
        TaskKind.FLAT_RANGE,
        lower=-0.5,
        upper=0.5,
        preference_weight=1.0,
        absolute_lower=-0.5,
        absolute_upper=0.5,
        absolute_rotation_reference=target.rotation,
    )
    controller.set_axis_task(3, task)
    state = RotationReleaseState()
    state.begin_stage(
        "postgrasp",
        rotation,
        np.array((True, False, False)),
        np.array((0.5, 0.5, 0.5)),
        np.array((0.5, 0.5, 0.5)),
        rotation,
    )
    objective = make_controller_objective(
        controller.kinematics,
        target,
        active,
        MotionState(data.qpos[handles.qpos_ids].copy(),
                    data.qpos[handles.qpos_ids].copy(),
                    data.qpos[handles.qpos_ids].copy()),
        controller.objective_settings,
        controller._resolve_axis_tasks(active),
        None,
        rotation_release_step=RotationReleaseStep(
            state, np.zeros(3),
        ),
    )
    cost, breakdown = objective.evaluate(
        data.qpos[handles.qpos_ids].copy(), include_breakdown=True,
    )
    # The candidate has zero anchored release increment.  Its release-mode
    # cost must depend on that increment, not on the unrelated fixed-stage
    # target pose.  Rebuilding the objective with a different stage target
    # must therefore leave the result unchanged.
    shifted = TargetPose(
        position,
        rotation @ rotation_matrix(np.array((0.2, -0.1, 0.3))),
    )
    shifted_objective = make_controller_objective(
        controller.kinematics,
        shifted,
        active,
        objective.motion,
        controller.objective_settings,
        controller._resolve_axis_tasks(active),
        None,
        rotation_release_step=RotationReleaseStep(state, np.zeros(3)),
    )
    shifted_cost = shifted_objective.evaluate(
        data.qpos[handles.qpos_ids].copy(),
    )
    assert np.isfinite(cost)
    assert np.isclose(cost, shifted_cost, atol=1e-10)
    assert np.isfinite(breakdown["pose_3_flat_range"])


def test_cached_expensive_gradient_preserves_tolerance_solution() -> None:
    model, data, handles, position, rotation = _home()
    active = np.array((True, True, True, False, True, True))
    target = TargetPose(
        position,
        rotation @ rotation_matrix(np.array((0.08, 0.0, 0.0))),
    )
    outputs = []
    for refresh_distance in (0.0, 0.015):
        controller = ConstrainedSQPIK(
            model,
            handles,
            SQPSettings(
                max_iterations=30,
                max_time_s=2.0,
                expensive_gradient_refresh_rad=refresh_distance,
            ),
        )
        controller.set_axis_task(
            3,
            AxisTask(
                TaskKind.FLAT_RANGE,
                lower=-0.2,
                upper=0.2,
                preference_weight=1.0,
            ),
        )
        outputs.append(controller.solve(
            data, target, active, rotation,
        ))
    (reference_q, reference_diagnostics), (
        cached_q, cached_diagnostics,
    ) = outputs
    assert reference_diagnostics.feasible
    assert cached_diagnostics.feasible
    np.testing.assert_allclose(cached_q, reference_q, atol=2e-4)
    assert abs(
        cached_diagnostics.cost - reference_diagnostics.cost
    ) <= 2e-5


def test_ranged_analytic_gradient_preserves_panoc_solution() -> None:
    model, data, handles, position, rotation = _home()
    target = TargetPose(
        position + np.array((0.004, -0.003, 0.002)),
        rotation @ rotation_matrix(np.array((0.12, 0.03, -0.02))),
    )
    active = np.array((True, True, True, False, True, True))
    outputs = []
    for analytic in (False, True):
        controller = RangedIK(
            model,
            handles,
            OptimizerSettings(
                max_iterations=100,
                max_time_s=2.0,
                use_analytic_gradient=analytic,
            ),
        )
        controller.set_axis_task(
            3,
            AxisTask(
                TaskKind.FLAT_RANGE,
                lower=-0.3,
                upper=0.3,
                preference_weight=0.2,
            ),
        )
        outputs.append(controller.solve(data, target, active, rotation))
    (reference_q, reference), (analytic_q, analytic) = outputs
    assert reference.converged and analytic.converged
    np.testing.assert_allclose(analytic_q, reference_q, atol=3e-6)
    assert abs(analytic.cost - reference.cost) <= 1e-5


def test_sqp_rejects_an_infeasible_distant_hard_task() -> None:
    model, data, handles, position, rotation = _home()
    controller = ConstrainedSQPIK(
        model,
        handles,
        SQPSettings(max_iterations=2, max_time_s=2.0),
    )
    initial_q = data.qpos[handles.qpos_ids].copy()
    q, diagnostics = controller.solve(
        data,
        TargetPose(position + np.array((10.0, 0.0, 0.0)), rotation),
        np.ones(6, dtype=bool),
        rotation,
    )
    assert not diagnostics.feasible
    np.testing.assert_allclose(q, initial_q)
    assert np.all(q >= handles.joint_lower)
    assert np.all(q <= handles.joint_upper)


def test_sqp_stage_handoff_preserves_released_orientation() -> None:
    model, data, handles, position, rotation = _home()
    controller = ConstrainedSQPIK(
        model,
        handles,
        SQPSettings(max_iterations=30, max_time_s=2.0),
    )
    controller.set_axis_task(
        3,
        AxisTask(
            TaskKind.FLAT_RANGE,
            lower=-0.2,
            upper=0.2,
            preference_goal=0.0,
            preference_weight=0.0,
        ),
    )
    nominal = rotation @ rotation_matrix(np.array((0.08, 0.0, 0.0)))
    active = np.array((True, True, True, False, True, True))
    released_q, diagnostics = controller.solve(
        data,
        TargetPose(position, nominal),
        active,
        rotation,
    )
    assert diagnostics.feasible, diagnostics.status
    released_pose = controller.kinematics.evaluate(
        released_q,
        include_manipulability=False,
        include_link_points=False,
    )
    instantaneous, _ = projected_release_target(
        nominal,
        released_pose.rotation,
        rotation,
        np.array((True, False, False)),
    )
    handed_off = stage_handoff_target(
        nominal,
        instantaneous,
        np.array((True, False, False)),
        stage_changed=True,
    )

    controller.set_axis_task(3, AxisTask(TaskKind.SPECIFIC, goal=0.0))
    strict_q, strict_diagnostics = controller.solve(
        data,
        TargetPose(position, handed_off),
        np.ones(6, dtype=bool),
        rotation,
    )
    assert strict_diagnostics.feasible, strict_diagnostics.status
    np.testing.assert_allclose(strict_q, released_q, atol=1e-3)


def test_dls_stage_handoff_preserves_released_orientation() -> None:
    model, data, handles, position, rotation = _home()
    controller = NullspaceIK(model, handles)
    nominal = rotation @ rotation_matrix(np.array((0.08, 0.0, 0.0)))
    active = np.array((True, True, True, False, True, True))
    velocity, _ = controller.solve(
        data,
        TargetPose(position, nominal),
        active,
        rotation,
    )
    released_q = np.clip(
        data.qpos[handles.qpos_ids] + TELEOP_DT * velocity,
        handles.joint_lower,
        handles.joint_upper,
    )
    data.qpos[handles.qpos_ids] = released_q
    mujoco.mj_forward(model, data)
    _, released_rotation = ee_pose(data, handles)
    instantaneous, _ = projected_release_target(
        nominal,
        released_rotation,
        rotation,
        np.array((True, False, False)),
    )
    handed_off = stage_handoff_target(
        nominal,
        instantaneous,
        np.array((True, False, False)),
        stage_changed=True,
    )

    handoff_error = rotation_error_in_frame(
        released_rotation,
        handed_off,
        rotation,
    )
    nominal_error = rotation_error_in_frame(
        released_rotation,
        nominal,
        rotation,
    )
    assert abs(handoff_error[0]) <= 1e-10
    assert abs(nominal_error[0]) >= 0.05

    strict_velocity, _ = controller.solve(
        data,
        TargetPose(position, handed_off),
        np.ones(6, dtype=bool),
        rotation,
    )
    strict_twist = controller._full_jacobian(data, rotation) @ strict_velocity
    assert abs(strict_twist[3]) <= 1e-8
