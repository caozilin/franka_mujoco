from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasktol.control.constrained_sqp import (
    ConstrainedSQPIK,
    SQPSettings,
)
from tasktol.control.constrained_sqp.qp import SmallActiveSetQP
from tasktol.control.constrained_sqp.solver import (
    ConstraintValues,
    FullSpaceSQPSolver,
    SQPSolverResult,
)
from tasktol.config import scaled_solver_time_budget
from tasktol.control.dls import TargetPose
from tasktol.control.ranged_ik import AxisTask, RangedIK, TaskKind
from tasktol.control.ranged_ik.types import OptimizerSettings
from tasktol.control.ranged_ik.objective import (
    MotionState,
    ObjectiveSettings,
    RangedObjective,
    make_controller_objective,
)
from tasktol.geometry import rotation_from_tolerance_coordinates, rotation_matrix
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.tolerance.state import RotationalToleranceState
from tasktol.tolerance.release_state import RotationReleaseState


def _home():
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    return model, data, handles, position, rotation


def _stubbed_solver_result(
    q: np.ndarray,
    status: str,
    *,
    feasible: bool,
) -> SQPSolverResult:
    return SQPSolverResult(
        q=q.copy(),
        cost=1.0,
        iterations=3,
        qp_iterations=4,
        optimality=0.01,
        elapsed_ms=2.0,
        converged=status == "converged",
        feasible=feasible,
        status=status,
        constraints=ConstraintValues(
            equality=np.zeros(6),
            inequality=np.empty(0),
            position_residual=0.0,
            rotation_residual=0.0,
            inequality_violation=0.0,
        ),
        task_costs={},
    )


def _controller_acceptance_case(
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    *,
    feasible: bool,
):
    model, data, handles, position, rotation = _home()
    controller = ConstrainedSQPIK(model, handles)
    accepted = data.qpos[handles.qpos_ids].copy()
    previous = accepted - 1.0e-4
    previous2 = accepted - 2.0e-4
    candidate = accepted + np.array(
        (1.0, -1.0, 0.5, -0.5, 0.25, -0.25, 0.1),
    ) * 1.0e-4
    controller._xopt = accepted.copy()
    controller._previous_state = previous.copy()
    controller._previous_state2 = previous2.copy()
    controller.solver._hessian = 2.0 * np.eye(accepted.size)
    controller.solver._constraint_signature = (accepted.size, 6, 0)
    result = _stubbed_solver_result(
        candidate, status, feasible=feasible,
    )
    monkeypatch.setattr(
        controller.solver, "solve", lambda *_args, **_kwargs: result,
    )
    command, diagnostics = controller.solve(
        data,
        TargetPose(position, rotation),
        np.ones(6, dtype=bool),
        rotation,
    )
    return (
        controller,
        command,
        diagnostics,
        accepted,
        previous,
        previous2,
        candidate,
        data,
        position,
        rotation,
    )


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


def test_fixed_hessian_mode_uses_exact_quadratic_metric_without_bfgs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solver = FullSpaceSQPSolver(SQPSettings(
        max_iterations=5,
        max_time_s=2.0,
        trust_region=2.0,
        hessian_mode="fixed",
        fixed_hessian_scale=2.0,
    ))

    def forbidden_bfgs(*_args):
        raise AssertionError("fixed Hessian mode must not call BFGS")

    monkeypatch.setattr(solver, "_damped_bfgs", forbidden_bfgs)

    def objective(value: np.ndarray, breakdown: bool):
        cost = float((value[0] - 1.0) ** 2)
        return (cost, {}) if breakdown else cost

    def constraints(_value: np.ndarray) -> ConstraintValues:
        return ConstraintValues(
            equality=np.empty(0),
            inequality=np.empty(0),
            position_residual=0.0,
            rotation_residual=0.0,
            inequality_violation=0.0,
        )

    result = solver.solve(
        objective,
        constraints,
        np.array((0.0,)),
        np.array((-2.0,)),
        np.array((2.0,)),
        objective_gradient=lambda value: 2.0 * (value - 1.0),
    )

    assert result.converged, result.status
    np.testing.assert_allclose(result.q, (1.0,), atol=1e-9)
    assert solver._hessian is None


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
        tolerance.task(axis)
        for axis in range(3)
    )
    tasks = (
        *(AxisTask(TaskKind.SPECIFIC) for _ in range(3)),
        *rotation_tasks,
    )
    assert rotation_tasks[0].kind is TaskKind.SPECIFIC
    assert np.isclose(rotation_tasks[0].goal, 0.0)
    assert rotation_tasks[0].absolute_rotation_reference is None
    q = data.qpos[handles.qpos_ids].copy()
    release_state = RotationReleaseState()
    release_state.begin_stage(
        ("task", "pregrasp"),
        optimized_rotation=actual,
        nominal_rotation=stage_target,
    )
    release_step = release_state.prepare_cycle(
        raw_cycle_target,
        frame,
        np.array((False, True, True)),
        np.radians((0.0, -30.0, -45.0)),
        np.radians((0.0, 30.0, 45.0)),
    )
    values, _ = controller._constraint_values_and_jacobian(
        q,
        TargetPose(position, raw_cycle_target),
        tasks,
        frame,
        release_step,
    )
    # The actual pose is still at the stage target. A non-zero hard residual
    # proves the specific axis is evaluated against the moving nominal target
    # rather than silently re-zeroed by the task factory.
    assert values.rotation_residual > 1e-3


def test_release_step_always_emits_hard_box_and_specific_equalities() -> None:
    model, data, handles, position, rotation = _home()
    controller = ConstrainedSQPIK(model, handles)
    state = RotationReleaseState()
    state.begin_stage(
        ("task", "pregrasp"),
        optimized_rotation=rotation,
        nominal_rotation=rotation,
    )
    mask = np.array((True, False, False))
    step = state.prepare_cycle(
        rotation,
        rotation,
        mask,
        np.array((-0.1, 0.0, 0.0)),
        np.array((0.2, 0.0, 0.0)),
    )
    tasks = (
        *(AxisTask(TaskKind.SPECIFIC) for _ in range(3)),
        AxisTask(TaskKind.FLAT_RANGE, lower=-0.1, upper=0.2),
        AxisTask(TaskKind.SPECIFIC),
        AxisTask(TaskKind.SPECIFIC),
    )

    values, _ = controller._constraint_values_and_jacobian(
        data.qpos[handles.qpos_ids].copy(),
        TargetPose(position, rotation),
        tasks,
        rotation,
        step,
    )

    assert values.inequality.shape == (2,)
    assert values.equality.shape == (5,)
    assert values.inequality_violation == 0.0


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


def test_incremental_release_gradient_uses_frozen_loss_reference() -> None:
    model, data, handles, position, rotation = _home()
    controller = ConstrainedSQPIK(model, handles)
    q0 = data.qpos[handles.qpos_ids].copy()
    q = q0 + np.array((0.01, -0.015, 0.008, 0.012, -0.006, 0.01, -0.009))
    nominal = rotation_matrix(np.array((0.03, -0.02, 0.04))) @ rotation
    frame = rotation_matrix(np.array((0.2, -0.1, 0.15)))
    release_state = RotationReleaseState()
    release_state.begin_stage(
        "pregrasp", optimized_rotation=rotation, nominal_rotation=rotation,
    )
    step = release_state.prepare_cycle(
        nominal,
        frame,
        np.array((True, False, True)),
        np.array((-0.5, 0.0, -0.5)),
        np.array((0.5, 0.0, 0.5)),
    )
    tasks = (
        *(AxisTask(TaskKind.FREE) for _ in range(3)),
        AxisTask(TaskKind.FLAT_RANGE, lower=-0.5, upper=0.5),
        AxisTask(TaskKind.FREE),
        AxisTask(TaskKind.FLAT_RANGE, lower=-0.5, upper=0.5),
    )
    settings = ObjectiveSettings(
        position_weight=0.0,
        rotation_weight=10.0,
        velocity_weight=0.0,
        acceleration_weight=0.0,
        jerk_weight=0.0,
        joint_limit_weight=0.0,
        manipulability_weight=0.0,
        self_collision_weight=0.0,
        release_loss_weight=1.0,
    )
    objective = make_controller_objective(
        controller.kinematics,
        TargetPose(position, nominal),
        np.ones(6, dtype=bool),
        MotionState(q0, q0.copy(), q0.copy()),
        settings,
        tasks,
        None,
        rotation_release_step=step,
    )
    epsilon = 1e-7
    analytic = objective.gradient(
        q, epsilon, handles.joint_lower, handles.joint_upper,
    )
    numeric = controller.solver._gradient(
        lambda value: float(objective.evaluate(value)),
        q,
        handles.joint_lower,
        handles.joint_upper,
    )
    np.testing.assert_allclose(analytic, numeric, atol=2e-5, rtol=2e-5)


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
    objective_tasks = sqp._objective_tasks(sqp_tasks)
    assert all(
        task.kind is TaskKind.FREE for task in objective_tasks[:3]
    )
    assert objective_tasks[3] == sqp_tasks[3]
    assert objective_tasks[4].kind is TaskKind.FREE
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
    assert "pose_3_intent" in diagnostics.task_costs
    assert "Incremental release" in diagnostics.task_penalties
    assert np.max(np.abs(error[:3])) <= 0.01
    assert np.max(np.abs(error[4:])) <= 0.01


def test_release_objective_uses_nominal_rotation_not_stage_target() -> None:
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
        optimized_rotation=rotation,
        nominal_rotation=rotation,
    )
    release_step = state.prepare_cycle(
        rotation,
        rotation,
        np.array((True, False, False)),
        np.array((-0.5, 0.0, 0.0)),
        np.array((0.5, 0.0, 0.0)),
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
        rotation_release_step=release_step,
    )
    cost, breakdown = objective.evaluate(
        data.qpos[handles.qpos_ids].copy(), include_breakdown=True,
    )
    # Release-mode cost depends on the explicit nominal rotation, not on the
    # unrelated fixed-stage target pose.  Rebuilding the objective with a
    # different stage target must therefore leave the result unchanged.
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
        rotation_release_step=release_step,
    )
    shifted_cost = shifted_objective.evaluate(
        data.qpos[handles.qpos_ids].copy(),
    )
    assert np.isfinite(cost)
    assert np.isclose(cost, shifted_cost, atol=1e-10)
    assert np.isfinite(breakdown["pose_3_incremental_release"])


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


@pytest.mark.parametrize(
    "status",
    (
        "converged",
        "feasible (time limit)",
        "feasible (major iteration limit)",
    ),
)
def test_feasible_whitelisted_termination_publishes_and_commits_history(
    monkeypatch: pytest.MonkeyPatch,
    status: str,
) -> None:
    (
        controller,
        command,
        diagnostics,
        accepted,
        previous,
        _,
        candidate,
        *_rest,
    ) = _controller_acceptance_case(
        monkeypatch, status, feasible=True,
    )

    np.testing.assert_allclose(command, candidate)
    np.testing.assert_allclose(controller._xopt, candidate)
    np.testing.assert_allclose(controller._previous_state, accepted)
    np.testing.assert_allclose(controller._previous_state2, previous)
    assert diagnostics.feasible
    assert diagnostics.consecutive_failures == 0


def test_warm_start_is_solver_seed_but_not_motion_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, data, handles, position, rotation = _home()
    controller = ConstrainedSQPIK(
        model,
        handles,
        objective_settings=ObjectiveSettings.delta_q_squared_sigma_min(),
    )
    accepted = data.qpos[handles.qpos_ids].copy()
    previous = accepted - 1.0e-4
    warm_start = accepted + np.array(
        (0.4, -0.4, 0.2, -0.2, 0.1, -0.1, 0.05),
    ) * 1.0e-4
    controller._xopt = accepted.copy()
    controller._previous_state = previous.copy()
    controller._previous_state2 = previous.copy()
    controller.set_warm_start(warm_start)
    captured: dict[str, object] = {}

    def fake_solve(evaluate, _constraints, seed, *_args, **_kwargs):
        captured["seed"] = seed.copy()
        captured["motion"] = evaluate.__self__.motion
        return _stubbed_solver_result(accepted, "converged", feasible=True)

    monkeypatch.setattr(controller.solver, "solve", fake_solve)
    controller.solve(
        data,
        TargetPose(position, rotation),
        np.ones(6, dtype=bool),
        rotation,
    )

    np.testing.assert_allclose(captured["seed"], warm_start)
    motion = captured["motion"]
    assert isinstance(motion, MotionState)
    np.testing.assert_allclose(motion.xopt, accepted)
    np.testing.assert_allclose(motion.previous_state, previous)
    assert controller._warm_start is None


def test_loss_profile_switch_preserves_legacy_weights(
) -> None:
    model, _, handles, _, _ = _home()
    controller = ConstrainedSQPIK(model, handles)
    legacy = np.array((11.0, 7.0, 0.3, 0.2, 0.1, 0.05, 0.8, 0.01, 0.4))
    controller.set_objective_weights(legacy)
    controller.set_loss_profile(
        "delta_q_squared_sigma_min", np.array((0.7, 0.1, 0.2)),
    )
    assert controller.loss_profile == "delta_q_squared_sigma_min_legacy"
    assert controller.objective_settings.squared_delta_q_weight == 0.7
    assert controller.objective_settings.squared_acceleration_weight == 0.1
    assert controller.objective_settings.sigma_min_weight == 0.2
    controller.set_loss_profile("ranged")
    assert controller.loss_profile == "ranged"
    np.testing.assert_allclose(
        (
            controller.objective_settings.position_weight,
            controller.objective_settings.rotation_weight,
            controller.objective_settings.velocity_weight,
            controller.objective_settings.acceleration_weight,
            controller.objective_settings.jerk_weight,
            controller.objective_settings.joint_limit_weight,
            controller.objective_settings.manipulability_weight,
            controller.objective_settings.self_collision_weight,
            controller.objective_settings.release_loss_weight,
        ),
        legacy,
    )


def test_a_b_c_loss_profiles_share_constraints_but_not_secondary_losses() -> None:
    model, _, handles, _, _ = _home()
    controller = ConstrainedSQPIK(model, handles)

    controller.set_loss_profile(
        "delta_q_squared_only", np.array((0.7, 8.0, 9.0)),
    )
    assert controller.loss_profile == "delta_q_squared_only"
    assert controller.objective_settings.squared_delta_q_weight == 0.7
    assert controller.objective_settings.squared_acceleration_weight == 0.0
    assert controller.objective_settings.sigma_min_weight == 0.0
    assert not controller.objective_settings.conditioning.enabled
    assert controller.solver.settings.hessian_mode == "fixed"
    assert controller.solver.settings.fixed_hessian_scale == 1.4

    controller.set_loss_profile(
        "delta_q_squared_sigma_min_legacy", np.array((0.8, 0.2, 0.3)),
    )
    assert controller.loss_profile == "delta_q_squared_sigma_min_legacy"
    assert controller.objective_settings.squared_delta_q_weight == 0.8
    assert controller.objective_settings.squared_acceleration_weight == 0.2
    assert controller.objective_settings.sigma_min_weight == 0.3
    assert not controller.objective_settings.conditioning.enabled
    assert controller.solver.settings.hessian_mode == "bfgs"

    controller.set_loss_profile(
        "delta_q_squared_conditioning_safeguard",
        np.array((0.9, 7.0, 0.4)),
    )
    assert (
        controller.loss_profile
        == "delta_q_squared_conditioning_safeguard"
    )
    assert controller.objective_settings.squared_delta_q_weight == 0.9
    assert controller.objective_settings.squared_acceleration_weight == 7.0
    assert controller.objective_settings.sigma_min_weight == 0.0
    assert controller.objective_settings.conditioning.enabled
    assert controller.objective_settings.conditioning.eta_low == 0.05
    assert controller.objective_settings.conditioning.eta_high == 0.1
    assert controller.objective_settings.conditioning.weight == 0.4
    assert controller.solver.settings.hessian_mode == "fixed"
    assert controller.solver.settings.fixed_hessian_scale == 15.8
    assert controller.solver.settings.step_tolerance == 1.0e-5

    controller.set_loss_profile("delta_q_squared_only")
    assert controller.solver.settings.step_tolerance == 1.0e-7


@pytest.mark.parametrize(
    "status",
    (
        "merit line search failed",
        "numerical failure",
        "NaN encountered",
        "future unrecognized failure",
    ),
)
def test_feasible_failed_or_unknown_termination_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    status: str,
) -> None:
    (
        controller,
        command,
        diagnostics,
        accepted,
        previous,
        _,
        _,
        *_rest,
    ) = _controller_acceptance_case(
        monkeypatch, status, feasible=True,
    )

    np.testing.assert_allclose(command, accepted)
    np.testing.assert_allclose(controller._xopt, accepted)
    np.testing.assert_allclose(controller._previous_state, accepted)
    np.testing.assert_allclose(controller._previous_state2, previous)
    assert not diagnostics.feasible
    assert diagnostics.consecutive_failures == 1
    assert controller.solver._hessian is None
    assert controller.solver._constraint_signature is None


def test_terminal_qp_failure_rejects_a_nonlinear_feasible_intermediate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        controller,
        command,
        diagnostics,
        accepted,
        previous,
        _,
        candidate,
        *_rest,
    ) = _controller_acceptance_case(
        monkeypatch, "QP failed: maximum iterations", feasible=True,
    )

    assert not np.allclose(candidate, accepted)
    np.testing.assert_allclose(command, accepted)
    np.testing.assert_allclose(controller._xopt, accepted)
    np.testing.assert_allclose(controller._previous_state, accepted)
    np.testing.assert_allclose(controller._previous_state2, previous)
    assert not diagnostics.feasible
    assert diagnostics.status == "QP failed: maximum iterations"
    assert controller.solver._hessian is None
    assert controller.solver._constraint_signature is None


def test_consecutive_failure_count_resets_on_next_publishable_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        controller,
        _,
        first,
        accepted,
        _,
        _,
        candidate,
        data,
        position,
        rotation,
    ) = _controller_acceptance_case(
        monkeypatch,
        "time limit",
        feasible=False,
    )
    assert first.consecutive_failures == 1

    failed = _stubbed_solver_result(
        candidate,
        "QP failed: inconsistent active constraints",
        feasible=False,
    )
    monkeypatch.setattr(
        controller.solver,
        "solve",
        lambda *_args, **_kwargs: failed,
    )
    for expected in (2, 3):
        command, diagnostics = controller.solve(
            data,
            TargetPose(position, rotation),
            np.ones(6, dtype=bool),
            rotation,
        )
        np.testing.assert_allclose(command, accepted)
        assert diagnostics.consecutive_failures == expected

    published = _stubbed_solver_result(
        candidate,
        "converged",
        feasible=True,
    )
    monkeypatch.setattr(
        controller.solver,
        "solve",
        lambda *_args, **_kwargs: published,
    )
    _, diagnostics = controller.solve(
        data,
        TargetPose(position, rotation),
        np.ones(6, dtype=bool),
        rotation,
    )
    assert diagnostics.consecutive_failures == 0


def test_infeasible_result_is_rejected_even_with_whitelisted_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        controller,
        command,
        diagnostics,
        accepted,
        previous,
        _,
        _,
        *_rest,
    ) = _controller_acceptance_case(
        monkeypatch, "converged", feasible=False,
    )

    np.testing.assert_allclose(command, accepted)
    np.testing.assert_allclose(controller._xopt, accepted)
    np.testing.assert_allclose(controller._previous_state, accepted)
    np.testing.assert_allclose(controller._previous_state2, previous)
    assert not diagnostics.feasible
    assert controller.solver._hessian is None
    assert controller.solver._constraint_signature is None


def test_rejected_solve_does_not_commit_tasktol_release_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        controller,
        _,
        _,
        accepted,
        _,
        _,
        candidate,
        data,
        position,
        rotation,
    ) = _controller_acceptance_case(
        monkeypatch, "QP failed: singular KKT system", feasible=True,
    )
    release_state = RotationReleaseState()
    release_state.begin_stage(
        "pregrasp",
        optimized_rotation=rotation,
        nominal_rotation=rotation,
    )
    release_step = release_state.prepare_cycle(
        rotation,
        rotation,
        np.ones(3, dtype=bool),
        -np.ones(3),
        np.ones(3),
    )
    accepted_rotation = release_state.accepted_rotation.copy()
    accepted_nominal = release_state.accepted_nominal_rotation.copy()

    command, diagnostics = controller.solve(
        data,
        TargetPose(position, rotation),
        np.array((True, True, True, False, False, False)),
        rotation,
        rotation_release_step=release_step,
    )
    if diagnostics.feasible:
        release_state.commit(command, release_step)

    assert not np.allclose(candidate, accepted)
    assert not diagnostics.feasible
    np.testing.assert_allclose(command, accepted)
    np.testing.assert_allclose(
        release_state.accepted_rotation, accepted_rotation,
    )
    np.testing.assert_allclose(
        release_state.accepted_nominal_rotation, accepted_nominal,
    )


def test_new_solve_discards_cross_cycle_hessian_even_with_same_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solver = FullSpaceSQPSolver(SQPSettings(
        max_iterations=1,
        max_time_s=2.0,
    ))
    solver._hessian = np.array(((7.0,),))
    solver._constraint_signature = (1, 0, 0)
    first_hessians: list[np.ndarray] = []
    original_solve = solver.qp.solve

    def capture_hessian(hessian: np.ndarray, *args, **kwargs):
        first_hessians.append(hessian.copy())
        return original_solve(hessian, *args, **kwargs)

    monkeypatch.setattr(solver.qp, "solve", capture_hessian)

    def objective(value: np.ndarray, breakdown: bool):
        cost = float(value @ value)
        return (cost, {}) if breakdown else cost

    def constraints(_value: np.ndarray) -> ConstraintValues:
        return ConstraintValues(
            equality=np.ones(1),
            inequality=np.empty(0),
            position_residual=1.0,
            rotation_residual=0.0,
            inequality_violation=0.0,
        )

    result = solver.solve(
        objective,
        constraints,
        np.zeros(1),
        -np.ones(1),
        np.ones(1),
        constraint_jacobian=lambda _q, _values: (
            np.ones((1, 1)), np.empty((0, 1)),
        ),
        objective_gradient=lambda _q: np.zeros(1),
    )

    assert not result.feasible
    np.testing.assert_allclose(first_hessians[0], np.eye(1))
    assert solver._hessian is None
    assert solver._constraint_signature is None
