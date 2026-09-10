from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np

from tasktol.control.block_sqp import BlockSQPIK, BlockSQPSettings
from tasktol.control.block_sqp.objective import BlockObjective
from tasktol.control.constrained_sqp import ConstrainedSQPIK, SQPSettings
from tasktol.control.constrained_sqp import RotationReleaseStep
from tasktol.control.dls import TargetPose
from tasktol.control.ranged_ik import AxisTask, TaskKind
from tasktol.control.ranged_ik.objective import ObjectiveSettings
from tasktol.geometry import rotation_matrix
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.planning.types import TaskAction
from tasktol.tolerance.release_state import RotationReleaseState


def _home():
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    return model, data, handles, position, rotation


def test_horizon_one_and_soft_single_step_remain_bounded() -> None:
    model, data, handles, position, rotation = _home()
    sqp_settings = SQPSettings(max_iterations=20, max_time_s=2.0)
    single = ConstrainedSQPIK(model, handles, sqp_settings)
    block = BlockSQPIK(
        model,
        handles,
        BlockSQPSettings(horizon=1, sqp=sqp_settings),
    )
    task = AxisTask(
        TaskKind.FLAT_RANGE,
        lower=-np.inf,
        upper=np.inf,
        preference_weight=0.0,
    )
    single.set_axis_task(3, task)
    block.set_axis_task(3, task)
    target = TargetPose(
        position + np.array((0.002, -0.001, 0.001)),
        rotation @ rotation_matrix(np.array((0.08, 0.0, 0.0))),
    )
    active = np.array((True, True, True, False, True, True))
    single_q, single_diagnostics = single.solve(
        data, target, active, rotation,
    )
    plan, block_diagnostics = block.solve_block(
        data, (target,), (active,), (rotation,),
    )
    assert single_diagnostics.feasible
    assert block_diagnostics.block_feasible
    assert np.all(single_q >= handles.joint_lower)
    assert np.all(single_q <= handles.joint_upper)
    assert np.all(plan[0] >= handles.joint_lower)
    assert np.all(plan[0] <= handles.joint_upper)
    assert np.linalg.norm(single_q - data.qpos[handles.qpos_ids]) > 0.0
    assert np.linalg.norm(plan[0] - data.qpos[handles.qpos_ids]) > 0.0


def test_block_constraints_use_nominal_relative_release_rotation() -> None:
    model, data, handles, position, rotation = _home()
    controller = BlockSQPIK(model, handles)
    q = data.qpos[handles.qpos_ids].copy()
    state = RotationReleaseState(
        rotation_for_joint=lambda value: controller.kinematics.evaluate(
            value,
            include_manipulability=False,
            include_link_points=False,
        ).rotation,
    )
    state.begin_stage(
        "strict",
        rotation,
        np.zeros(3, dtype=bool),
        np.zeros(3),
        np.zeros(3),
        q,
        optimized_rotation=rotation,
        nominal_rotation=rotation,
    )
    state.prepare_cycle(rotation, rotation)
    target = TargetPose(
        position,
        rotation @ rotation_matrix(np.array((0.25, 0.0, 0.0))),
    )
    tasks = (controller._tasks(np.ones(6, dtype=bool)),)

    legacy, _ = controller._constraints(
        q,
        (target,),
        tasks,
        (rotation,),
        (None,),
        jacobian=False,
    )
    released, _ = controller._constraints(
        q,
        (target,),
        tasks,
        (rotation,),
        (RotationReleaseStep(state, nominal_rotation=rotation),),
        jacobian=False,
    )

    assert legacy.rotation_residual > 0.2
    assert released.rotation_residual <= 1e-12


def test_ten_step_block_has_hard_pose_and_unbounded_tolerance() -> None:
    model, data, handles, position, rotation = _home()
    controller = BlockSQPIK(
        model,
        handles,
        BlockSQPSettings(
            horizon=10,
            sqp=SQPSettings(max_iterations=20, max_time_s=4.0),
        ),
    )
    controller.set_axis_task(
        3,
        AxisTask(
            TaskKind.FLAT_RANGE,
            lower=-0.01,
            upper=0.01,
            preference_weight=0.0,
        ),
    )
    targets = tuple(
        TargetPose(
            position + np.array((0.0002 * step, 0.0, 0.0)),
            rotation @ rotation_matrix(
                np.array((0.08 * step, 0.0, 0.0)),
            ),
        )
        for step in range(1, 11)
    )
    active = tuple(
        np.array((True, True, True, False, True, True))
        for _ in targets
    )
    plan, diagnostics = controller.solve_block(
        data,
        targets,
        active,
        tuple(rotation for _ in targets),
    )
    assert diagnostics.block_feasible, diagnostics.status
    assert plan.shape == (10, handles.spec.arm_dof)
    for q, target in zip(plan, targets, strict=True):
        state = controller.kinematics.evaluate(
            q,
            include_manipulability=False,
            include_link_points=False,
        )
        error = controller.kinematics.pose_error(
            state,
            target.position,
            target.rotation,
            rotation,
        )
        assert np.max(np.abs(error[:3])) <= 1e-5
        assert np.max(np.abs(error[4:])) <= 1e-4
    # The nominal Rx error greatly exceeds the configured +/-0.01 value, but
    # BlockSQP deliberately treats every tolerance value as unbounded.
    assert diagnostics.tolerance_violation == 0.0


def test_block_can_refine_a_ten_step_single_sqp_warm_start() -> None:
    """Use ten receding single-step solutions as a block optimizer seed."""
    model, data, handles, position, rotation = _home()
    single = ConstrainedSQPIK(
        model,
        handles,
        SQPSettings(max_iterations=12, max_time_s=3.0),
    )
    block = BlockSQPIK(
        model,
        handles,
        BlockSQPSettings(
            horizon=10,
            sqp=SQPSettings(max_iterations=3, max_time_s=3.0),
        ),
    )
    targets = tuple(
        TargetPose(
            position + np.array((0.00015 * step, 0.00005 * step, 0.0)),
            rotation @ rotation_matrix(np.array((0.012 * step, 0.0, 0.0))),
        )
        for step in range(1, 11)
    )
    active = np.ones(6, dtype=bool)
    single_plan = np.asarray(tuple(
        single.solve(data, target, active, rotation)[0]
        for target in targets
    ))

    refined_plan, diagnostics = block.solve_block(
        data,
        targets,
        (active,) * len(targets),
        (rotation,) * len(targets),
        initial_plan=single_plan,
    )

    assert diagnostics.block_feasible, diagnostics.status
    assert refined_plan.shape == single_plan.shape
    assert np.all(refined_plan >= handles.joint_lower)
    assert np.all(refined_plan <= handles.joint_upper)
    for q, target in zip(refined_plan, targets, strict=True):
        state = block.kinematics.evaluate(
            q, include_manipulability=False, include_link_points=False,
        )
        error = block.kinematics.pose_error(
            state, target.position, target.rotation, rotation,
        )
        assert np.max(np.abs(error)) <= 2e-4


def test_chunk_local_rollout_handles_nine_adjacent_15mm_targets() -> None:
    model, data, handles, position, rotation = _home()
    controller = BlockSQPIK(model, handles)
    targets = tuple(
        TargetPose(
            position + np.array((0.015 * step, 0.0, 0.0)),
            rotation,
        )
        for step in range(1, 10)
    )
    plan, diagnostics = controller.solve_block(
        data,
        targets,
        (np.ones(6, dtype=bool),) * len(targets),
        (rotation,) * len(targets),
    )

    assert diagnostics.block_feasible, diagnostics.status
    assert diagnostics.failure_code is None
    assert plan.shape == (9, handles.spec.arm_dof)
    assert diagnostics.position_residual <= 1e-4


def test_infeasible_block_reports_hold_error() -> None:
    model, data, handles, position, rotation = _home()
    controller = BlockSQPIK(
        model,
        handles,
        BlockSQPSettings(
            horizon=2,
            sqp=SQPSettings(max_iterations=2, max_time_s=2.0),
        ),
    )
    impossible = TargetPose(
        position + np.array((10.0, 0.0, 0.0)),
        rotation,
    )
    plan, diagnostics = controller.solve_block(
        data,
        (impossible, impossible),
        (np.ones(6, dtype=bool),) * 2,
        (rotation, rotation),
    )
    assert not diagnostics.feasible
    assert not diagnostics.block_feasible
    assert diagnostics.earliest_infeasible_step == 1
    assert diagnostics.failure_code is not None
    assert diagnostics.failure_reason is not None
    assert diagnostics.failure_horizon == 1
    assert diagnostics.failure_position_residual is not None
    assert diagnostics.failure_rotation_residual is not None
    assert "residual:" in diagnostics.failure_reason
    assert "holding previous command" in diagnostics.status
    np.testing.assert_array_equal(
        plan[0], data.qpos[handles.qpos_ids],
    )


def test_block_reports_time_limit_separately_from_pose_residual() -> None:
    model, data, handles, position, rotation = _home()
    controller = BlockSQPIK(
        model,
        handles,
        BlockSQPSettings(
            horizon=2,
            sqp=SQPSettings(max_iterations=3, max_time_s=1e-9),
        ),
    )
    target = TargetPose(
        position + np.array((10.0, 0.0, 0.0)),
        rotation,
    )
    _, diagnostics = controller.solve_block(
        data,
        (target, target),
        (np.ones(6, dtype=bool),) * 2,
        (rotation, rotation),
    )

    assert diagnostics.failure_code == "TIME LIMIT"
    assert "time budget" in diagnostics.failure_reason
    assert "position" in diagnostics.failure_reason


def test_future_tolerance_motion_changes_current_solution() -> None:
    model, data, handles, position, rotation = _home()
    settings = BlockSQPSettings(
        horizon=2,
        sqp=SQPSettings(max_iterations=15, max_time_s=3.0),
    )

    def controller(horizon: int) -> BlockSQPIK:
        result = BlockSQPIK(
            model,
            handles,
            BlockSQPSettings(
                horizon=horizon,
                sqp=settings.sqp,
            ),
        )
        result.set_axis_task(
            3,
            AxisTask(
                TaskKind.FLAT_RANGE,
                lower=-0.01,
                upper=0.01,
                preference_weight=0.2,
            ),
        )
        return result

    active = np.array((True, True, True, False, True, True))
    first = TargetPose(
        position + np.array((0.001, 0.0, 0.0)),
        rotation @ rotation_matrix(np.array((0.15, 0.0, 0.0))),
    )
    future = TargetPose(
        position + np.array((0.001, 0.004, 0.0)),
        rotation @ rotation_matrix(np.array((-0.20, 0.0, 0.0))),
    )
    greedy_plan, greedy = controller(1).solve_block(
        data, (first,), (active,), (rotation,),
    )
    block_plan, coordinated = controller(2).solve_block(
        data,
        (first, future),
        (active, active),
        (rotation, rotation),
    )
    assert greedy.block_feasible and coordinated.block_feasible
    # The first Cartesian hard target is identical. Its different redundant
    # joint solution therefore comes only from seeing the future knot.
    assert np.linalg.norm(
        block_plan[0] - greedy_plan[0], ord=np.inf,
    ) >= 0.01


def test_block_objective_gradient_includes_cross_step_motion() -> None:
    model, data, handles, position, rotation = _home()
    kinematics = BlockSQPIK(model, handles).kinematics
    q0 = data.qpos[handles.qpos_ids].copy()
    targets = (
        TargetPose(position, rotation),
        TargetPose(position, rotation),
    )
    released = AxisTask(
        TaskKind.FLAT_RANGE,
        lower=-np.inf,
        upper=np.inf,
        preference_weight=0.3,
    )
    tasks = tuple(
        (
            AxisTask(TaskKind.FREE),
            AxisTask(TaskKind.FREE),
            AxisTask(TaskKind.FREE),
            released,
            AxisTask(TaskKind.FREE),
            AxisTask(TaskKind.FREE),
        )
        for _ in targets
    )
    settings = replace(
        ObjectiveSettings.reference_defaults(),
        manipulability_weight=0.0,
        self_collision_weight=0.0,
    )
    objective = BlockObjective(
        kinematics,
        targets,
        tasks,
        (rotation, rotation),
        q0,
        q0 - 0.001,
        q0 - 0.002,
        settings,
        handles.joint_lower,
        handles.joint_upper,
        1e-7,
        0.0,
    )
    flat = np.concatenate((
        q0 + np.array((0.01, -0.005, 0.004, 0.003, -0.002, 0.005, -0.004)),
        q0 + np.array((0.014, -0.003, 0.006, 0.001, -0.004, 0.007, -0.002)),
    ))
    analytic = objective.gradient(flat)
    base = float(objective.evaluate(flat))
    numeric = np.zeros_like(flat)
    epsilon = 1e-7
    for index in range(flat.size):
        probe = flat.copy()
        probe[index] += epsilon
        numeric[index] = (
            float(objective.evaluate(probe)) - base
        ) / epsilon
    np.testing.assert_allclose(analytic, numeric, atol=2e-3, rtol=1e-5)


def test_rate_scaled_block_preview_does_not_consume_preset() -> None:
    executor = object.__new__(PresetTaskExecutor)
    executor.actions = [
        TaskAction(
            np.array((0.001 * index, 0, 0, 0, 0, 0, -1.0)),
            "pregrasp",
            "test",
        )
        for index in range(5)
    ]
    executor.active = True
    executor.index = 1
    executor._trajectory_credit = 0.0
    executor._last_gripper_closed = False
    executor._deferred_replan_index = None
    preview = executor.peek_rate_scaled_trajectory_actions(2.0, 2)
    assert len(preview) == 2
    np.testing.assert_allclose(preview[0].value[0], 0.003)
    np.testing.assert_allclose(preview[1].value[0], 0.007)
    assert executor.index == 1
    assert executor._trajectory_credit == 0.0
def test_block_defaults_relax_only_block_feasibility_thresholds() -> None:
    block = BlockSQPSettings()
    single = SQPSettings()

    assert block.sqp.step_tolerance == 1e-4
    assert block.sqp.position_tolerance == 1e-4
    assert block.sqp.rotation_tolerance == 1e-3
    assert single.step_tolerance == 1e-7
    assert single.position_tolerance == 1e-5
    assert single.rotation_tolerance == 1e-4
