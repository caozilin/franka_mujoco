from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from benchmark_pre_block_sqp import _is_best_candidate, _pre_targets
from tasktol.control.block_sqp import (
    BLOCK_SQP_MAINTAINED,
    BlockSQPIK,
    BlockSQPSettings,
    BlockStageReference,
)
from tasktol.control.ipopt import IpoptIK, IpoptSettings, IpoptUnavailableError
from tasktol.control.dls import TargetPose
from tasktol.control.task_space.objective import ObjectiveSettings
from tasktol.control.task_space import AxisTask, TaskKind
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.tasks.planning.types import TaskAction


def _home():
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    return model, data, handles, position, rotation


def test_pre_targets_stop_before_first_gripper_close() -> None:
    actions = (
        TaskAction(np.array((0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)), "pre", "a"),
        TaskAction(np.array((0.00, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0)), "pre", "b"),
        TaskAction(np.array((0.00, 0.00, 0.0, 0.0, 0.0, 0.0, 1.0)), "grasp", "c"),
        TaskAction(np.array((0.00, 0.00, 0.03, 0.0, 0.0, 0.0, 1.0)), "post", "d"),
    )
    targets = _pre_targets(SimpleNamespace(actions=actions), np.zeros(3), np.eye(3))

    assert len(targets) == 2
    np.testing.assert_allclose(targets[-1].position, (0.01, 0.02, 0.0))


def test_block_best_selection_ignores_infeasible_or_non_improving_candidate() -> None:
    assert _is_best_candidate(0.95, 0.94, True)
    assert not _is_best_candidate(0.95, 0.95, True)
    assert not _is_best_candidate(0.95, 0.951, True)
    assert not _is_best_candidate(0.95, 0.90, False)


def test_kinematic_only_profile_zeros_every_other_soft_loss() -> None:
    settings = ObjectiveSettings.kinematic_only()
    weights = {
        name: value
        for name, value in vars(settings).items()
        if name.endswith("_weight")
    }

    assert weights == {
        "position_weight": 0.0,
        "rotation_weight": 0.0,
        "velocity_weight": 0.15,
        "acceleration_weight": 0.30,
        "jerk_weight": 0.30,
        "squared_delta_q_weight": 0.0,
        "squared_acceleration_weight": 0.0,
        "sigma_min_weight": 0.0,
        "joint_limit_weight": 0.0,
        "manipulability_weight": 0.25,
        "self_collision_weight": 0.0,
        "release_loss_weight": 0.0,
    }
    assert settings.release_loss_offset == 0.0
    assert settings.release_loss_gain == 0.0


def test_block_settings_use_direct_joint_ipopt() -> None:
    settings = BlockSQPSettings(
        horizon=2,
        ipopt=IpoptSettings(max_iterations=3),
    )
    assert settings.horizon == 2
    assert settings.ipopt.max_iterations == 3
    assert BlockSQPSettings(horizon=2).ipopt.max_iterations == 100


def test_single_sqp_warm_start_validates_shape_and_joint_limits() -> None:
    model, _, handles, _, _ = _home()
    controller = IpoptIK(model, handles)

    with pytest.raises(ValueError, match="shape"):
        controller.set_warm_start(np.zeros(3))
    with pytest.raises(ValueError, match="joint limits"):
        controller.set_warm_start(handles.joint_upper + 1.0)


def test_block_sqp_is_maintained() -> None:
    model, _, handles, _, _ = _home()

    assert BLOCK_SQP_MAINTAINED
    assert BlockSQPIK.MAINTAINED
    controller = BlockSQPIK(
        model,
        handles,
        BlockSQPSettings(horizon=2),
    )
    assert controller.settings.horizon == 2


def test_block_ipopt_solves_joint_trajectory_without_nullspace_reduction() -> None:
    model, data, handles, position, rotation = _home()
    entry_q = data.qpos[handles.qpos_ids].copy()
    controller = BlockSQPIK(
        model,
        handles,
        BlockSQPSettings(
            horizon=2,
            ipopt=IpoptSettings(max_iterations=20, max_cpu_time_s=1.0),
        ),
    )
    target = TargetPose(position, rotation)
    try:
        plan, diagnostics = controller.solve_epoch(
            data,
            (target, target),
            (np.ones(6, dtype=bool), np.ones(6, dtype=bool)),
            (None, None),
            np.repeat(entry_q[None, :], 2, axis=0),
        )
    except IpoptUnavailableError as error:
        pytest.skip(str(error))

    assert plan.shape == (2, handles.spec.arm_dof)
    assert diagnostics.step_succeeded, diagnostics.status
    assert diagnostics.feasible


def test_block_stage_reference_couples_later_rotation_to_handoff_knot() -> None:
    model, data, handles, position, rotation = _home()
    q = data.qpos[handles.qpos_ids].copy()
    controller = BlockSQPIK(
        model,
        handles,
        BlockSQPSettings(horizon=2),
        ObjectiveSettings.delta_q_squared_only(),
    )
    target = TargetPose(position.copy(), rotation.copy())
    tasks = tuple(AxisTask(TaskKind.SPECIFIC) for _ in range(6))
    reference = BlockStageReference(0, rotation)
    flat = np.repeat(q[None, :], 2, axis=0).reshape(-1)

    values, jacobians = controller._constraints(
        flat,
        (target, target),
        (tasks, tasks),
        (None, None),
        (None, reference),
        jacobian=True,
    )
    assert jacobians is not None
    equality_jacobian, _ = jacobians
    np.testing.assert_allclose(values.equality, 0.0, atol=1e-10)

    column = handles.spec.arm_dof - 1
    epsilon = 1.0e-6
    plus = flat.copy()
    minus = flat.copy()
    plus[column] += epsilon
    minus[column] -= epsilon
    plus_values, _ = controller._constraints(
        plus,
        (target, target),
        (tasks, tasks),
        (None, None),
        (None, reference),
        jacobian=False,
    )
    minus_values, _ = controller._constraints(
        minus,
        (target, target),
        (tasks, tasks),
        (None, None),
        (None, reference),
        jacobian=False,
    )
    numerical = (plus_values.equality - minus_values.equality) / (2.0 * epsilon)
    np.testing.assert_allclose(
        equality_jacobian[:, column], numerical, atol=2e-4, rtol=2e-4,
    )

    moved_together = flat.copy()
    moved_together[column] += 1.0e-3
    moved_together[handles.spec.arm_dof + column] += 1.0e-3
    together_values, _ = controller._constraints(
        moved_together,
        (target, target),
        (tasks, tasks),
        (None, None),
        (None, reference),
        jacobian=False,
    )
    np.testing.assert_allclose(together_values.equality[9:12], 0.0, atol=2e-7)
