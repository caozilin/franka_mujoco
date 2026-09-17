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
)
from tasktol.control.constrained_sqp import ConstrainedSQPIK, SQPSettings
from tasktol.control.dls import TargetPose
from tasktol.control.ranged_ik.objective import ObjectiveSettings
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


def test_block_requires_project_nullspace_reduction() -> None:
    with pytest.raises(ValueError, match="null-space"):
        BlockSQPSettings(
            horizon=2,
            sqp=SQPSettings(use_nullspace_reduction=False),
        )


def test_single_sqp_warm_start_validates_shape_and_joint_limits() -> None:
    model, _, handles, _, _ = _home()
    controller = ConstrainedSQPIK(model, handles)

    with pytest.raises(ValueError, match="shape"):
        controller.set_warm_start(np.zeros(3))
    with pytest.raises(ValueError, match="joint limits"):
        controller.set_warm_start(handles.joint_upper + 1.0)


def test_block_sqp_is_explicitly_closed_and_unmaintained() -> None:
    model, _, handles, _, _ = _home()

    assert not BLOCK_SQP_MAINTAINED
    assert not BlockSQPIK.MAINTAINED
    with pytest.raises(RuntimeError, match="temporarily unavailable"):
        BlockSQPIK(
            model,
            handles,
            BlockSQPSettings(horizon=2),
        )
