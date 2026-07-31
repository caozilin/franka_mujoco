"""Smoke checks for the shared Panda, xArm7 and UR5e simulation contract."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.control.dls import NullspaceIK, TargetPose
from tasktol.control.ranged_ik import RangedIK
from tasktol.geometry import continuous_rotation_vector, rotation_vector
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_gripper_fully_open, set_home
from tasktol.simulation.robots import (
    DATASET_JOINT_STATE_DIMENSION,
    ROBOT_CHOICES,
    dataset_joint_state,
    get_robot_spec,
)
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import BLOCK_TO_PLATE_TASK
from tasktol.tasks.phases import PhaseClassifier
from tasktol.tasks.planning.presets import PresetTaskExecutor


def run_checks() -> None:
    for robot_uid in ROBOT_CHOICES:
        spec = get_robot_spec(robot_uid)
        model = load_scene_model("Blocks", robot_uid)
        handles = find_handles(model, spec)
        data = mujoco.MjData(model)
        set_home(model, data, handles)
        set_gripper_fully_open(model, data, handles)
        SceneManager(model, loaded_scene="Blocks").activate(data, "Blocks")
        mujoco.mj_forward(model, data)

        assert handles.qpos_ids.shape == (spec.arm_dof,)
        assert np.allclose(data.qpos[handles.qpos_ids], spec.home_q)
        pedestal_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "robot_raised_pedestal",
        )
        plate_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "robot_mounting_plate",
        )
        np.testing.assert_allclose(
            data.xpos[pedestal_id, :2], spec.base_position_m[:2], atol=1e-10,
        )
        plate_top = (
            data.geom_xpos[plate_id, 2] + model.geom_size[plate_id, 2]
        )
        np.testing.assert_allclose(
            plate_top, spec.base_position_m[2], atol=1e-10,
        )
        table_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "work_surface",
        )
        np.testing.assert_allclose(
            model.body_pos[table_id],
            np.array((0.49, 0.0, 0.75)) + spec.table_offset_m,
            atol=1e-10,
        )
        block_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "teleop_tall_block",
        )
        np.testing.assert_allclose(
            data.xpos[block_id, :2],
            np.array((0.59, 0.12)) + spec.table_offset_m[:2],
            atol=1e-10,
        )
        serialized_q = dataset_joint_state(data.qpos[handles.qpos_ids], spec)
        assert serialized_q.shape == (DATASET_JOINT_STATE_DIMENSION,)
        np.testing.assert_allclose(serialized_q[:spec.arm_dof], spec.home_q)
        np.testing.assert_allclose(serialized_q[spec.arm_dof:], 0.0)
        assert PhaseClassifier(model, handles).finger_positions(data).shape == (2,)
        position, rotation = ee_pose(data, handles)
        home_reference = rotation_vector(rotation)
        np.testing.assert_allclose(
            continuous_rotation_vector(rotation, home_reference),
            home_reference,
            atol=1e-10,
        )
        target = TargetPose(position, rotation)
        assert NullspaceIK(model, handles).solve(data, target, np.ones(6))[0].shape == (
            spec.arm_dof,
        )
        assert RangedIK(model, handles).solve(data, target, np.ones(6))[0].shape == (
            spec.arm_dof,
        )

        planner = PresetTaskExecutor(model, handles)
        planner.start(
            BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation,
        )
        assert planner.frames
        assert mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_camera",
        ) >= 0

    print("Three-robot simulation and planning checks passed")


if __name__ == "__main__":
    run_checks()
