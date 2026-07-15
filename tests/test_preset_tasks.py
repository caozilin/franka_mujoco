"""Regression checks for scene-derived one-click manipulation tasks."""

from __future__ import annotations

import mujoco
import numpy as np

from teleop.config import (
    DEFAULT_FINGER_SLIDE_FRICTION,
    DEFAULT_GRIPPER_FORCE_SCALE,
    DEFAULT_MAX_GRIPPER_FORCE,
    GRIPPER_CLOSED_CTRL,
    GRIPPER_OPEN_CTRL,
    GRIPPER_TRAVEL_TIME,
    SCENE_PATH,
)
from teleop.ik import NullspaceIK, TargetPose
from teleop.model import configure_contact_solver, configure_gripper, ee_pose, find_handles, set_home
from teleop.preset_tasks import BLOCK_TO_PLATE_TASK, PresetTaskExecutor
from teleop.scenes import SceneManager


def test_block_to_plate_plan_uses_live_geometry() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    SceneManager(model).activate(data, "Blocks")

    block_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "teleop_tall_block_freejoint")
    qpos_address = int(model.jnt_qposadr[block_joint])
    moved_center = np.array((0.64, 0.10, 0.320))
    data.qpos[qpos_address:qpos_address + 3] = moved_center
    mujoco.mj_forward(model, data)

    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model)
    executor.start(BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation)
    assert executor.active and len(executor.frames) > 50
    assert any(frame.gripper_closed for frame in executor.frames)
    assert not executor.frames[-1].gripper_closed

    grasp_frames = [frame for frame in executor.frames if frame.phase == "Approach and descend"]
    place_frames = [frame for frame in executor.frames if frame.phase == "Lower into plate"]
    assert np.allclose(grasp_frames[-1].position[:2], moved_center[:2])
    plate_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_plate")
    assert np.allclose(place_frames[-1].position[:2], data.xpos[plate_body, :2])
    for frame in executor.frames:
        assert np.all(np.isfinite(frame.position))
        assert np.allclose(frame.rotation.T @ frame.rotation, np.eye(3), atol=1e-10)

    # Released task axes must neither be controlled nor stall waypoint gating.
    executor.index = next(index for index, frame in enumerate(executor.frames) if frame.phase == "Approach and descend")
    gated_index = executor.index
    gated_frame = executor.frames[gated_index]
    displaced_position = gated_frame.position.copy()
    displaced_position[0] += 1.0
    executor.command(displaced_position, gated_frame.rotation, np.ones(6, dtype=bool))
    assert executor.index == gated_index
    released_x = np.ones(6, dtype=bool)
    released_x[0] = False
    executor.command(displaced_position, gated_frame.rotation, released_x)
    assert executor.index == gated_index + 1


def test_block_to_plate_executes_in_physics() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    handles = find_handles(model)
    configure_contact_solver(model, 0.001)
    configure_gripper(model, handles, DEFAULT_GRIPPER_FORCE_SCALE, DEFAULT_MAX_GRIPPER_FORCE, DEFAULT_FINGER_SLIDE_FRICTION)
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    SceneManager(model).activate(data, "Blocks")
    position, rotation = ee_pose(data, handles)
    target = TargetPose(position.copy(), rotation.copy())
    executor = PresetTaskExecutor(model)
    executor.start(BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation)
    ik = NullspaceIK(model, handles)
    active = np.ones(6, dtype=bool)
    joint_target = data.qpos[handles.qpos_ids].copy()
    joint_command = joint_target.copy()
    interpolation_start = joint_target.copy()
    interpolation_goal = joint_target.copy()
    interpolation_elapsed = 0.1
    gripper_closed = False
    gripper_ctrl = GRIPPER_OPEN_CTRL
    planner_ticks = 0

    for physics_step in range(60000):
        if physics_step % 100 == 0 and executor.active:
            actual_position, actual_rotation = ee_pose(data, handles)
            command = executor.command(actual_position, actual_rotation)
            assert command is not None
            target.position, target.rotation = command.position, command.rotation
            gripper_closed = command.gripper_closed
            qdot, _ = ik.solve(data, target, active)
            joint_target = np.clip(joint_target + 0.1 * qdot, handles.joint_lower, handles.joint_upper)
            interpolation_start = joint_command.copy()
            interpolation_goal = joint_target.copy()
            interpolation_elapsed = 0.0
            planner_ticks += 1

        interpolation_elapsed = min(0.1, interpolation_elapsed + model.opt.timestep)
        fraction = interpolation_elapsed / 0.1
        joint_command = (1.0 - fraction) * interpolation_start + fraction * interpolation_goal
        data.ctrl[handles.actuator_ids] = joint_command
        gripper_goal = GRIPPER_CLOSED_CTRL if gripper_closed else GRIPPER_OPEN_CTRL
        max_gripper_step = abs(GRIPPER_OPEN_CTRL - GRIPPER_CLOSED_CTRL) / GRIPPER_TRAVEL_TIME * model.opt.timestep
        gripper_ctrl += float(np.clip(gripper_goal - gripper_ctrl, -max_gripper_step, max_gripper_step))
        data.ctrl[handles.gripper_id] = gripper_ctrl
        mujoco.mj_step(model, data)
        if not executor.active and physics_step > 1000:
            for _ in range(1000):
                mujoco.mj_step(model, data)
            break

    assert not executor.active, (executor.status, planner_ticks)
    block_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_tall_block")
    plate_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_plate")
    horizontal_error = np.linalg.norm(data.xpos[block_body, :2] - data.xpos[plate_body, :2])
    assert horizontal_error < 0.055, (data.xpos[block_body].copy(), data.xpos[plate_body].copy())


if __name__ == "__main__":
    test_block_to_plate_plan_uses_live_geometry()
    test_block_to_plate_executes_in_physics()
    print("Preset task planning checks passed")
