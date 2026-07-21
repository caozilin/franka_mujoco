"""Regression checks for scene-derived one-click manipulation tasks."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.config import (
    DEFAULT_FINGER_SLIDE_FRICTION,
    DEFAULT_GRIPPER_FORCE_SCALE,
    DEFAULT_MAX_GRIPPER_FORCE,
    GRIPPER_CLOSED_CTRL,
    GRIPPER_OPEN_CTRL,
    GRIPPER_TRAVEL_TIME,
    SCENE_PATH,
)
from tasktol.control.dls import NullspaceIK, TargetPose
from tasktol.tasks.catalog import BALL_TO_PLATE_TASK, BLOCK_TO_PLATE_TASK, CYLINDER_TO_PLATE_TASK
from tasktol.tasks.phases import ManipulationPhase, PhaseClassifier
from tasktol.geometry import rotation_vector
from tasktol.simulation.robot import configure_contact_solver, configure_gripper, ee_pose, find_handles, set_home
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.simulation.scenes import SceneManager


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
    yaw = np.radians(37.0)
    data.qpos[qpos_address + 3:qpos_address + 7] = (
        np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0),
    )
    mujoco.mj_forward(model, data)

    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model)
    executor.start(BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation)
    assert executor.active and len(executor.frames) > 50
    assert any(frame.gripper_closed for frame in executor.frames)
    assert not executor.frames[-1].gripper_closed

    above_frames = [frame for frame in executor.frames if frame.phase == "Move above block"]
    grasp_frames = [frame for frame in executor.frames if frame.phase == "Descend to block"]
    place_frames = [frame for frame in executor.frames if frame.phase == "Lower into plate"]
    assert above_frames and grasp_frames
    assert np.allclose(above_frames[-1].position[:2], moved_center[:2])
    assert above_frames[-1].position[2] > grasp_frames[-1].position[2]
    assert np.allclose(grasp_frames[-1].position[:2], moved_center[:2])
    plate_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_plate")
    assert np.allclose(place_frames[-1].position[:2], data.xpos[plate_body, :2])
    for frame in executor.frames:
        assert np.all(np.isfinite(frame.position))
        assert np.allclose(frame.rotation.T @ frame.rotation, np.eye(3), atol=1e-10)

    # Rotation is spread uniformly over both pre-grasp position segments.
    approach_frames = above_frames + grasp_frames
    approach_angles = np.array([
        np.linalg.norm(rotation_vector(rotation.T @ frame.rotation))
        for frame in approach_frames
    ])
    np.testing.assert_allclose(np.diff(approach_angles), np.diff(approach_angles)[0], atol=1e-8)

    # Once grasped, lift, transfer, lowering and release preserve the complete
    # grasp orientation.  Releasing is the final operation; there is no retreat.
    close_index = next(index for index, frame in enumerate(executor.frames) if frame.phase == "Close gripper")
    grasp_rotation = executor.frames[close_index].rotation
    for frame in executor.frames[close_index:]:
        np.testing.assert_allclose(frame.rotation, grasp_rotation, atol=1e-12)
    assert executor.frames[-1].phase == "Release block"

    nominal_grasp_z = grasp_frames[-1].position[2]
    nominal_place_z = place_frames[-1].position[2]
    nominal_lift_z = [
        frame.position[2] for frame in executor.frames if frame.phase == "Lift block"
    ][-1]
    assert np.isclose(nominal_lift_z - nominal_grasp_z, 0.040)
    seeded_heights = []
    for seed in range(24):
        executor.start(BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation, seed)
        seeded_grasp_z = next(
            frame.position[2] for frame in reversed(executor.frames)
            if frame.phase == "Descend to block"
        )
        seeded_place_z = next(
            frame.position[2] for frame in reversed(executor.frames)
            if frame.phase == "Lower into plate"
        )
        seeded_lift_z = next(
            frame.position[2] for frame in reversed(executor.frames)
            if frame.phase == "Lift block"
        )
        grasp_delta = seeded_grasp_z - nominal_grasp_z
        release_clearance = (seeded_place_z - seeded_grasp_z) - (nominal_place_z - nominal_grasp_z)
        assert -0.00675 <= grasp_delta <= 0.00675
        assert -1e-12 <= release_clearance <= 0.006 + 1e-12
        assert 0.035 <= seeded_lift_z - seeded_grasp_z <= 0.045
        seeded_heights.append((seeded_grasp_z, seeded_place_z))
    assert len(set(seeded_heights)) == len(seeded_heights)

    # The task-height stream is reproducible and independent of execution.
    executor.start(BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation, 7)
    first_seeded_plan = [(frame.position.copy(), frame.rotation.copy()) for frame in executor.frames]
    executor.start(BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation, 7)
    for frame, (expected_position, expected_rotation) in zip(executor.frames, first_seeded_plan, strict=True):
        np.testing.assert_allclose(frame.position, expected_position, atol=1e-12)
        np.testing.assert_allclose(frame.rotation, expected_rotation, atol=1e-12)

    # Restore the nominal plan for the released-axis gating check below.
    executor.start(BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation)

    # Released task axes must neither be controlled nor stall waypoint gating.
    executor.index = next(index for index, frame in enumerate(executor.frames) if frame.phase == "Move above block")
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


def test_round_object_plans_use_live_geometry() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    SceneManager(model).activate(data, "Blocks")
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model)
    assert executor.task_names("Blocks") == (
        BLOCK_TO_PLATE_TASK, BALL_TO_PLATE_TASK, CYLINDER_TO_PLATE_TASK,
    )

    for task_name, body_name, label in (
        (BALL_TO_PLATE_TASK, "teleop_ball", "ball"),
        (CYLINDER_TO_PLATE_TASK, "teleop_cylinder", "cylinder"),
    ):
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"{body_name}_freejoint",
        )
        qpos_address = int(model.jnt_qposadr[joint_id])
        data.qpos[qpos_address] += 0.035
        data.qpos[qpos_address + 1] -= 0.025
        if label == "cylinder":
            yaw = np.radians(51.0)
            data.qpos[qpos_address + 3:qpos_address + 7] = (
                np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0),
            )
        mujoco.mj_forward(model, data)
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        executor.start(task_name, "Blocks", data, position, rotation, 19)
        descend = [frame for frame in executor.frames if frame.phase == f"Descend to {label}"]
        assert descend and np.allclose(descend[-1].position[:2], data.xpos[body_id, :2])
        assert executor.frames[-1].phase == f"Release {label}"
        close_index = next(index for index, frame in enumerate(executor.frames) if frame.phase == "Close gripper")
        for frame in executor.frames[close_index:]:
            np.testing.assert_allclose(frame.rotation, executor.frames[close_index].rotation, atol=1e-12)


def test_transfer_height_adapts_to_obstacles() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    SceneManager(model).activate(data, "Blocks")
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model)

    executor.start(BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation)
    clear_height = max(
        frame.position[2] for frame in executor.frames
        if frame.phase in ("Raise to transfer height", "Move above plate")
    )

    block_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_tall_block")
    plate_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_plate")
    cylinder_joint = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "teleop_cylinder_freejoint",
    )
    cylinder_qpos = int(model.jnt_qposadr[cylinder_joint])
    data.qpos[cylinder_qpos:cylinder_qpos + 2] = 0.5 * (
        data.xpos[block_id, :2] + data.xpos[plate_id, :2]
    )
    mujoco.mj_forward(model, data)
    executor.start(BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation)
    blocked_height = max(
        frame.position[2] for frame in executor.frames
        if frame.phase in ("Raise to transfer height", "Move above plate")
    )
    assert blocked_height > clear_height + 0.030

    raising = [frame for frame in executor.frames if frame.phase == "Raise to transfer height"]
    transfer = [frame for frame in executor.frames if frame.phase == "Move above plate"]
    assert raising and transfer
    # Height is gained vertically before horizontal motion enters the obstacle
    # corridor, and the horizontal transfer then remains level.
    np.testing.assert_allclose(
        [frame.position[:2] for frame in raising],
        np.repeat(raising[0].position[None, :2], len(raising), axis=0),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        [frame.position[2] for frame in transfer], blocked_height, atol=1e-12,
    )


def _object_to_plate_executes_in_physics(
    task_name: str,
    object_body_name: str,
    domain_seed: int = -1,
    cylinder_obstacle: bool = False,
) -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    handles = find_handles(model)
    configure_contact_solver(model, 0.001)
    configure_gripper(model, handles, DEFAULT_GRIPPER_FORCE_SCALE, DEFAULT_MAX_GRIPPER_FORCE, DEFAULT_FINGER_SLIDE_FRICTION)
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    SceneManager(model).activate(data, "Blocks")
    obstacle_start = None
    if cylinder_obstacle:
        source_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, object_body_name)
        plate_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_plate")
        cylinder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_cylinder")
        cylinder_joint = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "teleop_cylinder_freejoint",
        )
        cylinder_qpos = int(model.jnt_qposadr[cylinder_joint])
        data.qpos[cylinder_qpos:cylinder_qpos + 2] = 0.5 * (
            data.xpos[source_id, :2] + data.xpos[plate_id, :2]
        )
        mujoco.mj_forward(model, data)
        obstacle_start = data.xpos[cylinder_id].copy()
    position, rotation = ee_pose(data, handles)
    target = TargetPose(position.copy(), rotation.copy())
    executor = PresetTaskExecutor(model)
    phase_classifier = PhaseClassifier(model)
    observed_phases: set[ManipulationPhase] = set()
    executor.start(task_name, "Blocks", data, position, rotation, domain_seed)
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
        if physics_step % 100 == 0:
            observed_phases.add(
                phase_classifier.update_from_data(data, gripper_closed).phase
            )
        if not executor.active and physics_step > 1000:
            for _ in range(1000):
                mujoco.mj_step(model, data)
            break

    assert not executor.active, (executor.status, planner_ticks)
    assert observed_phases == {
        ManipulationPhase.FREE,
        ManipulationPhase.TRANSITION,
        ManipulationPhase.ATTACHED,
    }, observed_phases
    object_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, object_body_name)
    plate_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_plate")
    horizontal_error = np.linalg.norm(data.xpos[object_body, :2] - data.xpos[plate_body, :2])
    assert horizontal_error < 0.055, (data.xpos[object_body].copy(), data.xpos[plate_body].copy())
    if obstacle_start is not None:
        cylinder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_cylinder")
        assert np.linalg.norm(data.xpos[cylinder_id, :2] - obstacle_start[:2]) < 0.020


def test_block_to_plate_executes_in_physics(domain_seed: int = -1) -> None:
    _object_to_plate_executes_in_physics(
        BLOCK_TO_PLATE_TASK, "teleop_tall_block", domain_seed,
    )


def test_round_objects_execute_in_physics() -> None:
    _object_to_plate_executes_in_physics(BALL_TO_PLATE_TASK, "teleop_ball")
    _object_to_plate_executes_in_physics(CYLINDER_TO_PLATE_TASK, "teleop_cylinder")


def test_block_executes_over_cylinder_obstacle() -> None:
    _object_to_plate_executes_in_physics(
        BLOCK_TO_PLATE_TASK, "teleop_tall_block", cylinder_obstacle=True,
    )


if __name__ == "__main__":
    test_block_to_plate_plan_uses_live_geometry()
    test_round_object_plans_use_live_geometry()
    test_transfer_height_adapts_to_obstacles()
    test_block_to_plate_executes_in_physics()
    test_round_objects_execute_in_physics()
    test_block_executes_over_cylinder_obstacle()
    print("Preset task planning checks passed")
