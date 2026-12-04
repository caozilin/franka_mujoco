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
from tasktol.control.ipopt import IpoptIK
from tasktol.control.pose import TargetPose
from tasktol.tasks.catalog import BALL_TO_PLATE_TASK, BLOCK_TO_PLATE_TASK, CYLINDER_TO_PLATE_TASK
from tasktol.tasks.phases import ManipulationPhase, PhaseClassifier
from tasktol.geometry import rotation_matrix, rotation_vector
from tasktol.simulation.robot import configure_contact_solver, configure_gripper, ee_pose, find_handles, scaled_gripper_control_step, set_home
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.planning.pick_place import (
    panda_gripper_vertical_envelope,
)
from tasktol.tasks.planning.timing import retime_preset_frames
from tasktol.tasks.planning.types import MotionLimits, TaskFrame
from tasktol.simulation.scenes import SceneManager


def test_action_compilation_removes_only_leading_open_gripper_dwell() -> None:
    initial_position = np.array((0.4, 0.0, 0.5))
    initial_rotation = np.eye(3)
    moving_position = initial_position + np.array((0.01, 0.0, 0.0))
    executor = object.__new__(PresetTaskExecutor)
    executor.fixed_training = False
    executor.frames = [
        *(
            TaskFrame(
                initial_position.copy(), initial_rotation.copy(), False,
                "Open gripper",
            )
            for _ in range(10)
        ),
        TaskFrame(
            moving_position.copy(), initial_rotation.copy(), False,
            "Move immediately",
        ),
        TaskFrame(
            moving_position.copy(), initial_rotation.copy(), False,
            "Keep later dwell",
        ),
    ]

    executor._compile_actions(initial_position, initial_rotation)

    assert [frame.phase for frame in executor.frames] == [
        "Move immediately", "Move immediately", "Keep later dwell",
    ]
    np.testing.assert_allclose(
        executor.actions[0].value[:3], (0.0015, 0., 0.),
    )
    np.testing.assert_allclose(executor.actions[1].value[:3], (0.0085, 0., 0.))
    np.testing.assert_allclose(executor.actions[2].value[:6], np.zeros(6))


def test_preset_retiming_uses_the_same_floor_for_rotation_and_after_holds() -> None:
    initial_position = np.zeros(3)
    initial_rotation = np.eye(3)
    goal_rotation = rotation_matrix(np.array((0., 0., .20)))
    tiny_position = np.array((0., 0., .0001))
    goal_position = np.array((0., 0., .010))
    frames = [
        TaskFrame(tiny_position, initial_rotation, False, "Sub-threshold move"),
        TaskFrame(tiny_position, initial_rotation, True, "Hold"),
        TaskFrame(tiny_position, goal_rotation, True, "Turn"),
        TaskFrame(tiny_position, goal_rotation, True, "Hold"),
        TaskFrame(goal_position, goal_rotation, True, "Lower"),
    ]
    limits = MotionLimits(linear_speed_m_s=.150)
    timed, mapping = retime_preset_frames(frames, initial_position, initial_rotation, limits)
    np.testing.assert_array_equal(timed[0].position, initial_position)
    np.testing.assert_array_equal(timed[1].position, initial_position)
    assert timed[1].gripper_closed
    first_turn = rotation_vector(timed[2].rotation)
    np.testing.assert_allclose(np.linalg.norm(first_turn), .1 * limits.angular_speed_rad_s / 10,
                               atol=2e-6)
    first_lower = timed[mapping[3] + 1].position - timed[mapping[3]].position
    np.testing.assert_allclose(np.linalg.norm(first_lower), .1 * limits.linear_speed_m_s / 10)
    np.testing.assert_array_equal(timed[-1].position, goal_position)


def test_preset_retiming_starts_decelerating_before_speed_boundaries() -> None:
    origin = np.zeros(3)
    rotation = np.eye(3)
    frames = [TaskFrame(np.array([0., 0., -.010 * i]), rotation, False, "Descend")
              for i in range(1, 50)]
    bands = {-1: (.38, .55), 19: (.22, .32), 34: (.10, .16)}
    limits = MotionLimits(linear_speed_m_s=.150)
    timed, mapped = retime_preset_frames(
        frames, origin, rotation, limits, speed_bands=bands, blend_speed_at={19, 34},
    )
    speeds = -np.diff([0., *(frame.position[2] for frame in timed)]) / .015
    for anchor in (19, 34):
        index = mapped[anchor]
        np.testing.assert_array_equal(timed[index].position, frames[anchor].position)
        assert speeds[index - 2] > speeds[index - 1] > speeds[index]
        assert abs(speeds[index + 1] - speeds[index]) < .10
    assert np.max(speeds[mapped[34] + 1:]) <= .16 + 1e-10
    np.testing.assert_array_equal(timed[-1].position, frames[-1].position)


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
    assert not any(frame.phase == "Move near block" for frame in executor.frames)
    assert np.allclose(above_frames[-1].position[:2], moved_center[:2])
    assert above_frames[-1].position[2] > grasp_frames[-1].position[2]
    assert np.allclose(grasp_frames[-1].position[:2], moved_center[:2])
    plate_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_plate")
    assert np.allclose(place_frames[-1].position[:2], data.xpos[plate_body, :2])
    for frame in executor.frames:
        assert np.all(np.isfinite(frame.position))
        assert np.allclose(frame.rotation.T @ frame.rotation, np.eye(3), atol=1e-10)

    # Smooth S-curve motion may start slowly, but every planned motion frame must
    # still carry a nonzero Cartesian increment rather than inserting a hold.
    dwell_phases = {"Open gripper", "Close gripper", "Release block"}
    for previous, frame in zip(executor.frames, executor.frames[1:], strict=False):
        if frame.phase in dwell_phases:
            continue
        delta = np.concatenate((
            frame.position - previous.position,
            rotation_vector(previous.rotation.T @ frame.rotation),
        ))
        assert np.linalg.norm(delta) > 1e-12, frame.phase

    # The arm moves directly to the exact above-object pose. Only the final
    # vertical grasp descent uses the 52.5 mm/s precision speed.
    descent_positions = np.asarray([
        above_frames[-1].position,
        *(frame.position for frame in grasp_frames),
    ])
    assert np.max(np.linalg.norm(np.diff(descent_positions, axis=0), axis=1)) <= 0.0052501
    if len(place_frames) > 1:
        place_positions = np.asarray([frame.position for frame in place_frames])
        assert np.max(np.linalg.norm(np.diff(place_positions, axis=0), axis=1)) <= 0.0052501
    aligned_rotation = above_frames[-1].rotation
    for frame in grasp_frames:
        np.testing.assert_allclose(frame.rotation, aligned_rotation, atol=1e-12)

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
    gripper_envelope = panda_gripper_vertical_envelope(model)
    assert np.isclose(gripper_envelope.base_above_ee_m, 0.03743785, atol=1e-7)
    assert np.isclose(gripper_envelope.contact_upper_above_ee_m, 0.009, atol=1e-9)
    legal_grasp_offsets = gripper_envelope.object_center_offset_range(0.045)
    np.testing.assert_allclose(
        legal_grasp_offsets, (0.022562151, 0.036), atol=1e-9,
    )
    assert np.isclose(
        nominal_grasp_z - moved_center[2], np.mean(legal_grasp_offsets), atol=1e-12,
    )
    assert np.isclose(nominal_lift_z - nominal_grasp_z, 0.040)

    # Motion planning has no seed input. Replanning unchanged live geometry
    # always yields exactly the same plan.
    nominal_plan = [
        (frame.position.copy(), frame.rotation.copy(), frame.gripper_closed)
        for frame in executor.frames
    ]
    for _ in range(24):
        executor.start(BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation)
        assert len(executor.frames) == len(nominal_plan)
        for frame, (
            expected_position,
            expected_rotation,
            expected_gripper_closed,
        ) in zip(executor.frames, nominal_plan, strict=True):
            np.testing.assert_allclose(frame.position, expected_position, atol=1e-12)
            np.testing.assert_allclose(frame.rotation, expected_rotation, atol=1e-12)
            assert frame.gripper_closed == expected_gripper_closed

    executor.start(BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation)
    for frame, (
        expected_position,
        expected_rotation,
        expected_gripper_closed,
    ) in zip(executor.frames, nominal_plan, strict=True):
        np.testing.assert_allclose(frame.position, expected_position, atol=1e-12)
        np.testing.assert_allclose(frame.rotation, expected_rotation, atol=1e-12)
        assert frame.gripper_closed == expected_gripper_closed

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
        executor.start(task_name, "Blocks", data, position, rotation)
        descend = [frame for frame in executor.frames if frame.phase == f"Descend to {label}"]
        assert descend and np.allclose(descend[-1].position[:2], data.xpos[body_id, :2])
        if label == "ball":
            radius = float(model.geom_size[
                mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_GEOM, "teleop_ball_geom",
                ),
                0,
            ])
            envelope = panda_gripper_vertical_envelope(model)
            expected_grasp_z = float(
                data.xpos[body_id, 2]
                + envelope.bottom_first_center_offset(radius)
            )
            assert np.isclose(descend[-1].position[2], expected_grasp_z)
        assert executor.frames[-1].phase == f"Release {label}"
        close_index = next(index for index, frame in enumerate(executor.frames) if frame.phase == "Close gripper")
        for frame in executor.frames[close_index:]:
            np.testing.assert_allclose(frame.rotation, executor.frames[close_index].rotation, atol=1e-12)


def test_trajectory_commands_stream_every_precomputed_frame_once() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    SceneManager(model).activate(data, "Blocks")
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model)
    executor.start(BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation)
    expected = list(executor.frames)

    commands = []
    while executor.active:
        command = executor.trajectory_command()
        assert command is not None
        commands.append(command)

    assert len(commands) == len(expected)
    assert executor.trajectory_command() is None
    for command, frame in zip(commands, expected, strict=True):
        np.testing.assert_allclose(command.position, frame.position, atol=0.0)
        np.testing.assert_allclose(command.rotation, frame.rotation, atol=0.0)
        assert command.gripper_closed == frame.gripper_closed


def test_absolute_plan_is_offline_compiled_to_exact_6_plus_1_actions() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    SceneManager(model).activate(data, "Blocks")
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model)
    executor.start(
        BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation,
    )

    assert len(executor.actions) == len(executor.frames)
    integrated_position = position.copy()
    integrated_rotation = rotation.copy()
    for action, frame in zip(
        executor.actions, executor.frames, strict=True,
    ):
        assert action.value.shape == (7,)
        integrated_position += action.value[:3]
        integrated_rotation = (
            rotation_matrix(action.value[3:6]) @ integrated_rotation
        )
        np.testing.assert_allclose(
            integrated_position, frame.position, atol=1e-12,
        )
        np.testing.assert_allclose(
            integrated_rotation, frame.rotation, atol=1e-12,
        )
        assert action.gripper_closed == frame.gripper_closed


def test_rate_scaled_increment_stream_holds_zero_and_composes_skips() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    SceneManager(model).activate(data, "Blocks")
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model)
    executor.start(
        BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation,
    )

    integrated_position = position.copy()
    integrated_rotation = rotation.copy()
    first = executor.rate_scaled_trajectory_action(0.5)
    held = executor.rate_scaled_trajectory_action(0.5)
    second = executor.rate_scaled_trajectory_action(0.5)
    assert first is not None and held is not None and second is not None
    assert np.count_nonzero(held.value[:6]) == 0
    for action in (first, held, second):
        integrated_position += action.value[:3]
        integrated_rotation = (
            rotation_matrix(action.value[3:6]) @ integrated_rotation
        )
    np.testing.assert_allclose(
        integrated_position, executor.frames[1].position, atol=1e-12,
    )
    np.testing.assert_allclose(
        integrated_rotation, executor.frames[1].rotation, atol=1e-12,
    )

    merged = executor.rate_scaled_trajectory_action(2.0)
    assert merged is not None
    integrated_position += merged.value[:3]
    integrated_rotation = (
        rotation_matrix(merged.value[3:6]) @ integrated_rotation
    )
    np.testing.assert_allclose(
        integrated_position, executor.frames[3].position, atol=1e-12,
    )
    np.testing.assert_allclose(
        integrated_rotation, executor.frames[3].rotation, atol=1e-12,
    )


def test_live_speed_scale_controls_preset_playback_rate() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    SceneManager(model).activate(data, "Blocks")
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model)
    executor.start(BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation)
    expected = list(executor.frames)

    first = executor.rate_scaled_trajectory_command(0.5)
    held = executor.rate_scaled_trajectory_command(0.5)
    second = executor.rate_scaled_trajectory_command(0.5)
    assert first is not None and held is not None and second is not None
    np.testing.assert_allclose(first.position, expected[0].position)
    np.testing.assert_allclose(held.position, expected[0].position)
    np.testing.assert_allclose(second.position, expected[1].position)

    # Changing the live multiplier to 2x consumes two source frames on the
    # next controller tick without rebuilding the geometric trajectory.
    faster = executor.rate_scaled_trajectory_command(2.0)
    assert faster is not None
    np.testing.assert_allclose(faster.position, expected[3].position)
    assert executor.index == 4


def test_live_speed_scale_controls_gripper_rate() -> None:
    base_step = scaled_gripper_control_step(0.08, 0.001, 1.0)
    np.testing.assert_allclose(
        scaled_gripper_control_step(0.08, 0.001, 0.5),
        0.5 * base_step,
    )
    np.testing.assert_allclose(
        scaled_gripper_control_step(0.08, 0.001, 2.0),
        2.0 * base_step,
    )


def test_recording_can_start_at_first_moving_trajectory_frame() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    SceneManager(model).activate(data, "Blocks")
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model)
    executor.start(BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation)

    assert executor.frames[0].phase != "Open gripper"
    assert not executor.frames[0].gripper_closed
    assert np.linalg.norm(executor.actions[0].value[:6]) > 1e-12

    command = executor.first_moving_trajectory_command(position, rotation)
    assert command is not None
    action_norm = np.linalg.norm(np.concatenate((
        command.position - position,
        rotation_vector(rotation.T @ command.rotation),
    )))
    assert action_norm > 1e-12
    assert executor.index == 1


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
    executor.start(task_name, "Blocks", data, position, rotation)
    ik = IpoptIK(model, handles)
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
            joint_target, diagnostics = ik.solve(data, target, active)
            assert diagnostics.feasible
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
        ManipulationPhase.PREGRASP,
        ManipulationPhase.GRASP,
        ManipulationPhase.POSTGRASP,
        ManipulationPhase.RELEASE,
    }, observed_phases
    object_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, object_body_name)
    plate_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_plate")
    horizontal_error = np.linalg.norm(data.xpos[object_body, :2] - data.xpos[plate_body, :2])
    assert horizontal_error < 0.055, (data.xpos[object_body].copy(), data.xpos[plate_body].copy())
    if obstacle_start is not None:
        cylinder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_cylinder")
        assert np.linalg.norm(data.xpos[cylinder_id, :2] - obstacle_start[:2]) < 0.020


def test_block_to_plate_executes_in_physics() -> None:
    _object_to_plate_executes_in_physics(
        BLOCK_TO_PLATE_TASK, "teleop_tall_block",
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
    test_trajectory_commands_stream_every_precomputed_frame_once()
    test_absolute_plan_is_offline_compiled_to_exact_6_plus_1_actions()
    test_rate_scaled_increment_stream_holds_zero_and_composes_skips()
    test_live_speed_scale_controls_preset_playback_rate()
    test_recording_can_start_at_first_moving_trajectory_frame()
    test_transfer_height_adapts_to_obstacles()
    test_block_to_plate_executes_in_physics()
    test_round_objects_execute_in_physics()
    test_block_executes_over_cylinder_obstacle()
    print("Preset task planning checks passed")
