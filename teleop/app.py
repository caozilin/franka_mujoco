from __future__ import annotations

import argparse
import math
import time

import mujoco
import mujoco.viewer
import numpy as np

from .config import (
    DEFAULT_FINGER_SLIDE_FRICTION,
    DEFAULT_GRIPPER_FORCE_SCALE,
    DEFAULT_MAX_GRIPPER_FORCE,
    DEFAULT_MAX_PHYSICS_TIMESTEP,
    DOF_LABELS,
    FRANKA_HOME_Q,
    GRIPPER_CLOSED_CTRL,
    GRIPPER_OPEN_CTRL,
    GRIPPER_TRAVEL_TIME,
    SCENE_PATH,
    TELEOP_DT,
    VIEWER_REFRESH_HZ,
)
from .ik import IKDiagnostics, NullspaceIK, TargetPose
from .impedance import OperationalSpaceImpedance
from .camera_randomization import FrontCameraRandomizer, focus_on_world_x
from .math3d import action_from_pressed, apply_action, project_rotation_target, rotation_error_in_frame, rotation_matrix, rotation_vector, rpy_from_matrix
from .model import RobotHandles, configure_contact_solver, configure_gripper, ee_pose, find_handles, set_home
from .preset_tasks import PresetTaskExecutor
from .ui import KeyboardPanel
from .recording import EvaluationRecorder, TrajectoryRecorder
from .recording import IDLE_JOINT_MOVEMENT_THRESHOLD_RAD
from .scenes import SceneManager
from .table_randomization import TableRandomizer
from .windows import schedule_mujoco_viewer_placement
from ranged_ik import RangedIK
from ranged_ik.objective import ObjectiveSettings
from ranged_ik.types import OptimizerSettings


_WRIST_CAMERA_BASE_POS = np.array((0.058, 0.0, 0.010))
# Final fixed mounting pitch is -36 degrees: the original -18-degree mount
# plus the formerly ephemeral -18-degree live trim.
_WRIST_CAMERA_BASE_QUAT = np.array((0.218508152, 0.672498467, 0.672498467, 0.218508152))


def _set_wrist_camera_calibration(model: mujoco.MjModel, camera_id: int, x_offset: float, z_offset: float, pitch_deg: float) -> None:
    """Apply interactive trims relative to the fixed XML D435 calibration."""
    half_angle = math.radians(pitch_deg) * 0.5
    # Left composition applies the calibration rotation about the flange/mount
    # Y axis, independent of the camera's fixed roll correction.
    pitch_quat = np.array((math.cos(half_angle), 0.0, math.sin(half_angle), 0.0))
    w1, x1, y1, z1 = _WRIST_CAMERA_BASE_QUAT
    w2, x2, y2, z2 = pitch_quat
    model.cam_pos[camera_id] = _WRIST_CAMERA_BASE_POS + np.array((x_offset, 0.0, z_offset))
    model.cam_quat[camera_id] = np.array((
        w2 * w1 - x2 * x1 - y2 * y1 - z2 * z1,
        w2 * x1 + x2 * w1 + y2 * z1 - z2 * y1,
        w2 * y1 - x2 * z1 + y2 * w1 + z2 * x1,
        w2 * z1 + x2 * y1 - y2 * x1 + z2 * w1,
    ))


def _camera_local_pitch(base_quat: np.ndarray, pitch_deg: float) -> np.ndarray:
    """Offline helper for a fixed camera's local-horizontal pitch calibration."""
    half_angle = math.radians(pitch_deg) * 0.5
    local_pitch = np.array((math.cos(half_angle), math.sin(half_angle), 0.0, 0.0))
    result = np.empty(4)
    mujoco.mju_mulQuat(result, base_quat, local_pitch)
    return result


def _front_camera_center_pose(
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    x_offset: float,
    z_offset: float,
    pitch_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the optional calibration-adjusted centre of domain randomization."""
    position = base_pos + np.array((x_offset, 0.0, z_offset))
    return position, _camera_local_pitch(base_quat, pitch_deg)


def _has_enabled_command(pressed: set[str], active: np.ndarray) -> bool:
    key_groups = (("w", "s"), ("a", "d"), ("i", "k"), ("q", "e"), ("u", "o"), ("j", "l"))
    return any(active[index] and any(key in pressed for key in keys) for index, keys in enumerate(key_groups))


def _reconcile_target_after_toggle(
    target: TargetPose,
    position: np.ndarray,
    rotation: np.ndarray,
    toggled: tuple[int, ...],
    active_dofs: np.ndarray,
    tolerance_rotation: np.ndarray | None,
) -> None:
    """Prevent target jumps when a released dimension is recovered."""
    for index in toggled:
        if index < 3:
            target.position[index] = position[index]
    if tolerance_rotation is not None and any(index >= 3 for index in toggled):
        goal_relative = rotation_vector(tolerance_rotation.T @ target.rotation)
        actual_relative = rotation_vector(tolerance_rotation.T @ rotation)
        for index in toggled:
            if index >= 3:
                local_index = index - 3
                goal_relative[local_index] = actual_relative[local_index] if active_dofs[index] else 0.0
        goal_relative *= active_dofs[3:]
        target.rotation = tolerance_rotation @ rotation_matrix(goal_relative)
    elif any(index >= 3 for index in toggled):
        # A rotation target is represented as a matrix; synchronizing it when
        # changing angular constraints prevents re-enabling a stale orientation.
        target.rotation = rotation.copy()


def run(args: argparse.Namespace) -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    wrist_camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_camera")
    front_camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
    if wrist_camera_id < 0:
        raise RuntimeError("The Panda model is missing wrist_camera.")
    if front_camera_id < 0:
        raise RuntimeError("The scene is missing front_view.")
    front_camera_base_pos = model.cam_pos[front_camera_id].copy()
    front_camera_base_quat = model.cam_quat[front_camera_id].copy()
    work_surface_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    if work_surface_id < 0:
        raise RuntimeError("The scene is missing work_surface for camera focus calibration.")
    front_camera_focus = focus_on_world_x(
        front_camera_base_pos,
        front_camera_base_quat,
        float(model.body_pos[work_surface_id, 0]),
    )
    front_camera_randomizer = FrontCameraRandomizer(
        front_camera_base_pos, front_camera_base_quat, front_camera_focus,
    )
    table_randomizer = TableRandomizer(model.body_pos[work_surface_id])
    handles: RobotHandles = find_handles(model)
    configure_contact_solver(model, args.physics_timestep)
    configure_gripper(model, handles, args.gripper_force_scale, args.max_gripper_force, args.finger_friction)
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    scene_manager = SceneManager(model)
    scene_manager.activate(data, "Blocks")
    preset_task = PresetTaskExecutor(model)

    position, rotation = ee_pose(data, handles)
    target = TargetPose(position, rotation)
    home_position, home_rotation = position.copy(), rotation.copy()
    dls_ik = NullspaceIK(model, handles)
    impedance = OperationalSpaceImpedance(model, handles)
    # Full author-reference task weights are the single default experiment.
    objective_settings = ObjectiveSettings.reference_defaults()
    ranged_time_budget = float("inf") if args.ranged_max_time <= 0.0 else args.ranged_max_time
    ranged_ik = RangedIK(
        model,
        handles,
        OptimizerSettings(max_iterations=args.ranged_max_iterations, max_time_s=ranged_time_budget),
        objective_settings,
    )
    joint_target = FRANKA_HOME_Q.copy()
    # A 10 Hz planner produces joint-space waypoints.  The physics loop
    # linearly interpolates the actuator command at every 1 kHz step.
    joint_command = FRANKA_HOME_Q.copy()
    interpolation_start = joint_command.copy()
    interpolation_goal = joint_command.copy()
    interpolation_elapsed = TELEOP_DT
    initial_weights = np.array((objective_settings.position_weight, objective_settings.rotation_weight, objective_settings.velocity_weight, objective_settings.acceleration_weight, objective_settings.jerk_weight, objective_settings.joint_limit_weight, objective_settings.manipulability_weight, objective_settings.self_collision_weight))
    panel = None if args.no_gui else KeyboardPanel(initial_weights, camera_adjust_mode=args.camera_adjust)
    # Side-by-side 4:3 wrist and fixed tabletop-side camera streams.
    wrist_renderer = None if args.no_viewer or panel is None else mujoco.Renderer(model, height=300, width=400)
    side_renderer = None if args.no_viewer or panel is None else mujoco.Renderer(model, height=300, width=400)
    home_hold = False
    active_dofs = np.ones(6, dtype=bool)
    rotation_in_base = False
    tolerance_rotation: np.ndarray | None = None
    gripper_ctrl = GRIPPER_OPEN_CTRL
    gripper_speed = abs(GRIPPER_OPEN_CTRL - GRIPPER_CLOSED_CTRL) / GRIPPER_TRAVEL_TIME
    physics_dt = float(model.opt.timestep)
    teleop_accumulator = TELEOP_DT
    telemetry_accumulator = TELEOP_DT
    started = time.monotonic()
    diagnostics = IKDiagnostics(None, None, 0.0)
    evaluation_recorder = EvaluationRecorder()
    trajectory_recorder = TrajectoryRecorder()
    trajectory_previous_q = data.qpos[handles.qpos_ids].copy()
    dls_previous_q = joint_target.copy()
    dls_previous_q2 = joint_target.copy()
    previous_controller_mode = "ranged"
    active_scene_name = scene_manager.current_name
    evaluation_commanded = False
    task_gripper_closed = False
    previous_front_camera_config: tuple[int, float, float, float] | None = None
    previous_domain_seed: int | None = None

    def step() -> bool:
        nonlocal active_dofs, rotation_in_base, tolerance_rotation, home_hold, joint_target, joint_command, gripper_ctrl
        nonlocal interpolation_start, interpolation_goal, interpolation_elapsed
        nonlocal teleop_accumulator, telemetry_accumulator, diagnostics, trajectory_previous_q, evaluation_commanded
        nonlocal dls_previous_q, dls_previous_q2, previous_controller_mode, active_scene_name, task_gripper_closed
        nonlocal previous_front_camera_config, previous_domain_seed
        pressed: set[str] = set()
        gripper_closed = False
        reset = False
        toggled: tuple[int, ...] = ()
        controller_mode = "ranged"
        if panel is not None:
            snapshot = panel.snapshot()
            if not panel.running:
                return False
            pressed = snapshot.pressed
            gripper_closed = snapshot.gripper_closed
            reset = snapshot.home_requested
            toggled = snapshot.toggled_dofs
            active_dofs = snapshot.active_dofs
            rotation_in_base = snapshot.rotation_in_base
            controller_mode = snapshot.controller_mode
            _set_wrist_camera_calibration(
                model,
                wrist_camera_id,
                snapshot.camera_x_offset,
                snapshot.camera_z_offset,
                snapshot.camera_pitch_offset_deg,
            )
            front_camera_config = (
                snapshot.domain_seed,
                snapshot.main_camera_x_offset,
                snapshot.main_camera_z_offset,
                snapshot.main_camera_pitch_offset_deg,
            )
            if front_camera_config != previous_front_camera_config:
                center_position, center_quaternion = _front_camera_center_pose(
                    front_camera_base_pos,
                    front_camera_base_quat,
                    snapshot.main_camera_x_offset,
                    snapshot.main_camera_z_offset,
                    snapshot.main_camera_pitch_offset_deg,
                )
                randomized_pose = front_camera_randomizer.sample(
                    snapshot.domain_seed, center_position, center_quaternion,
                )
                model.cam_pos[front_camera_id] = randomized_pose.position
                model.cam_quat[front_camera_id] = randomized_pose.quaternion
                previous_front_camera_config = front_camera_config
            if snapshot.domain_seed != previous_domain_seed:
                preset_task.cancel("cancelled by domain change")
                randomized_table = table_randomizer.sample(snapshot.domain_seed)
                model.body_pos[work_surface_id] = randomized_table.position
                scene_manager.set_workspace_offset(data, randomized_table.offset)
                previous_domain_seed = snapshot.domain_seed
            if snapshot.scene_name != active_scene_name:
                preset_task.cancel("cancelled by scene change")
                scene_manager.activate(data, snapshot.scene_name)
                active_scene_name = snapshot.scene_name
            # In DLS mode these weights parameterise only the displayed
            # objective; they never enter the DLS velocity computation.
            ranged_ik.set_objective_weights(snapshot.objective_weights)
            if controller_mode != previous_controller_mode:
                # Both controller implementations own internal motion state.
                # Restarting from the actual configuration prevents a stale
                # PANOC warm start or DLS history from causing a mode-change
                # jump in the interpolated actuator command.
                current_q = data.qpos[handles.qpos_ids].copy()
                joint_target = joint_command = current_q.copy()
                interpolation_start = interpolation_goal = current_q.copy()
                interpolation_elapsed = TELEOP_DT
                dls_previous_q = current_q.copy()
                dls_previous_q2 = current_q.copy()
                dls_ik.reset()
                ranged_ik.reset()
                home_hold = False
                previous_controller_mode = controller_mode
            if snapshot.toggle_evaluation:
                evaluation_recorder.toggle()
            if snapshot.toggle_trajectory:
                trajectory_recorder.toggle_recording()
                trajectory_previous_q = data.qpos[handles.qpos_ids].copy()
            if snapshot.play_trajectory:
                position, rotation = ee_pose(data, handles)
                target.position = position
                target.rotation = rotation if tolerance_rotation is None else project_rotation_target(rotation, tolerance_rotation, active_dofs[3:])
                trajectory_recorder.start_playback()
            if snapshot.execute_preset_task:
                current_position, current_rotation = ee_pose(data, handles)
                try:
                    preset_task.start(snapshot.preset_task_name, active_scene_name, data, current_position, current_rotation)
                    task_gripper_closed = False
                    home_hold = False
                    trajectory_recorder.playing = False
                    current_q = data.qpos[handles.qpos_ids].copy()
                    joint_target = joint_command = current_q.copy()
                    interpolation_start = interpolation_goal = current_q.copy()
                    interpolation_elapsed = TELEOP_DT
                    dls_previous_q = current_q.copy()
                    dls_previous_q2 = current_q.copy()
                    dls_ik.reset()
                    ranged_ik.reset()
                    teleop_accumulator = TELEOP_DT
                except (RuntimeError, ValueError) as error:
                    preset_task.cancel(str(error))
            if preset_task.active and any(key in pressed for key in "wasdikqejuol"):
                preset_task.cancel("cancelled by manual motion")
            if preset_task.active:
                gripper_closed = task_gripper_closed
            panel.preset_task_status(preset_task.status)
            panel.recording_state(evaluation_recorder.recording, trajectory_recorder.recording, trajectory_recorder.playing, trajectory_recorder.progress)
            current_position, current_rotation = ee_pose(data, handles)
            if snapshot.set_tolerance_frame:
                tolerance_rotation = current_rotation.copy()
                target.rotation = current_rotation.copy()
                ranged_ik.reset()
                dls_ik.reset()
            _reconcile_target_after_toggle(target, current_position, current_rotation, toggled, active_dofs, tolerance_rotation)

        if reset:
            preset_task.cancel("cancelled by Home")
            if controller_mode == "impedance":
                # Torque mode has no joint-space Home servo.  H therefore
                # restores the official Home *end-effector* task pose.
                home_hold = False
                target.position, target.rotation = home_position.copy(), home_rotation.copy()
                if tolerance_rotation is not None:
                    target.rotation = project_rotation_target(target.rotation, tolerance_rotation, active_dofs[3:])
                current_q = data.qpos[handles.qpos_ids].copy()
                joint_target = joint_command = current_q
                interpolation_start = interpolation_goal = current_q.copy()
                interpolation_elapsed = TELEOP_DT
            else:
                home_hold = True
                joint_target = FRANKA_HOME_Q.copy()
                interpolation_start = joint_command.copy()
                interpolation_goal = FRANKA_HOME_Q.copy()
                interpolation_elapsed = 0.0
                ranged_ik.reset()
                dls_previous_q = FRANKA_HOME_Q.copy()
                dls_previous_q2 = FRANKA_HOME_Q.copy()
                teleop_accumulator = 0.0
        if home_hold and _has_enabled_command(pressed, active_dofs):
            home_hold = False
            joint_target = data.qpos[handles.qpos_ids].copy()
            joint_command = joint_target.copy()
            interpolation_start = joint_command.copy()
            interpolation_goal = joint_command.copy()
            interpolation_elapsed = TELEOP_DT
            position, rotation = ee_pose(data, handles)
            target.position = position
            target.rotation = rotation if tolerance_rotation is None else project_rotation_target(rotation, tolerance_rotation, active_dofs[3:])
            teleop_accumulator = TELEOP_DT

        teleop_accumulator += physics_dt
        if home_hold:
            joint_target = FRANKA_HOME_Q.copy()
            interpolation_goal = joint_target.copy()
            diagnostics = IKDiagnostics(None, None, 0.0)
            teleop_accumulator = 0.0
        else:
            while teleop_accumulator + 1e-12 >= TELEOP_DT:
                task_command = None
                if preset_task.active:
                    current_position, current_rotation = ee_pose(data, handles)
                    task_command = preset_task.command(current_position, current_rotation, active_dofs, tolerance_rotation)
                replay_step = None if task_command is not None else trajectory_recorder.next_step()
                if task_command is not None:
                    target.position = task_command.position
                    target.rotation = task_command.rotation
                    if tolerance_rotation is not None:
                        target.rotation = project_rotation_target(target.rotation, tolerance_rotation, active_dofs[3:])
                    task_gripper_closed = task_command.gripper_closed
                    gripper_closed = task_gripper_closed
                    evaluation_commanded = True
                elif replay_step is not None:
                    target.position, target.rotation = apply_action(target.position, target.rotation, replay_step.action, active_dofs, replay_step.rotation_in_base, tolerance_rotation)
                    gripper_closed = replay_step.gripper_closed
                    evaluation_commanded = True
                else:
                    raw_action = action_from_pressed(pressed, TELEOP_DT)
                    target.position, target.rotation = apply_action(target.position, target.rotation, raw_action, active_dofs, rotation_in_base, tolerance_rotation)
                    evaluation_commanded = bool(np.any(raw_action))
                    current_q = data.qpos[handles.qpos_ids]
                    movement = float(np.linalg.norm(current_q - trajectory_previous_q))
                    trajectory_previous_q = current_q.copy()
                    trajectory_recorder.append(raw_action, gripper_closed, rotation_in_base, include=evaluation_commanded or movement >= IDLE_JOINT_MOVEMENT_THRESHOLD_RAD)
                if controller_mode == "impedance":
                    # The 1 kHz loop below directly produces J.T @ wrench;
                    # there is intentionally no IK update at this layer.
                    pass
                elif controller_mode == "dls":
                    qdot, dls_diagnostics = dls_ik.solve(data, target, active_dofs, tolerance_rotation)
                    joint_target = np.clip(joint_target + qdot * TELEOP_DT, handles.joint_lower, handles.joint_upper)
                    diagnostics = ranged_ik.evaluate_objective(
                        joint_target, target, active_dofs, dls_previous_q, dls_previous_q2,
                        nullspace_speed=dls_diagnostics.nullspace_speed, tolerance_rotation=tolerance_rotation,
                    )
                    dls_previous_q2 = dls_previous_q.copy()
                    dls_previous_q = joint_target.copy()
                else:
                    joint_target, diagnostics = ranged_ik.solve(data, target, active_dofs, tolerance_rotation)
                # Start each segment at the last commanded point, so a new
                # waypoint never introduces a discontinuity at 10 Hz.
                interpolation_start = joint_command.copy()
                interpolation_goal = joint_target.copy()
                interpolation_elapsed = 0.0
                teleop_accumulator -= TELEOP_DT

        interpolation_elapsed = min(TELEOP_DT, interpolation_elapsed + physics_dt)
        alpha = interpolation_elapsed / TELEOP_DT
        joint_command = (1.0 - alpha) * interpolation_start + alpha * interpolation_goal
        if controller_mode == "impedance":
            impedance.set_enabled(True)
            data.ctrl[handles.actuator_ids] = 0.0
            arm_torque, diagnostics = impedance.torque(data, target, active_dofs, tolerance_rotation)
            data.qfrc_applied[handles.dof_ids] = arm_torque
        else:
            impedance.set_enabled(False)
            data.ctrl[handles.actuator_ids] = joint_command
            data.qfrc_applied[handles.dof_ids] = 0.0

        gripper_target = GRIPPER_CLOSED_CTRL if gripper_closed else GRIPPER_OPEN_CTRL
        max_step = gripper_speed * physics_dt
        gripper_ctrl += float(np.clip(gripper_target - gripper_ctrl, -max_step, max_step))
        data.ctrl[handles.gripper_id] = gripper_ctrl
        mujoco.mj_step(model, data)

        telemetry_accumulator += physics_dt
        if panel is not None and telemetry_accumulator + 1e-12 >= TELEOP_DT:
            telemetry_accumulator %= TELEOP_DT
            position, rotation = ee_pose(data, handles)
            # Translation is always base-frame. Rotation switches from the
            # legacy goal frame to the fixed tolerance frame after activation.
            if tolerance_rotation is None:
                rotation_goal_error = -rotation_vector(target.rotation.T @ rotation)
                tolerance_deg = None
            else:
                tolerated_rotation = rotation_error_in_frame(rotation, target.rotation, tolerance_rotation)
                rotation_goal_error = -tolerated_rotation
                tolerance_deg = np.degrees(tolerated_rotation)
            goal_error = np.concatenate((target.position - position, rotation_goal_error))
            # Released Cartesian dimensions are not tasks.  Show their task
            # error as zero rather than a stale unconstrained pose difference.
            goal_error[~active_dofs] = 0.0
            panel.telemetry(np.degrees(data.qpos[handles.qpos_ids]), position, np.degrees(rpy_from_matrix(rotation)), goal_error, diagnostics, home_hold, tolerance_deg)
            summary = evaluation_recorder.sample(target.position, target.rotation, position, rotation, data.qpos[handles.qpos_ids], diagnostics.manipulability, TELEOP_DT, commanded=evaluation_commanded)
            panel.evaluation(summary, evaluation_recorder.recording)
            panel.recording_state(evaluation_recorder.recording, trajectory_recorder.recording, trajectory_recorder.playing, trajectory_recorder.progress)
            panel.preset_task_status(preset_task.status)
            if wrist_renderer is not None:
                wrist_renderer.update_scene(data, camera="wrist_camera")
                assert side_renderer is not None
                side_renderer.update_scene(data, camera="table_side_view")
                # The fixed side camera is mounted from the opposite side of
                # the workcell; mirror only its horizontal image axis so the
                # UI retains the requested left/right convention.
                panel.camera_frames(wrist_renderer.render(), np.flip(side_renderer.render(), axis=1))
        return True

    if args.no_viewer:
        while args.duration is None or time.monotonic() - started < args.duration:
            if not step():
                break
        if panel is not None:
            panel.close()
        if wrist_renderer is not None:
            wrist_renderer.close()
        if side_renderer is not None:
            side_renderer.close()
        return

    steps_per_frame = max(1, int(round((1.0 / VIEWER_REFRESH_HZ) / physics_dt)))
    simulated_frame_dt = steps_per_frame * physics_dt
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        schedule_mujoco_viewer_placement()
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = front_camera_id
        while viewer.is_running():
            if args.duration is not None and time.monotonic() - started >= args.duration:
                break
            frame_started = time.monotonic()
            for _ in range(steps_per_frame):
                if not step():
                    return
            viewer.sync()
            remaining = simulated_frame_dt - (time.monotonic() - frame_started)
            if remaining > 0.0:
                time.sleep(remaining)
    if panel is not None:
        panel.close()
    if wrist_renderer is not None:
        wrist_renderer.close()
    if side_renderer is not None:
        side_renderer.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MuJoCo Panda teleoperation with live RangedIK and DLS selection.")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--camera-adjust", choices=("none", "main", "wrist"), default="none", help="Enable keyboard camera calibration for the selected view; default: none.")
    parser.add_argument("--gripper-force-scale", type=float, default=DEFAULT_GRIPPER_FORCE_SCALE)
    parser.add_argument("--max-gripper-force", type=float, default=DEFAULT_MAX_GRIPPER_FORCE)
    parser.add_argument("--finger-friction", type=float, default=DEFAULT_FINGER_SLIDE_FRICTION)
    parser.add_argument("--physics-timestep", type=float, default=DEFAULT_MAX_PHYSICS_TIMESTEP)
    parser.add_argument("--ranged-max-iterations", type=int, default=100, help="PANOC iteration ceiling (the author branch's default is 100).")
    parser.add_argument("--ranged-max-time", type=float, default=0.095, help="Per-update time budget in seconds; set 0 to disable for offline reference runs.")
    return parser.parse_args()
