from __future__ import annotations

import argparse
import math
import time

import mujoco
import mujoco.viewer
import numpy as np

from ..config import (
    DEFAULT_FINGER_SLIDE_FRICTION,
    DEFAULT_GRIPPER_FORCE_SCALE,
    DEFAULT_MAX_GRIPPER_FORCE,
    DEFAULT_MAX_PHYSICS_TIMESTEP,
    DOF_LABELS,
    FRANKA_HOME_Q,
    GRIPPER_CLOSED_CTRL,
    GRIPPER_OPEN_CTRL,
    GRIPPER_TRAVEL_TIME,
    TELEOP_DT,
    VIEWER_REFRESH_HZ,
)
from ..control.dls import IKDiagnostics, NullspaceIK, TargetPose
from ..control.impedance import OperationalSpaceImpedance
from ..tasks.phases import PhaseClassifier
from ..simulation.randomization.camera import FrontCameraRandomizer, focus_on_world_x
from ..simulation.cameras import set_wrist_camera_calibration
from ..simulation.randomization.light import LightRandomizer
from ..simulation.randomization.objects import ObjectLayoutLimits, ObjectLayoutRandomizer
from ..geometry import action_from_pressed, apply_action, continuous_rotation_vector, rotation_error_in_frame
from ..simulation.robot import RobotHandles, configure_contact_solver, configure_gripper, ee_pose, find_handles, set_gripper_fully_open, set_home
from ..tasks.planning.presets import PresetTaskExecutor
from .ui import KeyboardPanel
from ..benchmark.metrics import EvaluationRecorder
from .recording import TrajectoryRecorder
from .recording import IDLE_JOINT_MOVEMENT_THRESHOLD_RAD
from ..tolerance.state import RotationalToleranceState
from ..simulation.scenes import SceneManager
from ..simulation.loader import load_scene_model
from ..simulation.randomization.table import TableRandomizer
from .windows import schedule_mujoco_viewer_placement
from ..control.ranged_ik import RangedIK
from ..control.ranged_ik.objective import ObjectiveSettings
from ..control.ranged_ik.types import OptimizerSettings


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
    # Ranged rotational axes still accept commands and update the centres of
    # their valid intervals. Only released translations suppress keyboard input.
    return any((index >= 3 or active[index]) and any(key in pressed for key in keys) for index, keys in enumerate(key_groups))


def _reconcile_target_after_toggle(
    target: TargetPose,
    position: np.ndarray,
    optimized_rotation: np.ndarray,
    toggled: tuple[int, ...],
    active_dofs: np.ndarray,
    rotational_tolerance: RotationalToleranceState,
) -> None:
    """Prevent target jumps when a free/ranged dimension is recovered."""
    for index in toggled:
        if index < 3:
            target.position[index] = position[index]
    rotational_toggles = tuple(index - 3 for index in toggled if index >= 3)
    if rotational_toggles:
        target.rotation = rotational_tolerance.reconcile_modes(
            target.rotation, optimized_rotation, active_dofs[3:], rotational_toggles,
        )


def _apply_target_action(
    target: TargetPose,
    action: np.ndarray,
    active_dofs: np.ndarray,
    rotation_in_base: bool,
    rotational_tolerance: RotationalToleranceState,
) -> None:
    """Apply translation and update the complete commanded target pose."""
    translation_only = np.asarray(action, dtype=float).copy()
    translation_only[3:] = 0.0
    target.position, _ = apply_action(
        target.position, target.rotation, translation_only, active_dofs, rotation_in_base,
    )
    rotational_tolerance.update_intent(
        np.asarray(action, dtype=float)[3:], target.rotation, rotation_in_base, TELEOP_DT,
    )
    target.rotation = rotational_tolerance.apply_increment(
        target.rotation, np.asarray(action, dtype=float)[3:], rotation_in_base,
    )


def run(args: argparse.Namespace) -> str | None:
    """Run one isolated scene and return the next scene requested by the UI."""
    model = load_scene_model(args.scene)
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
    light_randomizer = LightRandomizer(model)
    handles: RobotHandles = find_handles(model)
    configure_contact_solver(model, args.physics_timestep)
    configure_gripper(model, handles, args.gripper_force_scale, args.max_gripper_force, args.finger_friction)
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    scene_manager = SceneManager(model, loaded_scene=args.scene)
    scene_manager.activate(data, args.scene)
    object_layout_randomizer = ObjectLayoutRandomizer(
        model, scene_manager,
        limits=ObjectLayoutLimits(minimum_clearance_m=args.object_clearance),
    )
    preset_task = PresetTaskExecutor(model)
    gripper_phase_classifier = PhaseClassifier(model)

    position, rotation = ee_pose(data, handles)
    target = TargetPose(position, rotation)
    home_position, home_rotation = position.copy(), rotation.copy()
    # Each stage owns an independent rotational target and tolerance frame.
    # Both begin at the official Home EE orientation and can be edited or
    # captured independently in the UI.
    rotational_tolerance = RotationalToleranceState(
        target=home_rotation, frame=home_rotation,
    )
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
    panel = None if args.no_gui else KeyboardPanel(
        initial_weights, camera_adjust_mode=args.camera_adjust,
        initial_scene=args.scene,
        initial_tolerance_frame_rotvec_deg=np.degrees(continuous_rotation_vector(
            home_rotation, np.array((np.pi, 0.0, 0.0)),
        )),
        initial_target_rotvec_deg=np.degrees(continuous_rotation_vector(
            home_rotation, np.array((np.pi, 0.0, 0.0)),
        )),
    )
    # Side-by-side 4:3 wrist and fixed tabletop-side camera streams.
    wrist_renderer = None if args.no_viewer or panel is None else mujoco.Renderer(model, height=300, width=400)
    side_renderer = None if args.no_viewer or panel is None else mujoco.Renderer(model, height=300, width=400)
    home_hold = False
    active_dofs = np.ones(6, dtype=bool)
    rotation_in_base = False
    gripper_ctrl = GRIPPER_OPEN_CTRL
    gripper_speed = abs(GRIPPER_OPEN_CTRL - GRIPPER_CLOSED_CTRL) / GRIPPER_TRAVEL_TIME
    physics_dt = float(model.opt.timestep)
    teleop_accumulator = TELEOP_DT
    telemetry_accumulator = TELEOP_DT
    gripper_phase_accumulator = TELEOP_DT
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
    requested_scene: str | None = None
    last_rotation_task_error = np.zeros(3)

    def step() -> bool:
        nonlocal active_dofs, rotation_in_base, home_hold, joint_target, joint_command, gripper_ctrl
        nonlocal interpolation_start, interpolation_goal, interpolation_elapsed
        nonlocal teleop_accumulator, telemetry_accumulator, gripper_phase_accumulator, diagnostics, trajectory_previous_q, evaluation_commanded
        nonlocal dls_previous_q, dls_previous_q2, previous_controller_mode, active_scene_name, task_gripper_closed
        nonlocal previous_front_camera_config, previous_domain_seed, requested_scene
        nonlocal last_rotation_task_error
        pressed: set[str] = set()
        gripper_closed = False
        reset = False
        toggled: tuple[int, ...] = ()
        controller_mode = "ranged"
        teleop_speed_scale = 1.0
        if panel is not None:
            snapshot = panel.snapshot()
            if not panel.running:
                return False
            pressed = snapshot.pressed
            gripper_closed = snapshot.gripper_closed
            reset = snapshot.home_requested
            toggled = snapshot.toggled_dofs
            active_dofs = snapshot.active_dofs
            previous_active_stage = rotational_tolerance.active_stage
            if snapshot.active_stage == 1:
                # Transition inherits the preceding stable phase's coordinate
                # system. Only its modes change (all rotation axes Specific).
                rotational_tolerance.active_stage = 1
            else:
                rotational_tolerance.configure_stage(
                    snapshot.active_stage,
                    snapshot.rotation_tolerance_target,
                    snapshot.rotation_tolerance_frame,
                    snapshot.rotation_tolerance_rad,
                )
            if snapshot.active_stage != previous_active_stage:
                _, transition_rotation = ee_pose(data, handles)
                rotational_tolerance.handle_stage_transition(
                    previous_active_stage, snapshot.active_stage, transition_rotation,
                )
            if snapshot.capture_tolerance_target_stage is not None:
                _, captured_rotation = ee_pose(data, handles)
                panel.set_stage_target(snapshot.capture_tolerance_target_stage, captured_rotation)
                if snapshot.capture_tolerance_target_stage == snapshot.active_stage:
                    rotational_tolerance.configure_stage(
                        snapshot.active_stage, captured_rotation,
                        snapshot.rotation_tolerance_frame,
                        snapshot.rotation_tolerance_rad,
                    )
            if snapshot.capture_tolerance_frame_stage is not None:
                _, captured_rotation = ee_pose(data, handles)
                panel.set_stage_tolerance_frame(snapshot.capture_tolerance_frame_stage, captured_rotation)
                if snapshot.capture_tolerance_frame_stage == snapshot.active_stage:
                    rotational_tolerance.configure_stage(
                        snapshot.active_stage,
                        snapshot.rotation_tolerance_target,
                        captured_rotation,
                        snapshot.rotation_tolerance_rad,
                    )
            rotation_in_base = snapshot.rotation_in_base
            teleop_speed_scale = snapshot.teleop_speed_scale
            controller_mode = snapshot.controller_mode
            set_wrist_camera_calibration(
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
                object_layout_randomizer.apply(data, snapshot.domain_seed)
                light_randomizer.apply(model, light_randomizer.sample(snapshot.domain_seed))
                previous_domain_seed = snapshot.domain_seed
            if snapshot.scene_name != active_scene_name:
                preset_task.cancel("cancelled by scene change")
                requested_scene = snapshot.scene_name
                return False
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
                recording_started = trajectory_recorder.toggle_recording()
                if recording_started:
                    # A new demonstration always starts from the same fully
                    # open, symmetric gripper state.  Set both physical finger
                    # slides before any trajectory sample can be appended.
                    preset_task.cancel("cancelled by trajectory recording")
                    task_gripper_closed = False
                    gripper_closed = False
                    gripper_ctrl = GRIPPER_OPEN_CTRL
                    panel.set_gripper(False)
                    set_gripper_fully_open(model, data, handles)
                    gripper_phase_classifier.reset()
                trajectory_previous_q = data.qpos[handles.qpos_ids].copy()
            if snapshot.play_trajectory:
                position, rotation = ee_pose(data, handles)
                target.position = position
                target.rotation = rotation
                trajectory_recorder.start_playback()
            if snapshot.execute_preset_task:
                current_position, current_rotation = ee_pose(data, handles)
                try:
                    preset_task.start(
                        snapshot.preset_task_name, active_scene_name, data,
                        current_position, current_rotation, snapshot.domain_seed,
                    )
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
            # Use FK of the optimizer/controller joint target, not the lagging
            # simulated pose, when a ranged axis is restored to specific.
            optimized_rotation = ranged_ik.kinematics.evaluate(joint_target).rotation
            _reconcile_target_after_toggle(
                target, current_position, optimized_rotation, toggled,
                active_dofs, rotational_tolerance,
            )

        # Explicit scalar tasks implement the paper's Specific-Goal and
        # Ranged-Goal-With-Equally-Valid-Goals rotation semantics. Translation
        # continues to use the existing active/free behavior.
        rotational_tolerance.ranged = ~active_dofs[3:]
        _, measured_rotation = ee_pose(data, handles)
        for local_axis in range(3):
            ranged_ik.set_axis_task(
                local_axis + 3,
                rotational_tolerance.task(local_axis, measured_rotation),
            )

        if reset:
            preset_task.cancel("cancelled by Home")
            rotational_tolerance.reset_intent()
            rotational_tolerance.clear_transition_bias()
            if controller_mode == "impedance":
                # Torque mode has no joint-space Home servo.  H therefore
                # restores the official Home *end-effector* task pose.
                home_hold = False
                target.position, target.rotation = home_position.copy(), home_rotation.copy()
                current_q = data.qpos[handles.qpos_ids].copy()
                joint_target = joint_command = current_q
                interpolation_start = interpolation_goal = current_q.copy()
                interpolation_elapsed = TELEOP_DT
            else:
                home_hold = True
                target.position, target.rotation = home_position.copy(), home_rotation.copy()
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
            target.rotation = rotation
            teleop_accumulator = TELEOP_DT

        teleop_accumulator += physics_dt
        if home_hold:
            joint_target = FRANKA_HOME_Q.copy()
            interpolation_goal = joint_target.copy()
            diagnostics = IKDiagnostics(None, None, 0.0)
            last_rotation_task_error[:] = 0.0
            teleop_accumulator = 0.0
        else:
            while teleop_accumulator + 1e-12 >= TELEOP_DT:
                # The stored target already contains the previously accepted
                # ranged-axis deviation while retaining any outstanding
                # Specific-axis goal. Do not replace it with full FK here.
                task_command = None
                if preset_task.active:
                    current_position, current_rotation = ee_pose(data, handles)
                    command_dofs = active_dofs.copy()
                    command_dofs[3:] = True
                    rotational_tolerance.update_intent(
                        np.zeros(3), target.rotation, rotation_in_base, TELEOP_DT,
                    )
                    task_command = preset_task.command(
                        current_position, current_rotation, command_dofs, rotational_tolerance.frame,
                    )
                replay_step = None if task_command is not None else trajectory_recorder.next_step()
                if task_command is not None:
                    target.position = task_command.position
                    target.rotation = task_command.rotation
                    task_gripper_closed = task_command.gripper_closed
                    gripper_closed = task_gripper_closed
                    evaluation_commanded = True
                elif replay_step is not None:
                    _apply_target_action(
                        target, replay_step.action, active_dofs,
                        replay_step.rotation_in_base, rotational_tolerance,
                    )
                    gripper_closed = replay_step.gripper_closed
                    evaluation_commanded = True
                else:
                    raw_action = teleop_speed_scale * action_from_pressed(pressed, TELEOP_DT)
                    _apply_target_action(
                        target, raw_action, active_dofs,
                        rotation_in_base, rotational_tolerance,
                    )
                    evaluation_commanded = bool(np.any(raw_action))
                    current_q = data.qpos[handles.qpos_ids]
                    movement = float(np.linalg.norm(current_q - trajectory_previous_q))
                    trajectory_previous_q = current_q.copy()
                    trajectory_recorder.append(raw_action, gripper_closed, rotation_in_base, include=evaluation_commanded or movement >= IDLE_JOINT_MOVEMENT_THRESHOLD_RAD)
                # Rebuild ranged-axis tasks after updating intent so this
                # planner cycle immediately sees the new dynamic preference.
                _, measured_rotation = ee_pose(data, handles)
                for local_axis in range(3):
                    ranged_ik.set_axis_task(
                        local_axis + 3,
                        rotational_tolerance.task(local_axis, measured_rotation),
                    )
                cycle_rotation_target = target.rotation.copy()
                if controller_mode == "impedance":
                    # The 1 kHz loop below directly produces J.T @ wrench;
                    # there is intentionally no IK update at this layer.
                    pass
                elif controller_mode == "dls":
                    qdot, dls_diagnostics = dls_ik.solve(
                        data, target, active_dofs, rotational_tolerance.frame,
                    )
                    joint_target = np.clip(joint_target + qdot * TELEOP_DT, handles.joint_lower, handles.joint_upper)
                    diagnostics = ranged_ik.evaluate_objective(
                        joint_target, target, active_dofs, dls_previous_q, dls_previous_q2,
                        nullspace_speed=dls_diagnostics.nullspace_speed,
                        tolerance_rotation=rotational_tolerance.frame,
                    )
                    dls_previous_q2 = dls_previous_q.copy()
                    dls_previous_q = joint_target.copy()
                else:
                    joint_target, diagnostics = ranged_ik.solve(
                        data, target, active_dofs, rotational_tolerance.frame,
                    )
                if controller_mode != "impedance":
                    optimized_pose = ranged_ik.kinematics.evaluate(
                        joint_target,
                        include_manipulability=False,
                        include_link_points=False,
                    )
                    last_rotation_task_error = rotational_tolerance.error(
                        optimized_pose.rotation, cycle_rotation_target,
                    )
                    # Receding-horizon command state: the next VLA/keyboard
                    # increment starts from the complete pose that this solve
                    # actually produced, never from its unachieved raw input.
                    target.position = optimized_pose.position.copy()
                    target.rotation = optimized_pose.rotation.copy()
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
            arm_torque, diagnostics = impedance.torque(
                data, target, active_dofs, rotational_tolerance.frame,
            )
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

        gripper_phase_accumulator += physics_dt
        if gripper_phase_accumulator + 1e-12 >= TELEOP_DT:
            gripper_phase_accumulator %= TELEOP_DT
            phase_observation = gripper_phase_classifier.update_from_data(
                data, gripper_closed,
            )
            if panel is not None:
                panel.set_gripper_phase(phase_observation)

        telemetry_accumulator += physics_dt
        if panel is not None and telemetry_accumulator + 1e-12 >= TELEOP_DT:
            telemetry_accumulator %= TELEOP_DT
            position, rotation = ee_pose(data, handles)
            # Rotation error is actual EE versus the commanded pose, expressed
            # along the active stage's independent tolerance-frame axes.
            tolerance_frame_error = rotation_error_in_frame(
                rotation, target.rotation, rotational_tolerance.frame,
            )
            rotation_goal_error = -tolerance_frame_error
            tolerance_deg = np.degrees(last_rotation_task_error)
            goal_error = np.concatenate((target.position - position, rotation_goal_error))
            # Only released translations are omitted.  Ranged rotations remain
            # real tasks and their bounded error must stay visible.
            goal_error[:3][~active_dofs[:3]] = 0.0
            panel.telemetry(
                np.degrees(data.qpos[handles.qpos_ids]), position,
                rotation, goal_error, diagnostics,
                home_hold, tolerance_deg, active_dofs[3:], rotational_tolerance.intent_preference,
                np.degrees(rotational_tolerance.boundary_tolerance(rotation)),
                np.degrees(rotational_tolerance.transition_error_bias),
            )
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
        return requested_scene

    steps_per_frame = max(1, int(round((1.0 / VIEWER_REFRESH_HZ) / physics_dt)))
    simulated_frame_dt = steps_per_frame * physics_dt
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        schedule_mujoco_viewer_placement()
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = front_camera_id
        stop_requested = False
        while viewer.is_running():
            if args.duration is not None and time.monotonic() - started >= args.duration:
                break
            frame_started = time.monotonic()
            for _ in range(steps_per_frame):
                if not step():
                    stop_requested = True
                    break
            if stop_requested:
                break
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
    return requested_scene


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MuJoCo Panda teleoperation with live RangedIK and DLS selection.")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--scene", choices=SceneManager.NAMES, default="Blocks", help="Load exactly one object scene into the isolated worker.")
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--camera-adjust", choices=("none", "main", "wrist"), default="none", help="Enable keyboard camera calibration for the selected view; default: none.")
    parser.add_argument("--gripper-force-scale", type=float, default=DEFAULT_GRIPPER_FORCE_SCALE)
    parser.add_argument("--max-gripper-force", type=float, default=DEFAULT_MAX_GRIPPER_FORCE)
    parser.add_argument("--finger-friction", type=float, default=DEFAULT_FINGER_SLIDE_FRICTION)
    parser.add_argument("--physics-timestep", type=float, default=DEFAULT_MAX_PHYSICS_TIMESTEP)
    parser.add_argument("--object-clearance", type=float, default=0.05, help="Minimum XY surface gap between independently placed object groups, in metres.")
    parser.add_argument("--ranged-max-iterations", type=int, default=100, help="PANOC iteration ceiling (the author branch's default is 100).")
    parser.add_argument("--ranged-max-time", type=float, default=0.095, help="Per-update time budget in seconds; set 0 to disable for offline reference runs.")
    return parser.parse_args()
