from __future__ import annotations

import argparse
from dataclasses import replace
import math
from pathlib import Path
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
    GRIPPER_TRAVEL_TIME,
    scaled_solver_time_budget,
    TELEOP_DT,
    VIEWER_REFRESH_HZ,
)
from ..control.constrained_sqp import ConstrainedSQPIK, SQPSettings
from ..control.block_sqp import (
    BLOCK_POSITION_TOLERANCE_M,
    BLOCK_ROTATION_TOLERANCE_RAD,
    BLOCK_STEP_TOLERANCE_RAD,
    BlockSQPIK,
    BlockSQPSettings,
)
from ..control.dls import IKDiagnostics, NullspaceIK, TargetPose
from ..control.impedance import OperationalSpaceImpedance
from ..control.joint_tracker import JointReferenceTracker
from ..tasks import create_task_evaluator
from ..tasks.evaluation.types import TaskEvaluator
from ..tasks.phases import PhaseClassifier
from ..simulation.randomization.camera import FrontCameraRandomizer, focus_on_world_x
from ..simulation.cameras import set_wrist_camera_calibration
from ..simulation.randomization.light import LightRandomizer
from ..simulation.randomization.objects import ObjectLayoutLimits, ObjectLayoutRandomizer
from ..reachability.layout import (
    WORKSPACE_BOUNDARY_MODES,
    apply_blocks_difficulty,
    apply_training_workspace_boundary,
    default_boundary_surface_path,
)
from ..reachability.boundary_surface import WorkspaceBoundarySurface
from ..reachability.visualization import (
    clear_reachability_scene,
    populate_workspace_boundary_surface_scene,
)
from ..geometry import (
    action_in_base_frame,
    action_from_pressed,
    apply_action,
    continuous_rotation_vector,
    rotation_error_in_frame,
    rotation_matrix,
    rotation_vector,
)
from ..simulation.robot import RobotHandles, configure_contact_solver, configure_gripper, ee_pose, find_handles, scaled_gripper_control_step, set_gripper_fully_open, set_home
from ..tasks.planning.presets import PresetTaskExecutor
from .ui import KeyboardPanel
from ..benchmark.metrics import MultiRateEvaluationRecorder
from .recording import TrajectoryRecorder
from .recording import IDLE_JOINT_MOVEMENT_THRESHOLD_RAD
from ..tolerance.state import (
    RotationalToleranceState,
    ZeroToleranceOrientationState,
)
from ..tolerance.runtime import (
    advance_reference_pose,
    advance_shadow_orientation_reference,
    configure_rotation_axis_tasks,
    handoff_rotation_phase,
    project_rotation_cycle_target,
)
from ..tolerance.context import resolve_task_tolerance_context
from ..simulation.scenes import GEOMETRY_PLATE_BOX_UPRIGHT_SCENE, SceneManager
from ..simulation.loader import load_scene_model
from ..simulation.robots import ROBOT_CHOICES, get_robot_spec
from ..data.task_sets import (
    TRAINING_TASK_GROUP,
    runtime_scene_from_choice,
    scene_choices_for_group,
    scene_groups,
)
from ..simulation.randomization.table import TableRandomizer
from .windows import schedule_mujoco_viewer_placement
from ..control.ranged_ik import RangedIK
from ..control.ranged_ik.objective import (
    ObjectiveSettings,
    tolerance_ema_weights_for_tasks,
)
from ..control.ranged_ik.types import OptimizerSettings


def _camera_local_pitch(base_quat: np.ndarray, pitch_deg: float) -> np.ndarray:
    """Offline helper for a fixed camera's local-horizontal pitch calibration."""
    half_angle = math.radians(pitch_deg) * 0.5
    local_pitch = np.array((math.cos(half_angle), math.sin(half_angle), 0.0, 0.0))
    result = np.empty(4)
    mujoco.mju_mulQuat(result, base_quat, local_pitch)
    return result


def _resolved_initial_scene_choice(
    scene_group: str,
    scene_name: str,
    requested_choice: str | None,
) -> str | None:
    """Resolve the UI's logical second-level choice before its first poll."""
    choices = scene_choices_for_group(scene_group)
    if requested_choice in choices:
        return requested_choice
    return next(
        (
            choice for choice in choices
            if runtime_scene_from_choice(scene_group, choice) == scene_name
        ),
        None,
    )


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
    toggled: tuple[int, ...],
    active_dofs: np.ndarray,
    rotational_tolerance: RotationalToleranceState,
) -> None:
    """Apply mode toggles without redefining the commanded rotation."""
    for index in toggled:
        if index < 3:
            target.position[index] = position[index]
    rotational_toggles = tuple(index - 3 for index in toggled if index >= 3)
    if rotational_toggles:
        target.rotation = rotational_tolerance.reconcile_modes(
            target.rotation, active_dofs[3:], rotational_toggles,
        )


def _apply_target_action(
    target: TargetPose,
    action: np.ndarray,
    active_dofs: np.ndarray,
    rotational_tolerance: RotationalToleranceState,
) -> None:
    """Apply one already-normalized base-frame command."""
    base_action = np.asarray(action, dtype=float)
    translation_only = base_action.copy()
    translation_only[3:] = 0.0
    target.position, _ = apply_action(
        target.position, target.rotation, translation_only, active_dofs,
    )
    rotation_only = np.zeros(6)
    rotation_only[3:] = base_action[3:]
    _, target.rotation = advance_reference_pose(
        np.zeros(3),
        target.rotation,
        rotation_only,
        tolerance=rotational_tolerance,
        dt=TELEOP_DT,
    )


def run(args: argparse.Namespace) -> dict[str, str] | None:
    """Run one isolated scene and return the next scene requested by the UI."""
    robot_spec = get_robot_spec(args.robot)
    model = load_scene_model(args.scene, robot_spec.uid)
    wrist_camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_camera")
    front_camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
    if wrist_camera_id < 0:
        raise RuntimeError(f"The {robot_spec.label} model is missing wrist_camera.")
    if front_camera_id < 0:
        raise RuntimeError("The scene is missing front_view.")
    side_camera_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, "table_side_view",
    )
    side_camera_name = "table_side_view"
    if side_camera_id < 0:
        side_camera_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, "side_view",
        )
        side_camera_name = "side_view"
    if side_camera_id < 0:
        raise RuntimeError("The scene is missing a side camera.")
    front_camera_base_pos = model.cam_pos[front_camera_id].copy()
    front_camera_base_quat = model.cam_quat[front_camera_id].copy()
    work_surface_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    has_workspace = work_surface_id >= 0
    front_camera_focus = focus_on_world_x(
        front_camera_base_pos,
        front_camera_base_quat,
        float(model.body_pos[work_surface_id, 0]) if has_workspace else 0.0,
    )
    front_camera_randomizer = FrontCameraRandomizer(
        front_camera_base_pos, front_camera_base_quat, front_camera_focus,
    )
    table_randomizer = (
        TableRandomizer(model.body_pos[work_surface_id])
        if has_workspace else None
    )
    light_randomizer = LightRandomizer(model)
    wrist_camera_base_pos = model.cam_pos[wrist_camera_id].copy()
    wrist_camera_base_quat = model.cam_quat[wrist_camera_id].copy()
    handles: RobotHandles = find_handles(model, robot_spec)
    configure_contact_solver(model, args.physics_timestep)
    configure_gripper(model, handles, args.gripper_force_scale, args.max_gripper_force, args.finger_friction)
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    set_gripper_fully_open(model, data, handles)
    scene_manager = SceneManager(model, loaded_scene=args.scene)
    scene_manager.activate(data, args.scene)
    object_layout_randomizer = (
        ObjectLayoutRandomizer(
            model, scene_manager,
            limits=ObjectLayoutLimits(minimum_clearance_m=args.object_clearance),
        )
        if has_workspace else None
    )
    preset_task = PresetTaskExecutor(model, handles)
    gripper_phase_classifier = PhaseClassifier(model, handles)

    position, rotation = ee_pose(data, handles)
    target = TargetPose(position, rotation)
    home_position, home_rotation = position.copy(), rotation.copy()
    home_rotation_vector = rotation_vector(home_rotation)
    # Each stage owns an independent rotational target and tolerance frame.
    # Both begin at the official Home EE orientation and can be edited or
    # captured independently in the UI.
    rotational_tolerance = RotationalToleranceState(
        target=home_rotation, frame=home_rotation,
    )
    zero_tolerance_shadow = ZeroToleranceOrientationState(home_rotation)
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
    sqp_time_budget = float("inf") if args.sqp_max_time <= 0.0 else args.sqp_max_time
    constrained_sqp = ConstrainedSQPIK(
        model,
        handles,
        SQPSettings(
            max_iterations=args.sqp_max_iterations,
            max_time_s=sqp_time_budget,
        ),
        objective_settings,
    )
    block_sqp = BlockSQPIK(
        model,
        handles,
        BlockSQPSettings(
            horizon=10,
            sqp=SQPSettings(
                max_iterations=min(3, args.sqp_max_iterations),
                max_time_s=sqp_time_budget,
                step_tolerance=BLOCK_STEP_TOLERANCE_RAD,
                position_tolerance=BLOCK_POSITION_TOLERANCE_M,
                rotation_tolerance=BLOCK_ROTATION_TOLERANCE_RAD,
            ),
        ),
        objective_settings,
    )
    joint_target = robot_spec.home_q.copy()
    # A 10 Hz planner produces joint-space waypoints.  The physics loop
    # linearly interpolates the actuator command at every 1 kHz step.
    joint_command = robot_spec.home_q.copy()
    joint_tracker = JointReferenceTracker(
        handles.joint_lower,
        handles.joint_upper,
    )
    interpolation_start = joint_command.copy()
    interpolation_goal = joint_command.copy()
    interpolation_elapsed = TELEOP_DT
    initial_weights = np.array((objective_settings.position_weight, objective_settings.rotation_weight, objective_settings.velocity_weight, objective_settings.acceleration_weight, objective_settings.jerk_weight, objective_settings.joint_limit_weight, objective_settings.manipulability_weight, objective_settings.self_collision_weight, objective_settings.tolerance_weight))
    initial_scene_choice = _resolved_initial_scene_choice(
        args.scene_group,
        args.scene,
        args.scene_choice,
    )
    panel = None if args.no_gui else KeyboardPanel(
        initial_weights, camera_adjust_mode=args.camera_adjust,
        initial_scene=args.scene,
        initial_scene_group=args.scene_group,
        initial_scene_choice=initial_scene_choice,
        initial_robot=robot_spec.uid,
        initial_tolerance_frame_rotvec_deg=np.degrees(continuous_rotation_vector(
            home_rotation, home_rotation_vector,
        )),
        initial_target_rotvec_deg=np.degrees(continuous_rotation_vector(
            home_rotation, home_rotation_vector,
        )),
        initial_target_position=home_position,
    )
    # Side-by-side 4:3 wrist and fixed tabletop-side camera streams.
    wrist_renderer = None if args.no_viewer or panel is None else mujoco.Renderer(model, height=300, width=400)
    side_renderer = None if args.no_viewer or panel is None else mujoco.Renderer(model, height=300, width=400)
    home_hold = False
    active_dofs = np.ones(6, dtype=bool)
    rotation_in_base = False
    gripper_ctrl = robot_spec.gripper_open_ctrl
    gripper_speed = abs(robot_spec.gripper_open_ctrl - robot_spec.gripper_closed_ctrl) / GRIPPER_TRAVEL_TIME
    physics_dt = float(model.opt.timestep)
    teleop_accumulator = TELEOP_DT
    telemetry_accumulator = TELEOP_DT
    gripper_phase_accumulator = TELEOP_DT
    ui_poll_interval = 1.0 / VIEWER_REFRESH_HZ
    ui_poll_accumulator = ui_poll_interval
    cached_snapshot = None
    started = time.monotonic()
    diagnostics = IKDiagnostics(None, None, 0.0)
    live_tolerance_ema_weights = np.full(3, np.nan)
    evaluation_recorder = MultiRateEvaluationRecorder(
        model, handles, TELEOP_DT,
    )
    preset_evaluation_active = False
    preset_evaluation_remaining_s: float | None = None
    preset_evaluator: TaskEvaluator | None = None
    preset_evaluator_frame = 0
    preset_result_status: str | None = None
    trajectory_recorder = TrajectoryRecorder()
    trajectory_previous_q = data.qpos[handles.qpos_ids].copy()
    dls_previous_q = joint_target.copy()
    dls_previous_q2 = joint_target.copy()
    previous_controller_mode = "ranged"
    active_scene_name = scene_manager.current_name
    active_scene_choice = initial_scene_choice or active_scene_name
    evaluation_commanded = False
    task_gripper_closed = False
    observed_dynamic_replans = 0
    previous_front_camera_config: tuple[int, float, float, float] | None = None
    previous_domain_config: tuple[object, ...] | None = None
    previous_tolerance_context_key: tuple[object, ...] | None = None
    requested_scene: str | None = None
    requested_scene_group: str | None = None
    requested_scene_choice: str | None = None
    requested_robot: str | None = None
    last_rotation_task_error = np.zeros(3)
    instantaneous_rotation_target = target.rotation.copy()
    evaluation_reference_start_position = target.position.copy()
    evaluation_reference_goal_position = target.position.copy()
    evaluation_reference_start_rotation = target.rotation.copy()
    evaluation_reference_goal_rotation = target.rotation.copy()
    evaluation_summary = evaluation_recorder.summary
    block_cached_plan: np.ndarray | None = None
    block_cached_index = 0
    block_cached_diagnostics = None

    def clear_block_plan() -> None:
        nonlocal block_cached_plan
        nonlocal block_cached_index
        nonlocal block_cached_diagnostics
        block_cached_plan = None
        block_cached_index = 0
        block_cached_diagnostics = None

    def rebase_evaluation_reference(
        position: np.ndarray,
        rotation: np.ndarray,
    ) -> None:
        nonlocal evaluation_reference_start_position
        nonlocal evaluation_reference_goal_position
        nonlocal evaluation_reference_start_rotation
        nonlocal evaluation_reference_goal_rotation
        evaluation_reference_start_position = position.copy()
        evaluation_reference_goal_position = position.copy()
        evaluation_reference_start_rotation = rotation.copy()
        evaluation_reference_goal_rotation = rotation.copy()

    def reset_zero_tolerance_shadow(rotation: np.ndarray) -> None:
        """Anchor the shadow reference to the current task context."""
        zero_tolerance_shadow.reset(
            rotation,
            semantic_key=(
                active_scene_choice,
                int(rotational_tolerance.active_stage),
                int(observed_dynamic_replans),
                tuple(
                    float(value)
                    for value in np.round(
                        rotational_tolerance.target.reshape(-1), 12,
                    )
                ),
            ),
            ranged_axes=rotational_tolerance.ranged,
            tolerance_frame=rotational_tolerance.frame,
        )

    def stop_preset_evaluation(*, finalize_task: bool = False) -> None:
        nonlocal preset_evaluation_active
        nonlocal preset_evaluation_remaining_s
        nonlocal preset_evaluator
        nonlocal preset_result_status
        if preset_evaluation_active:
            evaluation_recorder.stop()
        if finalize_task and preset_evaluator is not None:
            result = preset_evaluator.result(True, timed_out=False)
            preset_result_status = (
                "success"
                if bool(result.get("success"))
                else f"failed: {result.get('failure_reason') or 'task_failed'}"
            )
        elif not finalize_task:
            preset_result_status = None
        preset_evaluator = None
        preset_evaluation_active = False
        preset_evaluation_remaining_s = None

    def displayed_preset_status() -> str:
        if not preset_task.active and preset_result_status is not None:
            return preset_result_status
        return preset_task.status

    def start_evaluation() -> None:
        evaluation_recorder.start()
        evaluation_recorder.begin_control_interval(
            evaluation_reference_start_position,
            evaluation_reference_start_rotation,
            evaluation_reference_goal_position,
            evaluation_reference_goal_rotation,
            joint_target,
        )

    def toggle_evaluation() -> None:
        evaluation_recorder.toggle()

    def cancel_preset(reason: str) -> None:
        nonlocal observed_dynamic_replans
        preset_task.cancel(reason)
        observed_dynamic_replans = 0
        stop_preset_evaluation()

    def step() -> bool:
        nonlocal active_dofs, rotation_in_base, home_hold, joint_target, joint_command, gripper_ctrl
        nonlocal interpolation_start, interpolation_goal, interpolation_elapsed
        nonlocal teleop_accumulator, telemetry_accumulator, gripper_phase_accumulator, ui_poll_accumulator, cached_snapshot, diagnostics, trajectory_previous_q, evaluation_commanded
        nonlocal dls_previous_q, dls_previous_q2, previous_controller_mode, active_scene_name, active_scene_choice, task_gripper_closed
        nonlocal previous_front_camera_config, previous_domain_config, requested_scene, requested_scene_group, requested_scene_choice, requested_robot
        nonlocal previous_tolerance_context_key
        nonlocal last_rotation_task_error, instantaneous_rotation_target
        nonlocal evaluation_reference_start_position, evaluation_reference_goal_position
        nonlocal evaluation_reference_start_rotation, evaluation_reference_goal_rotation
        nonlocal evaluation_summary
        nonlocal block_cached_plan, block_cached_index
        nonlocal block_cached_diagnostics
        nonlocal preset_evaluation_active, preset_evaluation_remaining_s
        nonlocal preset_evaluator, preset_evaluator_frame
        nonlocal preset_result_status
        nonlocal observed_dynamic_replans
        nonlocal live_tolerance_ema_weights
        pressed: set[str] = set()
        gripper_closed = False
        reset = False
        reset_scene = False
        toggled: tuple[int, ...] = ()
        controller_mode = "ranged"
        teleop_speed_scale = 1.0
        if panel is not None:
            ui_poll_accumulator += physics_dt
            ui_refreshed = (
                cached_snapshot is None
                or ui_poll_accumulator + 1e-12 >= ui_poll_interval
            )
            if ui_refreshed:
                snapshot = panel.snapshot()
                ui_poll_accumulator %= ui_poll_interval
                # Cache continuous controls only. One-shot UI events must be
                # consumed exactly once rather than replayed at 1 kHz.
                cached_snapshot = replace(
                    snapshot,
                    home_requested=False,
                    reset_scene_requested=False,
                    toggled_dofs=(),
                    capture_tolerance_target_stage=None,
                    capture_tolerance_frame_stage=None,
                    toggle_evaluation=False,
                    toggle_trajectory=False,
                    play_trajectory=False,
                    execute_preset_task=False,
                )
            else:
                assert cached_snapshot is not None
                snapshot = cached_snapshot
            if not panel.running:
                return False
            pressed = snapshot.pressed
            gripper_closed = snapshot.gripper_closed
            reset = snapshot.home_requested
            reset_scene = snapshot.reset_scene_requested
            toggled = snapshot.toggled_dofs
            active_dofs = snapshot.active_dofs
            previous_active_stage = rotational_tolerance.active_stage
            previous_ranged_axes = rotational_tolerance.ranged.copy()
            if snapshot.active_stage in (1, 3):
                # Grasp and Release retain the preceding stable coordinate
                # system but force every rotational axis to Specific.
                rotational_tolerance.active_stage = snapshot.active_stage
                rotational_tolerance.ranged[:] = False
            else:
                # Always switch the fixed stage target/frame, even when
                # tolerance is disabled.  Otherwise Stage 2 telemetry is
                # accidentally measured against Stage 0's stale target.
                rotational_tolerance.configure_stage(
                    snapshot.active_stage,
                    snapshot.rotation_tolerance_target,
                    snapshot.rotation_tolerance_frame,
                    snapshot.rotation_tolerance_rad,
                )
                rotational_tolerance.ranged = (
                    ~active_dofs[3:]
                    if snapshot.tolerance_enabled
                    else np.zeros(3, dtype=bool)
                )
            if snapshot.capture_tolerance_target_stage is not None:
                captured_position, captured_rotation = ee_pose(data, handles)
                panel.set_stage_target(
                    snapshot.capture_tolerance_target_stage,
                    captured_rotation,
                    captured_position,
                )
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
            if ui_refreshed:
                ranged_max_time = scaled_solver_time_budget(
                    ranged_time_budget,
                    teleop_speed_scale,
                )
                if ranged_ik.solver.settings.max_time_s != ranged_max_time:
                    ranged_ik.solver.settings = replace(
                        ranged_ik.solver.settings,
                        max_time_s=ranged_max_time,
                    )
                sqp_max_time = scaled_solver_time_budget(
                    sqp_time_budget,
                    teleop_speed_scale,
                )
                if constrained_sqp.solver.settings.max_time_s != sqp_max_time:
                    constrained_sqp.solver.settings = replace(
                        constrained_sqp.solver.settings,
                        max_time_s=sqp_max_time,
                    )
                if block_sqp.solver.settings.max_time_s != sqp_max_time:
                    block_sqp.solver.settings = replace(
                        block_sqp.solver.settings,
                        max_time_s=sqp_max_time,
                    )
            controller_mode = snapshot.controller_mode
            if ui_refreshed:
                set_wrist_camera_calibration(
                    model,
                    wrist_camera_id,
                    snapshot.camera_x_offset,
                    snapshot.camera_z_offset,
                    snapshot.camera_pitch_offset_deg,
                    wrist_camera_base_pos,
                    wrist_camera_base_quat,
                )
            effective_domain_seed = (
                snapshot.domain_seed
                if snapshot.domain_randomization_enabled else -1
            )
            front_camera_config = (
                effective_domain_seed,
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
                    effective_domain_seed, center_position, center_quaternion,
                )
                model.cam_pos[front_camera_id] = randomized_pose.position
                model.cam_quat[front_camera_id] = randomized_pose.quaternion
                previous_front_camera_config = front_camera_config
            domain_config = (
                snapshot.domain_seed,
                snapshot.domain_randomization_enabled,
                snapshot.boundary_unreachable_placement,
                snapshot.preset_task_name,
                snapshot.workspace_boundary_distance_min,
                snapshot.workspace_boundary_distance_max,
            )
            if domain_config != previous_domain_config or reset_scene:
                cancel_preset(
                    "cancelled by scene reset"
                    if reset_scene
                    else "cancelled by domain change",
                )
                if table_randomizer is not None and object_layout_randomizer is not None:
                    table_seed = (
                        -1
                        if snapshot.boundary_unreachable_placement
                        else effective_domain_seed
                    )
                    randomized_table = table_randomizer.sample(table_seed)
                    model.body_pos[work_surface_id] = randomized_table.position
                    scene_manager.set_workspace_offset(data, randomized_table.offset)
                    object_layout_randomizer.apply(data, snapshot.domain_seed)
                    if snapshot.boundary_unreachable_placement:
                        boundary_seed = (
                            0 if snapshot.domain_seed == -1
                            else snapshot.domain_seed
                        )
                        boundary_mode = WORKSPACE_BOUNDARY_MODES[
                            boundary_seed % len(WORKSPACE_BOUNDARY_MODES)
                        ]
                        try:
                            boundary_result = apply_training_workspace_boundary(
                                model, data, scene_manager, handles,
                                snapshot.preset_task_name,
                                boundary_mode,
                                snapshot.domain_seed,
                                distance_factor_lower=(
                                    snapshot.workspace_boundary_distance_min
                                ),
                                distance_factor_upper=(
                                    snapshot.workspace_boundary_distance_max
                                ),
                                map_directory=args.reachability_map_dir,
                            )
                        except (FileNotFoundError, RuntimeError, ValueError) as error:
                            object_layout_randomizer.apply(
                                data, snapshot.domain_seed,
                            )
                            if panel is not None:
                                panel.preset_task_status(
                                    f"boundary placement unavailable: {error}"
                                )
                        else:
                            if panel is not None:
                                panel.preset_task_status(
                                    "workspace boundary active: "
                                    f"{boundary_result['requested_strategy']}"
                                    " -> "
                                    f"{boundary_result['effective_strategy']}"
                                )
                    else:
                        apply_blocks_difficulty(
                            model, data, scene_manager, handles,
                            snapshot.preset_task_name,
                            args.placement_difficulty,
                            snapshot.domain_seed,
                            map_directory=args.reachability_map_dir,
                        )
                light_randomizer.apply(
                    model, light_randomizer.sample(effective_domain_seed),
                )
                previous_domain_config = domain_config
            if (
                snapshot.scene_name != active_scene_name
                or snapshot.scene_choice != active_scene_choice
            ):
                cancel_preset("cancelled by scene change")
                requested_scene = snapshot.scene_name
                requested_scene_group = snapshot.scene_group
                requested_scene_choice = snapshot.scene_choice
                return False
            if snapshot.robot_uid != robot_spec.uid:
                cancel_preset("cancelled by robot change")
                requested_robot = snapshot.robot_uid
                return False
            tolerance_context_key = (
                active_scene_name,
                snapshot.preset_task_name,
                snapshot.domain_seed,
                scene_manager.active_body_names,
                snapshot.tolerance_enabled,
                snapshot.boundary_unreachable_placement,
            )
            if (
                reset_scene
                or tolerance_context_key != previous_tolerance_context_key
            ):
                if (
                    previous_tolerance_context_key is not None
                    and snapshot.preset_task_name
                    != previous_tolerance_context_key[1]
                ):
                    cancel_preset("cancelled by task change")
                try:
                    current_position, current_rotation = ee_pose(data, handles)
                    resolved_context = resolve_task_tolerance_context(
                        model,
                        data,
                        handles,
                        active_scene_name,
                        snapshot.preset_task_name,
                        current_position,
                        current_rotation,
                    )
                except (RuntimeError, ValueError, KeyError) as error:
                    panel.preset_task_status(
                        f"tolerance auto-config unavailable: {error}"
                    )
                    previous_tolerance_context_key = tolerance_context_key
                else:
                    panel.apply_task_tolerance_context(resolved_context)
                    for stage_index, resolved_stage in (
                        (0, resolved_context.pregrasp),
                        (2, resolved_context.postgrasp),
                    ):
                        rotational_tolerance.configure_stage(
                            stage_index,
                            resolved_stage.target_rotation,
                            resolved_stage.tolerance_frame,
                            snapshot.rotation_tolerance_rad,
                        )
                    active_stage = snapshot.active_stage
                    source_stage = (
                        0 if active_stage == 1
                        else 2 if active_stage == 3
                        else active_stage
                    )
                    active_resolved = (
                        resolved_context.pregrasp
                        if source_stage == 0
                        else resolved_context.postgrasp
                    )
                    rotational_tolerance.configure_stage(
                        source_stage,
                        active_resolved.target_rotation,
                        active_resolved.tolerance_frame,
                        snapshot.rotation_tolerance_rad,
                    )
                    rotational_tolerance.active_stage = active_stage
                    if (
                        not snapshot.tolerance_enabled
                        or active_stage in (1, 3)
                    ):
                        rotational_tolerance.ranged[:] = False
                        active_dofs[3:] = True
                    else:
                        rotational_tolerance.ranged = (
                            active_resolved.ranged_axes.copy()
                        )
                        active_dofs[3:] = ~active_resolved.ranged_axes
                    previous_tolerance_context_key = tolerance_context_key
            # In DLS mode these weights parameterise only the displayed
            # objective; they never enter the DLS velocity computation.
            if ui_refreshed:
                ranged_ik.set_objective_weights(snapshot.objective_weights)
                constrained_sqp.set_objective_weights(snapshot.objective_weights)
                block_sqp.set_objective_weights(snapshot.objective_weights)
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
                constrained_sqp.reset()
                block_sqp.reset()
                joint_tracker.reset()
                clear_block_plan()
                home_hold = False
                if (
                    controller_mode in ("sqp", "sqp_baseline")
                    and previous_controller_mode
                    in ("sqp", "sqp_baseline")
                ):
                    # Preserve the same optimized trajectory reference across
                    # a live baseline/shadow switch. Physical tracking error
                    # must not change the comparison condition.
                    instantaneous_rotation_target = target.rotation.copy()
                    reset_zero_tolerance_shadow(target.rotation)
                    rebase_evaluation_reference(
                        target.position, target.rotation,
                    )
                previous_controller_mode = controller_mode
            if snapshot.toggle_evaluation:
                if preset_task.active or preset_evaluation_active:
                    cancel_preset("stopped early by key 8")
                else:
                    toggle_evaluation()
            if snapshot.toggle_trajectory:
                trajectory_recorder.toggle_recording()
                trajectory_previous_q = data.qpos[handles.qpos_ids].copy()
            if snapshot.play_trajectory:
                position, rotation = ee_pose(data, handles)
                target.position = position
                target.rotation = rotation
                instantaneous_rotation_target = rotation.copy()
                reset_zero_tolerance_shadow(rotation)
                rebase_evaluation_reference(position, rotation)
                trajectory_recorder.start_playback()
            if snapshot.execute_preset_task:
                current_position, current_rotation = ee_pose(data, handles)
                try:
                    preset_task.start(
                        snapshot.preset_task_name, active_scene_name, data,
                        current_position, current_rotation,
                    )
                    preset_evaluator = create_task_evaluator(
                        active_scene_name,
                        snapshot.preset_task_name,
                        model,
                        data,
                    )
                    preset_evaluator_frame = 0
                    preset_result_status = None
                    gripper_phase_classifier.reset()
                    gripper_phase_accumulator = TELEOP_DT
                    panel.reset_tolerance_subtask()
                    target.position = current_position.copy()
                    target.rotation = current_rotation.copy()
                    instantaneous_rotation_target = current_rotation.copy()
                    rebase_evaluation_reference(
                        current_position, current_rotation,
                    )
                    task_gripper_closed = False
                    observed_dynamic_replans = 0
                    reset_zero_tolerance_shadow(current_rotation)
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
                    constrained_sqp.reset()
                    block_sqp.reset()
                    joint_tracker.reset()
                    clear_block_plan()
                    teleop_accumulator = TELEOP_DT
                    start_evaluation()
                    preset_evaluation_active = True
                    preset_evaluation_remaining_s = None
                except (RuntimeError, ValueError) as error:
                    cancel_preset(str(error))
            if preset_task.active and any(key in pressed for key in "wasdikqejuol"):
                cancel_preset("cancelled by manual motion")
            if preset_task.active:
                gripper_closed = task_gripper_closed
            if ui_refreshed:
                panel.preset_task_status(displayed_preset_status())
                panel.recording_state(
                    evaluation_recorder.recording,
                    trajectory_recorder.recording,
                    trajectory_recorder.playing,
                    trajectory_recorder.progress,
                )
            if toggled:
                current_position, _ = ee_pose(data, handles)
                _reconcile_target_after_toggle(
                    target, current_position, toggled,
                    active_dofs, rotational_tolerance,
                )
            stage_changed = (
                snapshot.active_stage != previous_active_stage
            )
            if stage_changed:
                clear_block_plan()
                _, transition_rotation = ee_pose(data, handles)
                if np.any(previous_ranged_axes):
                    # The stage-level release is measured once from the
                    # endpoint pose versus its corresponding planned pose.
                    last_rotation_task_error = (
                        rotational_tolerance.error(
                            transition_rotation, target.rotation,
                        )
                    )
                target.rotation = handoff_rotation_phase(
                    rotational_tolerance,
                    previous_active_stage,
                    snapshot.active_stage,
                    target.rotation,
                    instantaneous_rotation_target,
                    previous_ranged_axes,
                )
                instantaneous_rotation_target = target.rotation.copy()

        if reset_scene:
            # Episode-style reset: restore the current seeded scene and place
            # the robot and gripper at Home immediately, with no stale
            # controller, playback, or contact-classifier state.
            cancel_preset("scene reset")
            trajectory_recorder.playing = False
            trajectory_recorder.recording = False
            evaluation_recorder.stop()
            rotational_tolerance.reset_intent()
            rotational_tolerance.clear_postgrasp_bias()
            set_home(model, data, handles)
            set_gripper_fully_open(model, data, handles)
            data.qvel[handles.dof_ids] = 0.0
            data.qacc[handles.dof_ids] = 0.0
            data.qacc_warmstart[handles.dof_ids] = 0.0
            mujoco.mj_forward(model, data)
            target.position, target.rotation = (
                home_position.copy(),
                home_rotation.copy(),
            )
            instantaneous_rotation_target = target.rotation.copy()
            reset_zero_tolerance_shadow(target.rotation)
            rebase_evaluation_reference(target.position, target.rotation)
            joint_target = robot_spec.home_q.copy()
            joint_command = robot_spec.home_q.copy()
            interpolation_start = robot_spec.home_q.copy()
            interpolation_goal = robot_spec.home_q.copy()
            interpolation_elapsed = TELEOP_DT
            gripper_ctrl = robot_spec.gripper_open_ctrl
            task_gripper_closed = False
            home_hold = controller_mode != "impedance"
            dls_previous_q = robot_spec.home_q.copy()
            dls_previous_q2 = robot_spec.home_q.copy()
            trajectory_previous_q = robot_spec.home_q.copy()
            dls_ik.reset()
            ranged_ik.reset()
            constrained_sqp.reset()
            block_sqp.reset()
            joint_tracker.reset()
            clear_block_plan()
            gripper_phase_classifier.reset()
            teleop_accumulator = TELEOP_DT
            gripper_phase_accumulator = TELEOP_DT
            reset = False
        if reset:
            cancel_preset("cancelled by Home")
            rotational_tolerance.reset_intent()
            rotational_tolerance.clear_postgrasp_bias()
            if controller_mode == "impedance":
                # Torque mode has no joint-space Home servo.  H therefore
                # restores the official Home *end-effector* task pose.
                home_hold = False
                target.position, target.rotation = home_position.copy(), home_rotation.copy()
                instantaneous_rotation_target = target.rotation.copy()
                reset_zero_tolerance_shadow(target.rotation)
                evaluation_reference_start_position = (
                    evaluation_reference_goal_position.copy()
                )
                evaluation_reference_start_rotation = (
                    evaluation_reference_goal_rotation.copy()
                )
                evaluation_reference_goal_position = target.position.copy()
                evaluation_reference_goal_rotation = target.rotation.copy()
                current_q = data.qpos[handles.qpos_ids].copy()
                joint_target = joint_command = current_q
                interpolation_start = interpolation_goal = current_q.copy()
                interpolation_elapsed = TELEOP_DT
            else:
                home_hold = True
                target.position, target.rotation = home_position.copy(), home_rotation.copy()
                instantaneous_rotation_target = target.rotation.copy()
                reset_zero_tolerance_shadow(target.rotation)
                evaluation_reference_start_position = (
                    evaluation_reference_goal_position.copy()
                )
                evaluation_reference_start_rotation = (
                    evaluation_reference_goal_rotation.copy()
                )
                evaluation_reference_goal_position = target.position.copy()
                evaluation_reference_goal_rotation = target.rotation.copy()
                joint_target = robot_spec.home_q.copy()
                interpolation_start = joint_command.copy()
                interpolation_goal = robot_spec.home_q.copy()
                interpolation_elapsed = 0.0
                ranged_ik.reset()
                constrained_sqp.reset()
                block_sqp.reset()
                joint_tracker.reset()
                clear_block_plan()
                dls_previous_q = robot_spec.home_q.copy()
                dls_previous_q2 = robot_spec.home_q.copy()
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
            instantaneous_rotation_target = rotation.copy()
            reset_zero_tolerance_shadow(rotation)
            rebase_evaluation_reference(position, rotation)
            joint_tracker.reset()
            teleop_accumulator = TELEOP_DT

        teleop_accumulator += physics_dt
        if home_hold:
            joint_target = robot_spec.home_q.copy()
            interpolation_goal = joint_target.copy()
            diagnostics = IKDiagnostics(None, None, 0.0)
            last_rotation_task_error[:] = 0.0
            instantaneous_rotation_target = target.rotation.copy()
            teleop_accumulator = 0.0
        else:
            while teleop_accumulator + 1e-12 >= TELEOP_DT:
                previous_optimized_rotation = target.rotation.copy()
                rotation_action = np.zeros(3)
                evaluation_reference_start_position = (
                    evaluation_reference_goal_position.copy()
                )
                evaluation_reference_start_rotation = (
                    evaluation_reference_goal_rotation.copy()
                )
                # The stored target is the sole projected expectation. This
                # cycle first advances it by the accepted input action; after
                # IK only legal ranged-axis FK offsets are merged back.
                task_action = None
                preset_cycle = preset_task.active
                if preset_cycle:
                    # Scripted plans are sampled at 10 Hz already. Stream one
                    # frame per controller tick; feedback-gating each frame
                    # can repeat it for up to 0.6 s under grasp load and turn
                    # a nominal 0.1 s step into a visible pause.
                    task_action = preset_task.rate_scaled_trajectory_action(
                        teleop_speed_scale,
                    )
                    if (
                        preset_task.dynamic_replan_count
                        != observed_dynamic_replans
                    ):
                        # A new grasp subtask must not inherit the released
                        # orientation error offset from the previous object.
                        rotational_tolerance.clear_postgrasp_bias()
                        clear_block_plan()
                        observed_dynamic_replans = (
                            preset_task.dynamic_replan_count
                        )
                    if (
                        preset_evaluation_active
                        and task_action is not None
                        and not preset_task.active
                    ):
                        # Keep measuring through the complete 1 kHz execution
                        # of the last 10 Hz waypoint before freezing results.
                        preset_evaluation_remaining_s = TELEOP_DT
                replay_step = None if task_action is not None else trajectory_recorder.next_step()
                if task_action is not None:
                    # Preset plans are compiled offline into base-frame
                    # increments. They advance the previous
                    # projected expectation before this frame's solve.
                    target.position, target.rotation = advance_reference_pose(
                        target.position,
                        target.rotation,
                        task_action.value,
                        tolerance=rotational_tolerance,
                        dt=TELEOP_DT,
                    )
                    rotation_action = np.asarray(
                        task_action.value[3:6], dtype=float,
                    )
                    task_gripper_closed = task_action.gripper_closed
                    gripper_closed = task_gripper_closed
                    # Keep the persistent UI command aligned with the last
                    # scripted state. Otherwise the first cycle after a preset
                    # finishes falls back to the stale pre-task UI value and
                    # can reopen a gripper even though no release action exists.
                    if (
                        panel is not None
                        and panel.closed != task_gripper_closed
                    ):
                        panel.set_gripper(task_gripper_closed)
                    evaluation_commanded = True
                elif replay_step is not None:
                    _apply_target_action(
                        target, replay_step.action, active_dofs,
                        rotational_tolerance,
                    )
                    rotation_action = np.asarray(
                        replay_step.action[3:6], dtype=float,
                    )
                    gripper_closed = replay_step.gripper_closed
                    evaluation_commanded = True
                else:
                    raw_action = teleop_speed_scale * action_from_pressed(pressed, TELEOP_DT)
                    raw_action = action_in_base_frame(
                        raw_action, target.rotation, rotation_in_base,
                    )
                    _apply_target_action(
                        target, raw_action, active_dofs,
                        rotational_tolerance,
                    )
                    rotation_action = raw_action[3:6].copy()
                    evaluation_commanded = bool(np.any(raw_action))
                    current_q = data.qpos[handles.qpos_ids]
                    movement = float(np.linalg.norm(current_q - trajectory_previous_q))
                    trajectory_previous_q = current_q.copy()
                    trajectory_recorder.append(raw_action, gripper_closed, include=evaluation_commanded or movement >= IDLE_JOINT_MOVEMENT_THRESHOLD_RAD)
                if controller_mode == "sqp":
                    target.rotation, _ = advance_shadow_orientation_reference(
                        rotational_tolerance,
                        zero_tolerance_shadow,
                        previous_optimized_rotation,
                        rotation_action,
                        semantic_key=(
                            active_scene_choice,
                            int(rotational_tolerance.active_stage),
                            int(observed_dynamic_replans),
                            tuple(float(value) for value in np.round(
                                rotational_tolerance.target.reshape(-1), 12,
                            )),
                        ),
                    )
                # The preset supplies only the Cartesian increment.
                # Keep the UI-selected Specific/Ranged axes in force during
                # execution so the same script supports the strict baseline
                # and the tolerance-release condition.
                rotation_tasks = configure_rotation_axis_tasks(
                    rotational_tolerance,
                    target.rotation,
                    (ranged_ik, constrained_sqp, block_sqp),
                )
                live_tolerance_ema_weights = tolerance_ema_weights_for_tasks(
                    rotation_tasks,
                    objective_settings,
                )
                cycle_rotation_target = target.rotation.copy()
                cycle_position_target = target.position.copy()
                if controller_mode == "impedance":
                    # The 1 kHz loop below directly produces J.T @ wrench;
                    # there is intentionally no IK update at this layer.
                    last_rotation_task_error[:] = 0.0
                    instantaneous_rotation_target = (
                        cycle_rotation_target.copy()
                    )
                elif controller_mode == "dls":
                    qdot, dls_diagnostics = dls_ik.solve(
                        data, target, active_dofs,
                        rotational_tolerance.frame,
                    )
                    joint_target = np.clip(joint_target + qdot * TELEOP_DT, handles.joint_lower, handles.joint_upper)
                    diagnostics = ranged_ik.evaluate_objective(
                        joint_target, target, active_dofs,
                        dls_previous_q, dls_previous_q2,
                        nullspace_speed=dls_diagnostics.nullspace_speed,
                        tolerance_rotation=rotational_tolerance.frame,
                    )
                    dls_previous_q2 = dls_previous_q.copy()
                    dls_previous_q = joint_target.copy()
                elif controller_mode in ("sqp", "sqp_baseline"):
                    joint_target, diagnostics = constrained_sqp.solve(
                        data,
                        target,
                        active_dofs,
                        rotational_tolerance.frame,
                    )
                elif controller_mode == "block_sqp":
                    if (
                        task_action is not None
                        and block_cached_plan is not None
                        and block_cached_index < len(block_cached_plan)
                    ):
                        joint_target = block_cached_plan[
                            block_cached_index
                        ].copy()
                        block_cached_index += 1
                        assert block_cached_diagnostics is not None
                        diagnostics = replace(
                            block_cached_diagnostics,
                            status=(
                                "executing cached chunk plan "
                                f"{block_cached_index}/"
                                f"{len(block_cached_plan)}"
                            ),
                            execution_index=block_cached_index,
                            plan_length=len(block_cached_plan),
                            solved_this_cycle=False,
                        )
                    else:
                        block_targets = [
                            TargetPose(
                                cycle_position_target.copy(),
                                cycle_rotation_target.copy(),
                            ),
                        ]
                        block_active = [active_dofs.copy()]
                        block_frames = [
                            rotational_tolerance.frame.copy(),
                        ]
                        if task_action is not None:
                            future_position = (
                                cycle_position_target.copy()
                            )
                            future_rotation = (
                                cycle_rotation_target.copy()
                            )
                            for future_action in (
                                preset_task
                                .peek_rate_scaled_trajectory_actions(
                                    teleop_speed_scale, 9,
                                )
                            ):
                                if (
                                    future_action.phase
                                    != task_action.phase
                                    or future_action.gripper_closed
                                    != task_action.gripper_closed
                                ):
                                    break
                                future_position = (
                                    future_position
                                    + future_action.value[:3]
                                )
                                future_rotation_delta = rotation_matrix(
                                    future_action.value[3:6],
                                )
                                future_rotation = (
                                    future_rotation_delta @ future_rotation
                                )
                                block_targets.append(TargetPose(
                                    future_position.copy(),
                                    future_rotation.copy(),
                                ))
                                block_active.append(active_dofs.copy())
                                block_frames.append(
                                    rotational_tolerance.frame.copy(),
                                )
                        block_plan, diagnostics = block_sqp.solve_block(
                            data,
                            tuple(block_targets),
                            tuple(block_active),
                            tuple(block_frames),
                        )
                        joint_target = block_plan[0]
                        if task_action is not None:
                            block_cached_plan = block_plan.copy()
                            block_cached_index = 1
                            diagnostics = replace(
                                diagnostics,
                                execution_index=1,
                                plan_length=len(block_plan),
                                solved_this_cycle=True,
                            )
                            block_cached_diagnostics = diagnostics
                else:
                    joint_target, diagnostics = ranged_ik.solve(
                        data, target, active_dofs,
                        rotational_tolerance.frame,
                    )
                if controller_mode != "impedance":
                    optimized_pose = ranged_ik.kinematics.evaluate(
                        joint_target,
                        include_manipulability=False,
                        include_link_points=False,
                    )
                    if (
                        controller_mode in (
                            "dls", "sqp", "sqp_baseline", "block_sqp", "ranged",
                        )
                        and np.any(rotational_tolerance.ranged)
                    ):
                        (
                            instantaneous_rotation_target,
                            last_rotation_task_error,
                        ) = project_rotation_cycle_target(
                            rotational_tolerance,
                            cycle_rotation_target,
                            optimized_pose.rotation,
                            rotation_tasks,
                        )
                    else:
                        last_rotation_task_error[:] = 0.0
                        instantaneous_rotation_target = (
                            cycle_rotation_target.copy()
                        )
                    # Position never accepts FK error. Rotation accepts only
                    # the legal optimized offset on explicitly ranged axes;
                    # every Specific-axis solver residual is projected out.
                    target.position = cycle_position_target
                    target.rotation = instantaneous_rotation_target.copy()
                evaluation_reference_goal_position = target.position.copy()
                evaluation_reference_goal_rotation = (
                    instantaneous_rotation_target.copy()
                )
                # Start each segment at the last commanded point, so a new
                # waypoint never introduces a discontinuity at 10 Hz.
                interpolation_start = joint_command.copy()
                interpolation_goal = joint_target.copy()
                interpolation_elapsed = 0.0
                evaluation_recorder.begin_control_interval(
                    evaluation_reference_start_position,
                    evaluation_reference_start_rotation,
                    evaluation_reference_goal_position,
                    evaluation_reference_goal_rotation,
                    None if controller_mode == "impedance" else joint_target,
                )
                teleop_accumulator -= TELEOP_DT

        interpolation_elapsed = min(TELEOP_DT, interpolation_elapsed + physics_dt)
        alpha = interpolation_elapsed / TELEOP_DT
        joint_command = (1.0 - alpha) * interpolation_start + alpha * interpolation_goal
        if controller_mode == "impedance":
            impedance.set_enabled(True)
            data.ctrl[handles.actuator_ids] = 0.0
            arm_torque, diagnostics = impedance.torque(
                data, target, active_dofs,
                rotational_tolerance.frame,
            )
            data.qfrc_applied[handles.dof_ids] = arm_torque
        else:
            impedance.set_enabled(False)
            actuator_command, _ = joint_tracker.update(
                joint_command,
                data.qpos[handles.qpos_ids],
                physics_dt,
                data.qvel[handles.dof_ids],
            )
            data.ctrl[handles.actuator_ids] = actuator_command
            data.qfrc_applied[handles.dof_ids] = 0.0

        gripper_target = robot_spec.gripper_closed_ctrl if gripper_closed else robot_spec.gripper_open_ctrl
        max_step = scaled_gripper_control_step(
            gripper_speed,
            physics_dt,
            teleop_speed_scale,
        )
        gripper_ctrl += float(np.clip(gripper_target - gripper_ctrl, -max_step, max_step))
        data.ctrl[handles.gripper_id] = gripper_ctrl
        mujoco.mj_step(model, data)
        if preset_evaluator is not None:
            preset_evaluator.observe_contacts(
                data,
                preset_evaluator_frame,
                float(data.time),
            )
            if preset_evaluator.should_abort:
                collision = getattr(preset_evaluator, "collision", None)
                reason = (
                    collision.category
                    if collision is not None
                    else "robot_safety_collision"
                )
                preset_task.cancel(reason)
                preset_result_status = f"failed: {reason}"
                stop_preset_evaluation(finalize_task=True)
        evaluation_summary = evaluation_recorder.sample_physics(
            data,
            alpha,
            commanded=evaluation_commanded,
        )
        gripper_phase_accumulator += physics_dt
        if gripper_phase_accumulator + 1e-12 >= TELEOP_DT:
            gripper_phase_accumulator %= TELEOP_DT
            if preset_evaluator is not None:
                preset_evaluator.observe_frame(
                    data,
                    gripper_closed,
                    preset_evaluator_frame,
                    float(data.time),
                )
                preset_evaluator_frame += 1
            phase_observation = gripper_phase_classifier.update_from_data(
                data, gripper_closed,
            )
            if phase_observation.subtask_changed:
                # Physical Release -> Pre-grasp is the generic grasp-cycle
                # boundary. Never carry a captured post-grasp offset into
                # the next object, even if the UI snapshot updates later.
                rotational_tolerance.clear_postgrasp_bias()
                clear_block_plan()
            if panel is not None:
                panel.set_gripper_phase(phase_observation)

        if preset_evaluation_remaining_s is not None:
            preset_evaluation_remaining_s -= physics_dt
            if preset_evaluation_remaining_s <= 1e-12:
                stop_preset_evaluation(finalize_task=True)

        telemetry_accumulator += physics_dt
        if panel is not None and telemetry_accumulator + 1e-12 >= TELEOP_DT:
            telemetry_accumulator %= TELEOP_DT
            position, rotation = ee_pose(data, handles)
            # Rotation error is actual EE versus the commanded pose, expressed
            # along the active stage's independent tolerance-frame axes.
            tolerance_frame_error = rotation_error_in_frame(
                rotation,
                instantaneous_rotation_target,
                rotational_tolerance.frame,
            )
            rotation_goal_error = -tolerance_frame_error
            # Tolerance telemetry is the measured EE pose relative to the
            # controller's released target, not release relative to the VLA
            # nominal branch.  Keep the latter only for internal handoff.
            tolerance_deg = np.degrees(rotation_goal_error)
            goal_error = np.concatenate((target.position - position, rotation_goal_error))
            # Only released translations are omitted.  Ranged rotations remain
            # real tasks and their bounded error must stay visible.
            goal_error[:3][~active_dofs[:3]] = 0.0
            panel.telemetry(
                np.degrees(data.qpos[handles.qpos_ids]), position,
                rotation, goal_error, diagnostics,
                home_hold, tolerance_deg, active_dofs[3:], rotational_tolerance.intent_preference,
                # Bias-adjusted task statistics are always measured against
                # the fixed stage target stored by the tolerance state. The
                # moving VLA nominal target is a different diagnostic.
                np.degrees(rotational_tolerance.boundary_tolerance(rotation)),
                np.degrees(rotational_tolerance.postgrasp_error_bias),
                live_tolerance_ema_weights,
            )
            panel.evaluation(
                evaluation_summary,
                evaluation_recorder.recording,
            )
            panel.recording_state(evaluation_recorder.recording, trajectory_recorder.recording, trajectory_recorder.playing, trajectory_recorder.progress)
            panel.preset_task_status(displayed_preset_status())
            if wrist_renderer is not None:
                wrist_renderer.update_scene(data, camera="wrist_camera")
                assert side_renderer is not None
                side_renderer.update_scene(data, camera=side_camera_name)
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
        if requested_scene is not None or requested_robot is not None:
            return {
                "scene": requested_scene or active_scene_name,
                "scene_group": requested_scene_group or args.scene_group,
                "scene_choice": requested_scene_choice or args.scene_choice,
                "robot": requested_robot or robot_spec.uid,
            }
        return None

    steps_per_frame = max(1, int(round((1.0 / VIEWER_REFRESH_HZ) / physics_dt)))
    simulated_frame_dt = steps_per_frame * physics_dt
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        schedule_mujoco_viewer_placement()
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = front_camera_id
        boundary_surface: WorkspaceBoundarySurface | None = None
        reachability_view_key: tuple[bool, float, float] | None = None

        def update_reachability_view() -> None:
            nonlocal reachability_view_key
            nonlocal boundary_surface
            snapshot = cached_snapshot
            show = bool(
                snapshot is not None
                and snapshot.show_reachability_map
            )
            view_key = (
                show,
                1.0 if snapshot is None else snapshot.workspace_boundary_distance_min,
                1.0 if snapshot is None else snapshot.workspace_boundary_distance_max,
            )
            if view_key == reachability_view_key:
                return
            reachability_view_key = view_key
            if viewer.user_scn is None:
                return
            if not show:
                with viewer.lock():
                    clear_reachability_scene(viewer.user_scn)
                viewer.clear_texts()
                if panel is not None:
                    panel.reachability_status("3D boundary hidden")
                return
            try:
                if boundary_surface is None:
                    path = (
                        Path(args.reachability_map_dir)
                        / f"{robot_spec.uid}_workspace_boundary_v2.npz"
                        if args.reachability_map_dir is not None
                        else default_boundary_surface_path(robot_spec.uid)
                    )
                    boundary_surface = WorkspaceBoundarySurface.load(path)
                with viewer.lock():
                    line_count = populate_workspace_boundary_surface_scene(
                        viewer.user_scn,
                        boundary_surface,
                        factor_lower=view_key[1],
                        factor_upper=view_key[2],
                        maximum_lines=3000,
                    )
                bounds = boundary_surface.search_bounds_xy_m
                viewer.set_texts((
                    None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    f"{robot_spec.label} workspace boundary ({line_count} lines)",
                    (
                        "cyan = IK boundary (factor 1) | green/orange = selected limits\n"
                        f"X {bounds[0, 0]:.2f}..{bounds[0, 1]:.2f}  "
                        f"Y {bounds[1, 0]:.2f}..{bounds[1, 1]:.2f}  "
                        f"factor {view_key[1]:.2f}..{view_key[2]:.2f}\n"
                        "each 0.1 factor = 5 cm signed normal offset"
                    ),
                ))
                if panel is not None:
                    panel.reachability_status(
                        f"2 mm IK boundary | factor {view_key[1]:.2f}..{view_key[2]:.2f}"
                    )
            except (FileNotFoundError, ValueError) as error:
                with viewer.lock():
                    clear_reachability_scene(viewer.user_scn)
                viewer.set_texts((
                    None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    "Workspace boundary unavailable", str(error),
                ))
                if panel is not None:
                    panel.reachability_status("3D boundary unavailable")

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
            update_reachability_view()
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
    if requested_scene is not None or requested_robot is not None:
        return {
            "scene": requested_scene or active_scene_name,
            "scene_group": requested_scene_group or args.scene_group,
            "scene_choice": requested_scene_choice or args.scene_choice,
            "robot": requested_robot or robot_spec.uid,
        }
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-robot MuJoCo teleoperation with live RangedIK and DLS selection.")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--scene", choices=SceneManager.UI_NAMES, default=GEOMETRY_PLATE_BOX_UPRIGHT_SCENE, help="Load exactly one UI-visible object scene into the isolated worker.")
    parser.add_argument("--scene-group", choices=scene_groups(), default=TRAINING_TASK_GROUP, help="Initial first-level scene collection shown in the UI.")
    parser.add_argument("--scene-choice", default=None, help="Initial second-level logical scene selection.")
    parser.add_argument("--robot", choices=ROBOT_CHOICES, default="panda", help="Robot embodiment loaded by the isolated worker.")
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--camera-adjust", choices=("none", "main", "wrist"), default="none", help="Enable keyboard camera calibration for the selected view; default: none.")
    parser.add_argument("--gripper-force-scale", type=float, default=DEFAULT_GRIPPER_FORCE_SCALE)
    parser.add_argument("--max-gripper-force", type=float, default=DEFAULT_MAX_GRIPPER_FORCE)
    parser.add_argument("--finger-friction", type=float, default=DEFAULT_FINGER_SLIDE_FRICTION)
    parser.add_argument("--physics-timestep", type=float, default=DEFAULT_MAX_PHYSICS_TIMESTEP)
    parser.add_argument("--object-clearance", type=float, default=0.05, help="Minimum XY surface gap between independently placed object groups, in metres.")
    parser.add_argument("--placement-difficulty", type=float, default=0.0, help="Home-orientation tabletop reachability difficulty in [0, 1].")
    parser.add_argument(
        "--reachability-map-dir", type=Path, default=None,
        help=(
            "Directory containing <robot>_table_home_v1.npz and "
            "<robot>_workspace_boundary_v2.npz."
        ),
    )
    parser.add_argument("--ranged-max-iterations", type=int, default=100, help="PANOC iteration ceiling (the author branch's default is 100).")
    parser.add_argument("--ranged-max-time", type=float, default=0.095, help="Per-update time budget in seconds; set 0 to disable for offline reference runs.")
    parser.add_argument("--sqp-max-iterations", type=int, default=20, help="Full-space constrained SQP major-iteration ceiling.")
    parser.add_argument("--sqp-max-time", type=float, default=0.095, help="Per-update SQP time budget in seconds; set 0 to disable.")
    return parser.parse_args()
