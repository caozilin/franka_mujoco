"""Headless MuJoCo RGB + JSON collection for preset manipulation tasks."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import secrets
import shutil
import sys
from typing import Any, Callable

import mujoco
import numpy as np
import imageio_ffmpeg

from ranged_ik import RangedIK
from ranged_ik.objective import ObjectiveSettings
from ranged_ik.types import OptimizerSettings
from tasks import create_task_evaluator
from teleop.camera_calibration import set_wrist_camera_calibration
from teleop.camera_randomization import FrontCameraRandomizer, focus_on_world_x
from teleop.config import (
    DEFAULT_FINGER_SLIDE_FRICTION,
    DEFAULT_GRIPPER_FORCE_SCALE,
    DEFAULT_MAX_GRIPPER_FORCE,
    GRIPPER_CLOSED_CTRL,
    GRIPPER_OPEN_CTRL,
    GRIPPER_TRAVEL_TIME,
    TELEOP_DT,
)
from teleop.gripper_phase import GripperPhase, GripperPhaseClassifier
from teleop.ik import TargetPose
from teleop.light_randomization import LightRandomizer
from teleop.math3d import continuous_rotation_vector, rotation_vector
from teleop.model import configure_contact_solver, configure_gripper, ee_pose, find_handles, set_home
from teleop.object_randomization import ObjectLayoutLimits, ObjectLayoutRandomizer
from teleop.preset_tasks import (
    BALL_TO_PLATE_TASK,
    BLOCK_TO_PLATE_TASK,
    CYLINDER_TO_PLATE_TASK,
    PresetTaskExecutor,
)
from teleop.scene_model import load_scene_model
from teleop.scenes import SceneManager
from teleop.table_randomization import TableRandomizer

from .annotations import BOX_ROTATION_TOLERANCE_RAD, annotate_box_phases


TASK_LANGUAGE = {
    BLOCK_TO_PLATE_TASK: "Place the blue rectangular block on the round white plate",
    BALL_TO_PLATE_TASK: "Place the ball on the plate",
    CYLINDER_TO_PLATE_TASK: "Place the cylinder on the plate",
}
TASK_INSTRUCTION_VARIANTS = {
    BLOCK_TO_PLATE_TASK: (
        "Place the blue rectangular block on the round white plate",
        "Put the tall blue rectangular block onto the white plate",
        "Move the upright blue block onto the round white plate",
        "Pick up the tall blue rectangular block and place it on the white plate",
        "Transfer the upright blue rectangular block to the round white plate",
        "Place the tall rectangular block on the white plate",
        "Put the upright rectangular block onto the round white plate",
        "Move the tall rectangular block to the white plate",
        "Pick up the upright rectangular block and set it on the round white plate",
        "Transfer the tall rectangular block onto the white plate",
    ),
}
DATASET_SCHEMA_VERSION = "3.0"
ROTATION_VECTOR_INITIAL_REFERENCE = np.array((np.pi, 0.0, 0.0))


def _progress_bar(current: int, total: int, width: int = 22) -> str:
    """Render a fixed-width terminal bar without adding a UI dependency."""
    total = max(1, int(total))
    current = min(max(0, int(current)), total)
    filled = int(width * current / total)
    return f"[{'=' * filled}{' ' * (width - filled)}] {current}/{total}"


class _CollectionProgress:
    """One-line batch and current-plan progress for PowerShell terminals."""

    def __init__(self, episode_total: int) -> None:
        self.episode_total = episode_total
        self._last_width = 0

    def update(
        self,
        episode_completed: int,
        episode_number: int,
        seed: int,
        frame_count: int,
        plan_current: int,
        plan_total: int,
    ) -> None:
        line = (
            f"Batch {_progress_bar(episode_completed, self.episode_total)}  "
            f"Episode {episode_number}/{self.episode_total} seed={seed}  "
            f"Plan {_progress_bar(plan_current, plan_total)}  frames={frame_count}"
        )
        padding = " " * max(0, self._last_width - len(line))
        print(f"\r{line}{padding}", end="", file=sys.stderr, flush=True)
        self._last_width = len(line)

    def newline(self) -> None:
        if self._last_width:
            print(file=sys.stderr, flush=True)
            self._last_width = 0

for _task_id, _instruction in TASK_LANGUAGE.items():
    if not _instruction.isascii() or _instruction.endswith((".", "?", "!", "。", "？", "！")):
        raise RuntimeError(
            f"Task {_task_id!r} must use an English instruction without terminal punctuation"
        )


def _validate_instructions(task_id: str, instructions: list[str] | tuple[str, ...]) -> list[str]:
    cleaned = [str(instruction).strip() for instruction in instructions]
    if not cleaned:
        raise ValueError(f"Task {task_id!r} requires at least one instruction")
    for instruction in cleaned:
        if not instruction:
            raise ValueError(f"Task {task_id!r} contains an empty instruction")
        if not instruction.isascii():
            raise ValueError(f"Task {task_id!r} instructions must be English ASCII text")
        if instruction.endswith((".", "?", "!", "。", "？", "！")):
            raise ValueError(f"Task {task_id!r} instructions must not use terminal punctuation")
    return cleaned


def load_or_create_instructions(output_dir: Path, task_id: str) -> tuple[Path, list[str]]:
    """Load the editable task instruction set or create its default file."""
    path = output_dir / "instructions.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("task_id") != task_id:
            raise ValueError("Instruction file belongs to a different task")
        instructions = _validate_instructions(task_id, payload.get("instructions", ()))
    else:
        defaults = TASK_INSTRUCTION_VARIANTS.get(task_id, (TASK_LANGUAGE[task_id],))
        instructions = _validate_instructions(task_id, defaults)
        payload = {"task_id": task_id, "instructions": instructions}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path, instructions

_DATASET_PHASE = {
    GripperPhase.PRE_GRASP: 1,
    GripperPhase.GRASP_RELEASE: 0,
    GripperPhase.POST_GRASP: 2,
}


@dataclass(frozen=True)
class CollectionConfig:
    scene: str = "Blocks"
    task: str = BLOCK_TO_PLATE_TASK
    batch_size: int = 5
    output_dir: Path = Path("datasets/blocks_blue_block_to_plate")
    width: int = 640
    height: int = 480
    maximum_frames: int = 600
    object_clearance_m: float = 0.05
    mode: str = "overwrite"
    maximum_attempts: int = 100

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.width <= 0 or self.height <= 0 or self.width * 3 != self.height * 4:
            raise ValueError("RGB images must use a positive 4:3 resolution")
        if self.width % 2 or self.height % 2:
            raise ValueError("H.264 yuv420p requires even image dimensions")
        if self.maximum_frames <= 0:
            raise ValueError("maximum_frames must be positive")
        if self.scene != "Blocks" or self.task != BLOCK_TO_PLATE_TASK:
            raise ValueError("The first collector supports only Blocks / Blue block -> plate")
        if self.mode not in {"overwrite", "append"}:
            raise ValueError("mode must be 'overwrite' or 'append'")
        if self.maximum_attempts < self.batch_size:
            raise ValueError("maximum_attempts must be at least batch_size")


def _json_array(value: np.ndarray) -> list[Any]:
    return np.asarray(value).tolist()


def _pose_json(position: np.ndarray, rotation_vector_base: np.ndarray) -> dict[str, Any]:
    return {
        "position_m": _json_array(position),
        "rotation_vector_base_rad": _json_array(rotation_vector_base),
    }


def _layout_json(layout: Any) -> dict[str, Any]:
    return {
        "minimum_clearance_m": float(layout.minimum_clearance_m),
        "placements": [
            {
                "bodies": list(item.names),
                "anchor_xy_m": _json_array(item.anchor_xy),
                "yaw_rad": float(item.yaw_rad),
            }
            for item in layout.placements
        ],
    }


def _task_metadata(config: CollectionConfig, instruction_file: str) -> dict[str, Any]:
    """Return fields that are invariant across every episode of this task."""
    weights = ObjectiveSettings.reference_defaults()
    return {
        "schema_version": DATASET_SCHEMA_VERSION,
        "scene": config.scene,
        "task_id": config.task,
        "task_name": TASK_LANGUAGE[config.task],
        "instruction_file": instruction_file,
        "frequency_hz": 10.0,
        "action_format": {
            "dimension": 7,
            "translation": "base-frame delta XYZ in metres",
            "rotation": "tool-frame rotation-vector delta RxRyRz in radians",
            "gripper": "-1 open, +1 close",
        },
        "phase_labels": {"0": "Transition", "1": "Free", "2": "Attached"},
        "rotation_representation": {
            "type": "temporally continuous rotation vector",
            "frame": "base",
            "unit": "rad",
            "initial_branch_reference_rad": _json_array(ROTATION_VECTOR_INITIAL_REFERENCE),
            "branch_rule": "nearest equivalent 2*pi branch to previous frame",
        },
        "video": {
            "resolution": [config.width, config.height],
            "streams": {"main_rgb": "main_rgb.mp4", "wrist_rgb": "wrist_rgb.mp4"},
            "codec": "H.264",
            "pixel_format": "yuv420p",
            "fps": 10.0,
        },
        "controller": {
            "method": "RangedIK with all six Cartesian axes Specific",
            "max_iterations": 24,
            "max_time_s": None,
            "objective_weights": {
                "position": weights.position_weight,
                "rotation": weights.rotation_weight,
                "velocity": weights.velocity_weight,
                "acceleration": weights.acceleration_weight,
                "jerk": weights.jerk_weight,
                "joint_limits": weights.joint_limit_weight,
                "manipulability": weights.manipulability_weight,
                "self_collision": weights.self_collision_weight,
            },
        },
        "collection": {
            "maximum_frames_per_episode": config.maximum_frames,
            "minimum_object_clearance_m": config.object_clearance_m,
            "nominal_seed": -1,
            "random_seed_type": "unique unsigned 32-bit integer",
        },
        "annotation": {
            "rotation_tolerance_profiles_rad": {
                name: _json_array(value)
                for name, value in BOX_ROTATION_TOLERANCE_RAD.items()
            },
            "transition_assignment": "first half uses preceding stable annotation; second half uses following stable annotation",
        },
        "success_evaluation": {
            "source": "MuJoCo privileged state and physics contacts",
            "required_stable_frames": 5,
            "linear_speed_limit_m_s": 0.03,
            "angular_speed_limit_rad_s": 0.30,
            "plate_edge_margin_m": 0.003,
            "prohibited_contacts": [
                "robot with distractor, plate, or table",
                "non-finger robot link with target",
                "target with distractor",
            ],
        },
    }


def _render_rgb(renderer: mujoco.Renderer, data: mujoco.MjData, camera: str) -> np.ndarray:
    renderer.update_scene(data, camera=camera)
    return np.ascontiguousarray(renderer.render(), dtype=np.uint8)


def _episode_directory(root: Path, episode_index: int, seed: int) -> Path:
    return root / f"episode_{episode_index:04d}_seed_{seed}"


def _archive_failed_episode(
    root: Path,
    episode: dict[str, Any],
    attempt_index: int,
) -> dict[str, Any]:
    """Move one complete failed attempt outside the trainable episode set."""
    failed_root = root / "failed_episodes"
    failed_root.mkdir(exist_ok=True)
    source = root / str(episode["path"])
    destination = failed_root / (
        f"attempt_{attempt_index:05d}_episode_{int(episode['episode_index']):04d}"
        f"_seed_{int(episode['seed'])}"
    )
    if destination.exists():
        raise FileExistsError(f"Failure archive already exists: {destination}")
    shutil.move(str(source), str(destination))
    archived = dict(episode)
    archived["attempt_index"] = int(attempt_index)
    archived["path"] = destination.relative_to(root).as_posix()
    return archived


def sample_batch_seeds(
    batch_size: int,
    *,
    include_nominal: bool = True,
    excluded: set[int] | None = None,
) -> list[int]:
    """Return nominal seed -1 followed by unique random 32-bit seeds.

    The random selection itself intentionally changes between collection runs;
    every selected seed is persisted in JSON so an individual episode remains
    exactly reproducible afterward.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    excluded = set() if excluded is None else set(excluded)
    seeds = [-1] if include_nominal else []
    selected: set[int] = set(excluded)
    while len(seeds) < batch_size:
        seed = secrets.randbelow(1 << 32)
        if seed not in selected:
            selected.add(seed)
            seeds.append(seed)
    return seeds


def _collect_episode(
    config: CollectionConfig,
    episode_index: int,
    seed: int,
    instruction_index: int,
    progress: Callable[[int, int, int], None] | None = None,
) -> dict[str, Any]:
    episode_dir = _episode_directory(config.output_dir, episode_index, seed)
    if episode_dir.exists():
        raise FileExistsError(f"Episode already exists: {episode_dir}")
    episode_dir.mkdir(parents=True)
    main_video_path = episode_dir / "main_rgb.mp4"
    wrist_video_path = episode_dir / "wrist_rgb.mp4"

    model = load_scene_model(config.scene)
    handles = find_handles(model)
    configure_contact_solver(model, 0.001)
    configure_gripper(
        model, handles, DEFAULT_GRIPPER_FORCE_SCALE,
        DEFAULT_MAX_GRIPPER_FORCE, DEFAULT_FINGER_SLIDE_FRICTION,
    )
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    scene_manager = SceneManager(model, loaded_scene=config.scene)
    scene_manager.activate(data, config.scene)

    work_surface_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    front_camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
    wrist_camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_camera")
    if min(work_surface_id, front_camera_id, wrist_camera_id) < 0:
        raise RuntimeError("Dataset scene is missing a required table or camera")

    table_randomizer = TableRandomizer(model.body_pos[work_surface_id])
    table_pose = table_randomizer.sample(seed)
    model.body_pos[work_surface_id] = table_pose.position
    scene_manager.set_workspace_offset(data, table_pose.offset)
    object_randomizer = ObjectLayoutRandomizer(
        model, scene_manager,
        limits=ObjectLayoutLimits(minimum_clearance_m=config.object_clearance_m),
    )
    layout = object_randomizer.apply(data, seed)

    front_base_position = model.cam_pos[front_camera_id].copy()
    front_base_quaternion = model.cam_quat[front_camera_id].copy()
    front_focus = focus_on_world_x(
        front_base_position, front_base_quaternion,
        float(model.body_pos[work_surface_id, 0]),
    )
    camera_pose = FrontCameraRandomizer(
        front_base_position, front_base_quaternion, front_focus,
    ).sample(seed)
    model.cam_pos[front_camera_id] = camera_pose.position
    model.cam_quat[front_camera_id] = camera_pose.quaternion
    set_wrist_camera_calibration(model, wrist_camera_id, 0.0, 0.004, 0.0)

    light_randomizer = LightRandomizer(model)
    lighting = light_randomizer.sample(seed)
    light_randomizer.apply(model, lighting)
    mujoco.mj_forward(model, data)

    main_renderer = mujoco.Renderer(model, height=config.height, width=config.width)
    wrist_renderer = mujoco.Renderer(model, height=config.height, width=config.width)
    main_writer = imageio_ffmpeg.write_frames(
        str(main_video_path), (config.width, config.height), fps=10,
        codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
        quality=8, macro_block_size=1,
    )
    wrist_writer = imageio_ffmpeg.write_frames(
        str(wrist_video_path), (config.width, config.height), fps=10,
        codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
        quality=8, macro_block_size=1,
    )
    main_writer.send(None)
    wrist_writer.send(None)
    executor = PresetTaskExecutor(model)
    phase_classifier = GripperPhaseClassifier(model)
    evaluator = create_task_evaluator(config.scene, config.task, model)
    position, rotation = ee_pose(data, handles)
    executor.start(config.task, config.scene, data, position, rotation, seed)
    target = TargetPose(position.copy(), rotation.copy())
    previous_nominal_position = position.copy()
    previous_nominal_rotation = rotation.copy()
    previous_nominal_rotvec = ROTATION_VECTOR_INITIAL_REFERENCE.copy()
    previous_actual_rotvec = ROTATION_VECTOR_INITIAL_REFERENCE.copy()
    # Dataset demonstrations use the same complete optimization framework as
    # the ranged controller, with all six Cartesian axes kept Specific. This
    # makes tolerance release the only method-level change in later studies.
    ik = RangedIK(
        model, handles,
        OptimizerSettings(max_iterations=24, max_time_s=float("inf")),
        ObjectiveSettings.reference_defaults(),
    )
    active_dofs = np.ones(6, dtype=bool)
    joint_command = data.qpos[handles.qpos_ids].copy()
    gripper_ctrl = GRIPPER_OPEN_CTRL
    gripper_closed = False
    gripper_speed = abs(GRIPPER_OPEN_CTRL - GRIPPER_CLOSED_CTRL) / GRIPPER_TRAVEL_TIME
    physics_steps = max(1, int(round(TELEOP_DT / float(model.opt.timestep))))
    frames: list[dict[str, Any]] = []
    tail_ticks = 0
    timed_out = False

    try:
        for frame_index in range(config.maximum_frames):
            actual_position, actual_rotation = ee_pose(data, handles)
            command = executor.command(actual_position, actual_rotation) if executor.active else None
            if command is not None:
                target.position = command.position.copy()
                target.rotation = command.rotation.copy()
                gripper_closed = bool(command.gripper_closed)
            else:
                tail_ticks += 1

            action = np.concatenate((
                target.position - previous_nominal_position,
                rotation_vector(previous_nominal_rotation.T @ target.rotation),
                np.array((1.0 if gripper_closed else -1.0,)),
            ))
            previous_nominal_position = target.position.copy()
            previous_nominal_rotation = target.rotation.copy()

            joint_target, diagnostics = ik.solve(data, target, active_dofs)
            interpolation_start = joint_command.copy()
            for physics_index in range(physics_steps):
                alpha = (physics_index + 1) / physics_steps
                joint_command = (1.0 - alpha) * interpolation_start + alpha * joint_target
                data.ctrl[handles.actuator_ids] = joint_command
                gripper_goal = GRIPPER_CLOSED_CTRL if gripper_closed else GRIPPER_OPEN_CTRL
                maximum_step = gripper_speed * float(model.opt.timestep)
                gripper_ctrl += float(np.clip(gripper_goal - gripper_ctrl, -maximum_step, maximum_step))
                data.ctrl[handles.gripper_id] = gripper_ctrl
                mujoco.mj_step(model, data)
                evaluator.observe_contacts(data, frame_index)

            observed_phase = phase_classifier.update_from_data(data, gripper_closed).phase
            phase = _DATASET_PHASE[observed_phase]
            evaluator.observe_frame(data, gripper_closed)
            actual_position, actual_rotation = ee_pose(data, handles)
            nominal_rotvec = continuous_rotation_vector(
                target.rotation, previous_nominal_rotvec,
            )
            actual_rotvec = continuous_rotation_vector(
                actual_rotation, previous_actual_rotvec,
                reference=nominal_rotvec, reference_weight=0.7,
            )
            previous_nominal_rotvec = nominal_rotvec
            previous_actual_rotvec = actual_rotvec
            main_writer.send(_render_rgb(main_renderer, data, "front_view"))
            wrist_writer.send(_render_rgb(wrist_renderer, data, "wrist_camera"))
            finger_positions = data.qpos[phase_classifier.qpos_ids].copy()
            frames.append({
                "index": frame_index,
                "time_s": (frame_index + 1) * TELEOP_DT,
                # Both MP4 streams use exactly this zero-based frame index.
                "video_frame_index": frame_index,
                "joint_state": {
                    "position_rad": _json_array(data.qpos[handles.qpos_ids]),
                    "velocity_rad_s": _json_array(data.qvel[handles.dof_ids]),
                },
                "ee_state": _pose_json(actual_position, actual_rotvec),
                "gripper_state": {
                    "finger_positions_m": _json_array(finger_positions),
                    "aperture_m": float(np.sum(finger_positions)),
                },
                "action": _json_array(action),
                "phase": phase,
                "nominal_target_pose": _pose_json(target.position, nominal_rotvec),
                "optimizer": {
                    "iterations": int(diagnostics.iterations),
                    "cost": float(diagnostics.cost),
                },
            })
            if progress is not None:
                plan_total = len(executor.frames)
                plan_current = plan_total if not executor.active else min(executor.index + 1, plan_total)
                progress(len(frames), plan_current, plan_total)

            # Retain a short fully-open tail so the release Transition obtains
            # a following Free endpoint for nearest-stage annotation.
            if evaluator.should_abort:
                break
            if not executor.active and tail_ticks >= 12:
                break
        else:
            timed_out = True
    finally:
        main_writer.close()
        wrist_writer.close()
        main_renderer.close()
        wrist_renderer.close()

    stage_annotations = annotate_box_phases(frames)
    block_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_tall_block")
    plate_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_plate")
    horizontal_error = float(np.linalg.norm(data.xpos[block_id, :2] - data.xpos[plate_id, :2]))
    evaluation = evaluator.result(not executor.active, timed_out)

    payload = {
        "episode": {
            "instruction_index": instruction_index,
            "seed": seed,
            "episode_index": episode_index,
            "frame_count": len(frames),
            "domain_randomization": {
                "table_offset_m": _json_array(table_pose.offset),
                "front_camera_local_translation_m": _json_array(camera_pose.local_translation),
                "front_camera_local_angles_deg": _json_array(camera_pose.local_angles_deg),
                "lighting_brightness": _json_array(lighting.brightness),
                "object_layout": _layout_json(layout),
            },
            "result": {
                **evaluation,
                "final_block_plate_xy_error_m": horizontal_error,
            },
        },
        "stage_annotations": stage_annotations,
        "trajectory": frames,
    }
    metadata_path = episode_dir / "trajectory.json"
    metadata_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "episode_index": episode_index,
        "seed": seed,
        "path": episode_dir.name,
        "frames": len(frames),
        "instruction_index": instruction_index,
        "success": bool(evaluation["success"]),
        "termination_reason": str(evaluation["termination_reason"]),
    }


def collect_batch(config: CollectionConfig) -> Path:
    """Collect ``batch_size`` successful demonstrations, retrying failures."""
    manifest_path = config.output_dir / "manifest.json"
    task_metadata_path = config.output_dir / "task_metadata.json"
    failure_manifest_path = config.output_dir / "failed_episodes" / "manifest.json"
    if config.mode == "overwrite":
        # Keep the task directory itself. On Windows, Explorer or an editor may
        # hold a directory handle that prevents rmdir even though every dataset
        # file is removable.
        config.output_dir.mkdir(parents=True, exist_ok=True)
        for child in config.output_dir.iterdir():
            # Instructions are task-level annotations and may be curated by
            # hand. Overwriting demonstrations must never discard them.
            if child.name == "instructions.json":
                continue
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        existing_episodes: list[dict[str, Any]] = []
        existing_failures: list[dict[str, Any]] = []
    else:
        config.output_dir.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists():
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_episodes = list(existing_manifest.get("episodes", ()))
        elif any(config.output_dir.iterdir()):
            raise RuntimeError("Append target is non-empty but has no manifest.json")
        else:
            existing_episodes = []

        if failure_manifest_path.exists():
            failure_manifest = json.loads(failure_manifest_path.read_text(encoding="utf-8"))
            existing_failures = list(failure_manifest.get("failures", ()))
        else:
            existing_failures = []

    existing_seeds = {
        int(episode["seed"])
        for episode in (*existing_episodes, *existing_failures)
    }
    instruction_path, instructions = load_or_create_instructions(config.output_dir, config.task)
    metadata = _task_metadata(config, instruction_path.name)
    if config.mode == "append":
        if manifest_path.exists() and not task_metadata_path.exists():
            raise RuntimeError("Append target has no task_metadata.json")
        if task_metadata_path.exists():
            existing_metadata = json.loads(task_metadata_path.read_text(encoding="utf-8"))
            if existing_metadata != metadata:
                raise ValueError("Append configuration differs from task_metadata.json")
    task_metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    start_index = 0 if not existing_episodes else max(
        int(episode["episode_index"]) for episode in existing_episodes
    ) + 1
    progress = _CollectionProgress(config.batch_size)
    new_episodes: list[dict[str, Any]] = []
    new_failures: list[dict[str, Any]] = []
    attempted_seeds = set(existing_seeds)
    next_seed = -1 if -1 not in attempted_seeds else sample_batch_seeds(
        1, include_nominal=False, excluded=attempted_seeds,
    )[0]
    attempts = 0
    try:
        while len(new_episodes) < config.batch_size:
            if attempts >= config.maximum_attempts:
                raise RuntimeError(
                    f"Only collected {len(new_episodes)}/{config.batch_size} successful episodes "
                    f"after {attempts} attempts; see {failure_manifest_path}"
                )
            seed = next_seed
            attempted_seeds.add(seed)
            attempts += 1
            success_offset = len(new_episodes)
            episode_number = success_offset + 1
            progress.update(success_offset, episode_number, seed, 0, 0, 1)
            episode_index = start_index + success_offset
            instruction_index = episode_index % len(instructions)
            episode = _collect_episode(
                config,
                episode_index,
                seed,
                instruction_index,
                progress=lambda frames, plan_current, plan_total, offset=success_offset,
                episode_number=episode_number, seed=seed: progress.update(
                    offset, episode_number, seed, frames, plan_current, plan_total,
                ),
            )
            if episode["success"]:
                new_episodes.append(episode)
                progress.update(
                    len(new_episodes), episode_number, seed,
                    int(episode["frames"]), 1, 1,
                )
            else:
                archived = _archive_failed_episode(
                    config.output_dir, episode, len(existing_failures) + len(new_failures),
                )
                new_failures.append(archived)
                progress.newline()
                print(
                    f"Attempt {attempts} seed={seed} failed: "
                    f"{episode['termination_reason']}; archived at {archived['path']}",
                    file=sys.stderr,
                    flush=True,
                )
                failures = [*existing_failures, *new_failures]
                failure_manifest_path.write_text(json.dumps({
                    "schema_version": DATASET_SCHEMA_VERSION,
                    "failure_count": len(failures),
                    "failures": failures,
                }, ensure_ascii=False, indent=2), encoding="utf-8")
            next_seed = sample_batch_seeds(
                1, include_nominal=False, excluded=attempted_seeds,
            )[0]
    finally:
        progress.newline()
    episodes = [*existing_episodes, *new_episodes]
    manifest = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "task_metadata_file": task_metadata_path.name,
        "instruction_file": instruction_path.name,
        "episode_count": len(episodes),
        "last_operation": {
            "mode": config.mode,
            "episodes_added": len(new_episodes),
            "failed_attempts": len(new_failures),
            "total_attempts": attempts,
        },
        "episodes": episodes,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path
