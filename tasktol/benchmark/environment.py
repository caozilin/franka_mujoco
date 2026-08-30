"""Offscreen MuJoCo environment for traditional seven-dimensional VLA actions."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import mujoco
import numpy as np

from ..config import (
    DEFAULT_FINGER_SLIDE_FRICTION,
    DEFAULT_GRIPPER_FORCE_SCALE,
    DEFAULT_MAX_GRIPPER_FORCE,
    GRIPPER_TRAVEL_TIME,
    TELEOP_DT,
)
from ..control.dls import TargetPose
from ..control.joint_tracker import JointReferenceTracker
from ..control.block_sqp import (
    BLOCK_POSITION_TOLERANCE_M,
    BLOCK_ROTATION_TOLERANCE_RAD,
    BLOCK_STEP_TOLERANCE_RAD,
    BlockSQPIK,
    BlockSQPSettings,
)
from ..control.constrained_sqp import SQPSettings
from ..control.ranged_ik import RangedIK
from ..control.ranged_ik.objective import ObjectiveSettings
from ..control.ranged_ik.types import OptimizerSettings
from ..geometry import (
    canonical_rotation_vector,
    continuous_rotation_vector,
    rotation_matrix,
    rotation_vector,
)
from ..policies.base import PolicyStep
from ..policies.openpi.client import franka_mujoco_observation
from ..simulation.cameras import set_wrist_camera_calibration
from ..simulation.loader import load_scene_model
from ..simulation.robots import dataset_joint_state, get_robot_spec
from ..simulation.randomization.camera import FrontCameraRandomizer, focus_on_world_x
from ..simulation.randomization.light import LightRandomizer
from ..simulation.randomization.objects import ObjectLayoutLimits, ObjectLayoutRandomizer
from ..reachability.layout import (
    WORKSPACE_BOUNDARY_DISTANCE_MAX,
    WORKSPACE_BOUNDARY_DISTANCE_MIN,
    WORKSPACE_BOUNDARY_MODES,
    apply_blocks_difficulty,
    apply_training_workspace_boundary,
)
from ..simulation.randomization.table import TableRandomizer
from ..simulation.randomization.routing import RandomizationSeedRouting
from ..simulation.robot import (
    configure_contact_solver,
    configure_gripper,
    ee_pose,
    find_handles,
    set_gripper_fully_open,
    set_home,
)
from ..simulation.scenes import SceneManager
from ..tasks import create_task_evaluator
from ..tasks.catalog import pot_lid_task_variant_index
from ..tasks.phases import ManipulationPhase, PhaseClassifier
from ..tasks.joint_safety import trajectory_controller_handles
from ..tolerance.oracle import (
    PlannedTaskTolerance,
    TOLERANCE_MODE_DATASET_ORACLE,
    TOLERANCE_MODE_OFF,
    TOLERANCE_MODE_POLICY_PREDICTED,
    TOLERANCE_MODES,
    precompute_dataset_oracle_tolerance,
)
from ..tolerance.runtime import (
    advance_reference_pose,
    advance_shadow_orientation_reference,
    project_rotation_cycle_target,
)
from ..tolerance.annotations import box_tolerance_frame
from ..tolerance.prediction import (
    FilteredStagePrediction,
    StagePredictionEMA,
    ground_truth_tolerance_bounds_rad,
)
from ..tolerance.state import (
    ORIENTATION_REFERENCE_BASELINE,
    ORIENTATION_REFERENCE_MODES,
    ORIENTATION_REFERENCE_SHADOW,
    RotationalToleranceState,
    ShadowOrientationDiagnostics,
    ZeroToleranceOrientationState,
    stage_handoff_target,
)
from .metrics import (
    BenchmarkEpisodeResult,
    MultiRateEvaluationRecorder,
)
from .runner import BenchmarkCase


_SETTLE_TIME_S = 1.0
_RANDOMIZED_ENVIRONMENT_SEED_FOR_NOMINAL_EPISODE = 0x42584D4B5


def _array(value: Any) -> list[Any]:
    return np.asarray(value).tolist()


def _orientation_semantic_key(
    phase: ManipulationPhase,
    subtask_index: int,
    tolerance: RotationalToleranceState,
) -> tuple[int, int, tuple[float, ...]]:
    """Identify the task-stage constraint that owns one shadow anchor."""
    target_key = tuple(
        float(value) for value in np.round(tolerance.target.reshape(-1), 12)
    )
    return int(phase), int(subtask_index), target_key


def _render(renderer: mujoco.Renderer, data: mujoco.MjData, camera: str) -> np.ndarray:
    renderer.update_scene(data, camera=camera)
    return np.ascontiguousarray(renderer.render(), dtype=np.uint8)


def _layout_json(layout: Any) -> dict[str, Any]:
    minimum_clearance = float(layout.minimum_clearance_m)
    return {
        "minimum_clearance_m": (
            minimum_clearance if math.isfinite(minimum_clearance) else None
        ),
        "placements": [
            {
                "bodies": list(item.names),
                "anchor_xy_m": _array(item.anchor_xy),
                "yaw_rad": float(item.yaw_rad),
            }
            for item in layout.placements
        ],
    }


@dataclass(frozen=True)
class BenchmarkEnvironmentConfig:
    output_dir: Path
    robot_uid: str = "panda"
    width: int = 640
    height: int = 480
    object_clearance_m: float = 0.05
    tolerance_mode: str = TOLERANCE_MODE_OFF
    dataset_task_id: str | None = None
    scene_variant_index: int | None = None
    environment_randomization: bool = False
    controller_mode: str = "ranged"
    orientation_reference_mode: str = ORIENTATION_REFERENCE_SHADOW
    placement_difficulty: float = 0.0
    reachability_map_dir: Path | None = None
    workspace_boundary_mode: str | None = None
    workspace_boundary_distance_min: float = WORKSPACE_BOUNDARY_DISTANCE_MIN
    workspace_boundary_distance_max: float = WORKSPACE_BOUNDARY_DISTANCE_MAX
    terminate_on_evaluation: bool = True

    def __post_init__(self) -> None:
        get_robot_spec(self.robot_uid)
        if self.width <= 0 or self.height <= 0 or self.width * 3 != self.height * 4:
            raise ValueError("Benchmark RGB images must use a positive 4:3 resolution")
        if self.width % 2 or self.height % 2:
            raise ValueError("H.264 yuv420p requires even image dimensions")
        if self.tolerance_mode not in TOLERANCE_MODES:
            raise ValueError(f"Unknown tolerance mode: {self.tolerance_mode}")
        if self.scene_variant_index is not None and self.scene_variant_index < 0:
            raise ValueError("scene_variant_index must be non-negative")
        if self.controller_mode not in {"ranged", "block_sqp"}:
            raise ValueError(
                f"Unknown benchmark controller: {self.controller_mode}",
            )
        if self.orientation_reference_mode not in ORIENTATION_REFERENCE_MODES:
            raise ValueError(
                "Unknown SQP orientation-reference mode: "
                f"{self.orientation_reference_mode}",
            )
        if not 0.0 <= self.placement_difficulty <= 1.0:
            raise ValueError("placement_difficulty must be in [0, 1]")
        if (
            self.workspace_boundary_mode is not None
            and self.workspace_boundary_mode not in WORKSPACE_BOUNDARY_MODES
        ):
            raise ValueError(
                f"Unknown workspace-boundary mode: "
                f"{self.workspace_boundary_mode!r}",
            )
        if not (
            0.0 <= self.workspace_boundary_distance_min
            <= self.workspace_boundary_distance_max <= 2.0
        ):
            raise ValueError(
                "workspace-boundary distance factors must satisfy "
                "0 <= min <= max <= 2",
            )
        if self.workspace_boundary_mode is not None and self.placement_difficulty:
            raise ValueError(
                "workspace-boundary mode and legacy placement difficulty "
                "cannot be enabled together",
            )
        if (
            self.tolerance_mode == TOLERANCE_MODE_DATASET_ORACLE
            and not self.dataset_task_id
        ):
            raise ValueError("ground-truth tolerance mode requires dataset_task_id")


class MuJoCoVLABenchmarkEnvironment:
    """Execute raw VLA actions with all six Cartesian axes kept Specific."""

    def __init__(self, config: BenchmarkEnvironmentConfig) -> None:
        self.config = config
        self.case: BenchmarkCase | None = None
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self._main_renderer: mujoco.Renderer | None = None
        self._wrist_renderer: mujoco.Renderer | None = None
        self._main_writer: Any = None
        self._wrist_writer: Any = None
        self._closed = False
        self._final_result: BenchmarkEpisodeResult | None = None
        self._timed_out = False
        self._override_reason: str | None = None
        self._policy_latencies_ms: list[float] = []
        self._frames: list[dict[str, Any]] = []
        self._domain_randomization: dict[str, Any] = {}
        self._cached_observation: dict[str, Any] | None = None
        self._cached_raw: dict[str, Any] | None = None
        self._rotational_tolerance: RotationalToleranceState | None = None
        self._active_phase: ManipulationPhase | None = None
        self._active_subtask_index = 0
        self._action_block: tuple[PolicyStep, ...] = ()
        self._block_joint_plan: np.ndarray | None = None
        self._block_plan_index = 0
        self._block_diagnostics: Any = None
        self._zero_tolerance_shadow = ZeroToleranceOrientationState()
        self._shadow_diagnostics: ShadowOrientationDiagnostics | None = None
        self._prediction_filter = StagePredictionEMA()
        self._filtered_prediction: FilteredStagePrediction | None = None
        self._ground_truth_stage_plan: PlannedTaskTolerance | None = None
        self._ground_truth_tolerance_bounds: dict[
            ManipulationPhase, np.ndarray
        ] = {}
        self._ground_truth_unavailable_reason: str | None = None

    def reset(self, case: BenchmarkCase) -> dict[str, Any]:
        if self.case is not None:
            raise RuntimeError("Create one benchmark environment per episode")
        self.case = case
        self.config.output_dir.mkdir(parents=True, exist_ok=False)

        spec = get_robot_spec(self.config.robot_uid)
        model = load_scene_model(case.scene, self.config.robot_uid)
        handles = find_handles(model, spec)
        configure_contact_solver(model, 0.001)
        configure_gripper(
            model, handles, DEFAULT_GRIPPER_FORCE_SCALE,
            DEFAULT_MAX_GRIPPER_FORCE, DEFAULT_FINGER_SLIDE_FRICTION,
        )
        data = mujoco.MjData(model)
        set_home(model, data, handles)
        home_rotation_vector = rotation_vector(ee_pose(data, handles)[1])
        scene_manager = SceneManager(model, loaded_scene=case.scene)
        fixed_variant_index = (
            self.config.scene_variant_index
            if self.config.scene_variant_index is not None
            else pot_lid_task_variant_index(case.task)
        )
        if fixed_variant_index is None:
            scene_manager.select_seeded_variant(case.seed)
        else:
            scene_manager.select_variant_index(fixed_variant_index)
        scene_manager.activate(data, case.scene)

        table_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
        front_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
        wrist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_camera")
        if min(table_id, front_id, wrist_id) < 0:
            raise RuntimeError("Benchmark scene is missing table or RGB cameras")

        seed_routing = RandomizationSeedRouting(
            case.seed, self.config.environment_randomization,
        )
        environment_seed = seed_routing.environment_seed
        if self.config.environment_randomization and case.seed == -1:
            # Seed -1 keeps the task/object layout nominal, but a benchmark
            # ratio may still select this episode for visual randomization.
            environment_seed = _RANDOMIZED_ENVIRONMENT_SEED_FOR_NOMINAL_EPISODE
        seed_routing_metadata = seed_routing.as_dict()
        if environment_seed != seed_routing.environment_seed:
            seed_routing_metadata.update({
                "environment_randomization_enabled": True,
                "environment_seed": environment_seed,
                "table_seed": environment_seed,
                "front_camera_seed": environment_seed,
                "lighting_seed": environment_seed,
            })
        table_pose = TableRandomizer(model.body_pos[table_id]).sample(
            environment_seed,
        )
        model.body_pos[table_id] = table_pose.position
        scene_manager.set_workspace_offset(data, table_pose.offset)
        layout = ObjectLayoutRandomizer(
            model, scene_manager,
            limits=ObjectLayoutLimits(minimum_clearance_m=self.config.object_clearance_m),
        ).apply(
            data,
            seed_routing.object_layout_seed,
            variant_index=fixed_variant_index,
        )
        difficult_layout = (
            apply_training_workspace_boundary(
                model, data, scene_manager, handles, case.task,
                self.config.workspace_boundary_mode,
                seed_routing.object_layout_seed,
                distance_factor_lower=(
                    self.config.workspace_boundary_distance_min
                ),
                distance_factor_upper=(
                    self.config.workspace_boundary_distance_max
                ),
                map_directory=self.config.reachability_map_dir,
            )
            if self.config.workspace_boundary_mode is not None
            else apply_blocks_difficulty(
                model, data, scene_manager, handles, case.task,
                self.config.placement_difficulty,
                seed_routing.object_layout_seed,
                map_directory=self.config.reachability_map_dir,
            )
        )

        front_position = model.cam_pos[front_id].copy()
        front_quaternion = model.cam_quat[front_id].copy()
        focus = focus_on_world_x(
            front_position, front_quaternion, float(model.body_pos[table_id, 0]),
        )
        camera_pose = FrontCameraRandomizer(
            front_position, front_quaternion, focus,
        ).sample(environment_seed)
        model.cam_pos[front_id] = camera_pose.position
        model.cam_quat[front_id] = camera_pose.quaternion
        set_wrist_camera_calibration(
            model, wrist_id,
            float(spec.wrist_camera_trim_pos[0]),
            float(spec.wrist_camera_trim_pos[2]),
            spec.wrist_camera_trim_pitch_deg,
            spec.wrist_camera_pos, spec.wrist_camera_quat,
        )

        light_randomizer = LightRandomizer(model)
        lighting = light_randomizer.sample(environment_seed)
        light_randomizer.apply(model, lighting)
        set_gripper_fully_open(model, data, handles)
        for _ in range(max(1, int(round(_SETTLE_TIME_S / model.opt.timestep)))):
            mujoco.mj_step(model, data)

        self.model, self.data, self.handles = model, data, handles
        self.phase_classifier = PhaseClassifier(model, handles)
        self.evaluator = create_task_evaluator(case.scene, case.task, model, data)
        position, rotation = ee_pose(data, handles)
        self._prepare_task_tolerance_ground_truth(
            home_rotation_vector=home_rotation_vector,
        )
        if self.config.tolerance_mode in (
            TOLERANCE_MODE_DATASET_ORACLE,
            TOLERANCE_MODE_POLICY_PREDICTED,
        ):
            self._rotational_tolerance = RotationalToleranceState()
        self.target = TargetPose(position.copy(), rotation.copy())
        self._instantaneous_rotation_target = rotation.copy()
        controller_handles = trajectory_controller_handles(
            handles, case.scene,
        )
        self.ik = RangedIK(
            model, controller_handles,
            OptimizerSettings(max_iterations=24, max_time_s=float("inf")),
            ObjectiveSettings.reference_defaults(),
        )
        self.block_ik = BlockSQPIK(
            model,
            handles,
            BlockSQPSettings(
                horizon=case.replan_steps,
                sqp=SQPSettings(
                    max_iterations=3,
                    max_time_s=0.095,
                    max_qp_iterations=48,
                    step_tolerance=BLOCK_STEP_TOLERANCE_RAD,
                    position_tolerance=BLOCK_POSITION_TOLERANCE_M,
                    rotation_tolerance=BLOCK_ROTATION_TOLERANCE_RAD,
                ),
            ),
            ObjectiveSettings.reference_defaults(),
        )
        self.active_dofs = np.ones(6, dtype=bool)
        self.joint_command = data.qpos[handles.qpos_ids].copy()
        self.joint_tracker = JointReferenceTracker(
            handles.joint_lower,
            handles.joint_upper,
        )
        self.gripper_ctrl = spec.gripper_open_ctrl
        self.gripper_closed = False
        self.gripper_speed = abs(spec.gripper_open_ctrl - spec.gripper_closed_ctrl) / GRIPPER_TRAVEL_TIME
        self.physics_steps = max(1, int(round(TELEOP_DT / float(model.opt.timestep))))
        self.previous_rotvec = home_rotation_vector.copy()
        self.metrics = MultiRateEvaluationRecorder(model, handles, TELEOP_DT)
        self.metrics.start()

        self._main_renderer = mujoco.Renderer(
            model, height=self.config.height, width=self.config.width,
        )
        self._wrist_renderer = mujoco.Renderer(
            model, height=self.config.height, width=self.config.width,
        )
        self._main_writer = imageio_ffmpeg.write_frames(
            str(self.config.output_dir / "main_rgb.mp4"),
            (self.config.width, self.config.height), fps=10,
            codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
            quality=8, macro_block_size=1,
        )
        self._wrist_writer = imageio_ffmpeg.write_frames(
            str(self.config.output_dir / "wrist_rgb.mp4"),
            (self.config.width, self.config.height), fps=10,
            codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
            quality=8, macro_block_size=1,
        )
        self._main_writer.send(None)
        self._wrist_writer.send(None)
        self._domain_randomization = {
            "seed_routing": seed_routing_metadata,
            "scene_variant_index": fixed_variant_index,
            "active_scene_bodies": list(scene_manager.active_body_names),
            "table_offset_m": _array(table_pose.offset),
            "front_camera_local_translation_m": _array(camera_pose.local_translation),
            "front_camera_local_angles_deg": _array(camera_pose.local_angles_deg),
            "lighting_brightness": _array(lighting.brightness),
            "object_layout": _layout_json(layout),
            "reachability_guided_layout": difficult_layout,
        }
        return self._make_observation()

    def _prepare_task_tolerance_ground_truth(
        self,
        *,
        home_rotation_vector: np.ndarray,
    ) -> None:
        """Recreate the seeded preset endpoints and attach hard-coded bounds."""
        assert self.case is not None
        assert self.model is not None and self.data is not None
        assert self.handles is not None
        self._ground_truth_stage_plan = None
        self._ground_truth_tolerance_bounds = {}
        self._ground_truth_unavailable_reason = None

        dataset_task_id = self.config.dataset_task_id
        if not dataset_task_id:
            self._ground_truth_unavailable_reason = "dataset_task_id is unavailable"
            return
        try:
            for phase in (
                ManipulationPhase.PREGRASP,
                ManipulationPhase.POSTGRASP,
            ):
                self._ground_truth_tolerance_bounds[phase] = (
                    ground_truth_tolerance_bounds_rad(
                        self.config.robot_uid,
                        str(dataset_task_id),
                        phase,
                    )
                )
        except KeyError as error:
            self._ground_truth_tolerance_bounds = {}
            self._ground_truth_unavailable_reason = str(error)

        # The tolerance values do not affect preset endpoint generation. Zero
        # placeholders let target-pose telemetry remain available for tasks
        # that do not have an entry in the hard-coded v2 tolerance table.
        profiles = {
            phase.key: self._ground_truth_tolerance_bounds.get(
                phase, np.zeros(6, dtype=float),
            )
            for phase in (
                ManipulationPhase.PREGRASP,
                ManipulationPhase.POSTGRASP,
            )
        }
        try:
            self._ground_truth_stage_plan = precompute_dataset_oracle_tolerance(
                self.model,
                self.data,
                self.handles,
                scene=self.case.scene,
                task=self.case.task,
                profiles_rad=profiles,
                initial_rotation_vector=home_rotation_vector,
            )
        except (RuntimeError, ValueError) as error:
            reason = f"{type(error).__name__}: {error}"
            self._ground_truth_unavailable_reason = (
                reason
                if self._ground_truth_unavailable_reason is None
                else f"{self._ground_truth_unavailable_reason}; {reason}"
            )

    def _task_tolerance_ground_truth_record(
        self,
        phase: ManipulationPhase,
    ) -> dict[str, Any] | None:
        """Return truth aligned with one Pre/Post policy frame.

        Repeated gripper cycles are retries of the same short task, not semantic
        subtask transitions. Every Pre-grasp/Post-grasp cycle therefore reuses
        the task's first oracle Pre-grasp/Post-grasp target pair.
        """
        if phase not in (
            ManipulationPhase.PREGRASP,
            ManipulationPhase.POSTGRASP,
        ):
            return None
        plan = self._ground_truth_stage_plan
        if plan is None:
            return None
        runtime_subtask_index = int(self._active_subtask_index)
        oracle_subtask_index = 0
        stage = plan.stable_stage(phase, oracle_subtask_index)

        target_rotation = rotation_matrix(
            stage.rotation.target_rotation_vector_base_rad,
        )
        target_rotation_6d = np.concatenate((
            target_rotation[:, 0], target_rotation[:, 1],
        ))
        bounds = self._ground_truth_tolerance_bounds.get(phase)
        return {
            "phase": phase.key,
            "subtask_index": runtime_subtask_index,
            "oracle_subtask_index": oracle_subtask_index,
            "stage_target_pose": {
                "position_m": _array(stage.target_position_m),
                "rotation_6d": _array(target_rotation_6d),
                "rotation_matrix": _array(target_rotation),
                "rotation_vector_base_rad": _array(
                    stage.rotation.target_rotation_vector_base_rad,
                ),
            },
            "rotation_tolerance_rad": (
                None if bounds is None else _array(bounds)
            ),
            "sources": {
                "stage_target_pose": "seeded_preset_demonstration_endpoint",
                "rotation_tolerance": (
                    None
                    if bounds is None
                    else "hard_coded_v1_tolerance_summary_v2"
                ),
            },
        }

    def _filter_policy_prediction(
        self,
        phase: ManipulationPhase,
        policy_step: PolicyStep,
    ) -> FilteredStagePrediction | None:
        """Convert and filter joint19 output only during Pre/Post stages."""
        self._filtered_prediction = None
        if not policy_step.has_predicted_tolerance:
            return None
        if phase not in (ManipulationPhase.PREGRASP, ManipulationPhase.POSTGRASP):
            return None
        assert policy_step.stage_target_rotation_6d is not None
        assert policy_step.rotation_tolerance_rad is not None
        self._filtered_prediction = self._prediction_filter.update(
            phase,
            self._active_subtask_index,
            policy_step.stage_target_rotation_6d,
            policy_step.rotation_tolerance_rad,
        )
        return self._filtered_prediction

    def _activate_tolerance_phase(
        self,
        phase: ManipulationPhase,
        filtered_prediction: FilteredStagePrediction | None,
        *,
        semantic_changed: bool = False,
    ) -> None:
        """Mirror the four-stage state transition used by interactive main."""
        state = self._rotational_tolerance
        if state is None:
            return
        previous_ranged_axes = state.ranged.copy()
        if self.config.tolerance_mode in (
            TOLERANCE_MODE_POLICY_PREDICTED,
            TOLERANCE_MODE_DATASET_ORACLE,
        ):
            if (
                self.config.tolerance_mode == TOLERANCE_MODE_POLICY_PREDICTED
                and filtered_prediction is None
                and phase in (
                    ManipulationPhase.PREGRASP,
                    ManipulationPhase.POSTGRASP,
                )
            ):
                raise RuntimeError(
                    "tolerance modes require stage_target_pose and "
                    "rotation_tolerance from OpenPI; start "
                    "the server with --policy.config=pi05_franka_mujoco_joint19"
                )
            previous_stage = state.active_stage
            stage = int(phase)
            if phase in (ManipulationPhase.GRASP, ManipulationPhase.RELEASE):
                state.active_stage = stage
                state.ranged[:] = False
            else:
                if self.config.tolerance_mode == TOLERANCE_MODE_DATASET_ORACLE:
                    ground_truth = self._task_tolerance_ground_truth_record(phase)
                    if (
                        ground_truth is None
                        or ground_truth["rotation_tolerance_rad"] is None
                    ):
                        reason = self._ground_truth_unavailable_reason or (
                            "no ground-truth stage is available for the active subtask"
                        )
                        raise RuntimeError(
                            "dataset-oracle tolerance requires a ground-truth "
                            f"stage target and tolerance: {reason}"
                        )
                    target_rotation = np.asarray(
                        ground_truth["stage_target_pose"]["rotation_matrix"],
                        dtype=float,
                    )
                    bounds = np.asarray(
                        ground_truth["rotation_tolerance_rad"], dtype=float,
                    )
                else:
                    assert filtered_prediction is not None
                    target_rotation = filtered_prediction.target_rotation
                    bounds = filtered_prediction.tolerance_bounds_rad
                tolerance_frame = box_tolerance_frame(target_rotation)
                state.configure_stage(
                    stage,
                    target_rotation,
                    tolerance_frame,
                    np.maximum(bounds[0::2], bounds[1::2]),
                    preserve_postgrasp_bias=True,
                    negative_limits=bounds[0::2],
                    positive_limits=bounds[1::2],
                )
                state.ranged = (
                    (bounds[0::2] > 0.0) | (bounds[1::2] > 0.0)
                )
            if phase is not self._active_phase or semantic_changed:
                self.target.rotation = stage_handoff_target(
                    self.target.rotation,
                    self._instantaneous_rotation_target,
                    previous_ranged_axes,
                    stage_changed=True,
                )
                self._instantaneous_rotation_target = (
                    self.target.rotation.copy()
                )
                state.handle_phase_transition(
                    previous_stage,
                    state.active_stage,
                    self._instantaneous_rotation_target,
                    self.target.rotation,
                )
            self._active_phase = phase
            return
        raise AssertionError("Unexpected tolerance mode")

    def _tolerance_frame_record(
        self,
        phase: ManipulationPhase,
        measured_rotation: np.ndarray,
        release_rotation_vector: np.ndarray,
    ) -> dict[str, Any]:
        if self._rotational_tolerance is None:
            return {
                "mode": TOLERANCE_MODE_OFF,
                "ranged_axes": [False, False, False],
            }
        state = self._rotational_tolerance
        return {
            "mode": self.config.tolerance_mode,
            "parameter_source": (
                "joint19_ema"
                if self.config.tolerance_mode
                == TOLERANCE_MODE_POLICY_PREDICTED
                else "hard_coded_v1_tolerance_summary_v2"
            ),
            "active_stage": state.active_stage,
            "phase": phase.key,
            "ranged_axes": state.ranged.tolist(),
            "stage_target_rotation_matrix": state.target.tolist(),
            "tolerance_frame_rotation_matrix": state.frame.tolist(),
            "rotation_tolerance_rad": np.column_stack((
                state.negative_limits, state.positive_limits,
            )).reshape(6).tolist(),
            "actual_task_error_rad": state.actual_tolerance(
                measured_rotation,
            ).tolist(),
            "boundary_error_rad": state.boundary_tolerance(
                measured_rotation,
            ).tolist(),
            "controller_target_error_rad": state.target_error(
                measured_rotation, self._instantaneous_rotation_target,
            ).tolist(),
            "nominal_task_error_rad": state.actual_tolerance(
                measured_rotation, self.target.rotation,
            ).tolist(),
            "counterfactual_release_rad":
                np.asarray(release_rotation_vector, dtype=float).tolist(),
            "intent_preference": state.intent_preference.tolist(),
            "postgrasp_error_bias_rad": state.postgrasp_error_bias.tolist(),
        }

    def _make_observation(self) -> dict[str, Any]:
        assert self.data is not None and self.case is not None
        assert self._main_renderer is not None and self._wrist_renderer is not None
        position, rotation = ee_pose(self.data, self.handles)
        rotvec = continuous_rotation_vector(rotation, self.previous_rotvec)
        self.previous_rotvec = rotvec
        fingers = self.phase_classifier.finger_positions(self.data)
        main_rgb = _render(self._main_renderer, self.data, "front_view")
        wrist_rgb = _render(self._wrist_renderer, self.data, "wrist_camera")
        self._cached_raw = {
            "position": position,
            "rotation": rotation,
            "rotation_vector": rotvec,
            "fingers": fingers,
            "main_rgb": main_rgb,
            "wrist_rgb": wrist_rgb,
        }
        self._cached_observation = franka_mujoco_observation(
            position, rotvec, fingers, main_rgb, wrist_rgb, self.case.instruction,
        )
        return self._cached_observation

    def record_policy_latency(self, latency_ms: float) -> None:
        self._policy_latencies_ms.append(float(latency_ms))

    def mark_timeout(self) -> None:
        self._timed_out = True

    def set_action_block(
        self, actions: tuple[PolicyStep, ...],
    ) -> None:
        """Expose one policy chunk to BlockSQP without changing execution."""
        self._action_block = tuple(actions)
        self._block_joint_plan = None
        self._block_plan_index = 0
        self._block_diagnostics = None

    def step(self, action: PolicyStep | np.ndarray) -> tuple[dict[str, Any], bool]:
        if self._cached_observation is None or self._cached_raw is None:
            raise RuntimeError("Benchmark environment has not been reset")
        if self._final_result is not None:
            raise RuntimeError("Benchmark episode is already finalized")
        policy_step = action if isinstance(action, PolicyStep) else PolicyStep(
            np.asarray(action, dtype=float),
        )
        action = np.asarray(policy_step.action, dtype=float)
        if action.shape != (7,) or not np.all(np.isfinite(action)):
            self._override_reason = "invalid_action"
            return self._cached_observation, True

        assert self.model is not None and self.data is not None
        raw = self._cached_raw
        frame_index = len(self._frames)
        evaluation_start_position = self.target.position.copy()
        evaluation_start_rotation = self.target.rotation.copy()
        next_gripper_closed = bool(action[6] >= 0.0)
        phase_observation = self.phase_classifier.update_from_data(
            self.data, next_gripper_closed,
        )
        if phase_observation.subtask_changed:
            self._active_subtask_index = phase_observation.subtask_index
        phase = phase_observation.phase
        measured_rotation = np.asarray(raw["rotation"], dtype=float)
        filtered_prediction = self._filter_policy_prediction(
            phase, policy_step,
        )
        self._activate_tolerance_phase(
            phase,
            filtered_prediction,
            semantic_changed=phase_observation.subtask_changed,
        )
        previous_optimized_rotation = self.target.rotation.copy()
        if self._rotational_tolerance is None:
            self.target.position, self.target.rotation = advance_reference_pose(
                self.target.position, self.target.rotation, action,
            )
            tolerance_rotation = None
            self.active_dofs[:] = True
        else:
            state = self._rotational_tolerance
            if (
                self.config.orientation_reference_mode
                == ORIENTATION_REFERENCE_SHADOW
            ):
                state.update_intent(action[3:6], TELEOP_DT)
                self.target.position = self.target.position + action[:3]
                (
                    self.target.rotation,
                    self._shadow_diagnostics,
                ) = advance_shadow_orientation_reference(
                    state,
                    self._zero_tolerance_shadow,
                    previous_optimized_rotation,
                    action[3:6],
                    semantic_key=_orientation_semantic_key(
                        phase, self._active_subtask_index, state,
                    ),
                )
            else:
                self.target.position, self.target.rotation = advance_reference_pose(
                    self.target.position,
                    self.target.rotation,
                    action,
                    tolerance=state,
                    dt=TELEOP_DT,
                )
                # Passive shadow telemetry makes the unchanged baseline
                # directly comparable without altering its controller target.
                _, self._shadow_diagnostics = (
                    advance_shadow_orientation_reference(
                        state,
                        self._zero_tolerance_shadow,
                        previous_optimized_rotation,
                        action[3:6],
                        semantic_key=_orientation_semantic_key(
                            phase, self._active_subtask_index, state,
                        ),
                    )
                )
            self.active_dofs[:3] = True
            self.active_dofs[3:] = ~state.ranged
            tolerance_rotation = state.frame
            rotation_tasks = []
            for axis in range(3):
                axis_task = state.task(
                    axis,
                    self.target.rotation,
                    self.target.rotation,
                    self.target.rotation,
                )
                rotation_tasks.append(axis_task)
                self.ik.set_axis_task(axis + 3, axis_task)
                self.block_ik.set_axis_task(axis + 3, axis_task)
        self.gripper_closed = next_gripper_closed
        nominal_target_position = self.target.position.copy()
        nominal_target_rotation = self.target.rotation.copy()
        if self.config.controller_mode == "block_sqp":
            if (
                (
                    self._rotational_tolerance is None
                    or self.config.orientation_reference_mode
                    != ORIENTATION_REFERENCE_SHADOW
                )
                and
                self._block_joint_plan is not None
                and self._block_plan_index
                < len(self._block_joint_plan)
            ):
                joint_target = self._block_joint_plan[
                    self._block_plan_index
                ].copy()
                self._block_plan_index += 1
                assert self._block_diagnostics is not None
                diagnostics = replace(
                    self._block_diagnostics,
                    status=(
                        "executing cached chunk plan "
                        f"{self._block_plan_index}/"
                        f"{len(self._block_joint_plan)}"
                    ),
                    execution_index=self._block_plan_index,
                    plan_length=len(self._block_joint_plan),
                    solved_this_cycle=False,
                )
            else:
                pending = (
                    self._action_block
                    if self._action_block
                    else (policy_step,)
                )
                block_targets = [
                    TargetPose(
                        nominal_target_position.copy(),
                        nominal_target_rotation.copy(),
                    ),
                ]
                block_active = [self.active_dofs.copy()]
                block_frames = [
                    None if tolerance_rotation is None
                    else tolerance_rotation.copy()
                ]
                future_position = nominal_target_position.copy()
                future_rotation = nominal_target_rotation.copy()
                current_ranged = (
                    np.zeros(3, dtype=bool)
                    if self._rotational_tolerance is None
                    else self._rotational_tolerance.ranged.copy()
                )
                crossed_gripper_boundary = False
                for future_step in pending[1:]:
                    future_action = np.asarray(
                        future_step.action, dtype=float,
                    )
                    if (
                        bool(future_action[6] >= 0.0)
                        != next_gripper_closed
                    ):
                        crossed_gripper_boundary = True
                    future_ranged = (
                        np.zeros(3, dtype=bool)
                        if crossed_gripper_boundary
                        else current_ranged
                    )
                    future_frame = tolerance_rotation
                    # Future chunk rows are not allowed to advance the live
                    # stage EMA. Until a row is actually executed, BlockSQP
                    # plans it with the current filtered stage parameters.
                    future_position, future_rotation = advance_reference_pose(
                        future_position,
                        future_rotation,
                        future_action,
                    )
                    future_active = np.ones(6, dtype=bool)
                    future_active[3:] = ~future_ranged
                    block_targets.append(TargetPose(
                        future_position.copy(), future_rotation.copy(),
                    ))
                    block_active.append(future_active)
                    block_frames.append(
                        None if future_frame is None
                        else future_frame.copy()
                    )
                plan, diagnostics = self.block_ik.solve_block(
                    self.data,
                    tuple(block_targets),
                    tuple(block_active),
                    tuple(block_frames),
                )
                self._block_joint_plan = plan.copy()
                self._block_plan_index = 1
                diagnostics = replace(
                    diagnostics,
                    execution_index=1,
                    plan_length=len(plan),
                    solved_this_cycle=True,
                )
                self._block_diagnostics = diagnostics
                joint_target = plan[0]
        else:
            joint_target, diagnostics = self.ik.solve(
                self.data,
                self.target,
                self.active_dofs,
                tolerance_rotation,
            )
        optimized_pose = self.block_ik.kinematics.evaluate(
            joint_target,
            include_manipulability=False,
            include_link_points=False,
        )
        if (
            self._rotational_tolerance is not None
            and np.any(self._rotational_tolerance.ranged)
        ):
            (
                released_target_rotation,
                release_rotation_vector,
            ) = project_rotation_cycle_target(
                self._rotational_tolerance,
                nominal_target_rotation,
                optimized_pose.rotation,
                tuple(rotation_tasks),
            )
        else:
            release_rotation_vector = np.zeros(3)
            released_target_rotation = nominal_target_rotation.copy()
        self.target.rotation = released_target_rotation.copy()
        self._instantaneous_rotation_target = (
            self.target.rotation.copy()
        )
        if self._action_block:
            self._action_block = self._action_block[1:]
        evaluation_goal_position = self.target.position.copy()
        evaluation_goal_rotation = self._instantaneous_rotation_target.copy()
        evaluation_commanded = bool(np.linalg.norm(action[:6]) > 1e-12)
        # The next action is integrated from this projected expectation. FK
        # position error and every non-tolerance rotation residual are absent.

        self._main_writer.send(raw["main_rgb"])
        self._wrist_writer.send(raw["wrist_rgb"])
        self._frames.append({
            "index": frame_index,
            "time_s": frame_index * TELEOP_DT,
            "video_frame_index": frame_index,
            "joint_state": {
                "position_rad": _array(dataset_joint_state(
                    self.data.qpos[self.handles.qpos_ids], self.handles.spec,
                )),
                "velocity_rad_s": _array(dataset_joint_state(
                    self.data.qvel[self.handles.dof_ids], self.handles.spec,
                )),
            },
            "ee_state": {
                "position_m": _array(raw["position"]),
                "rotation_vector_base_rad": _array(raw["rotation_vector"]),
            },
            "gripper_state": {
                "finger_positions_m": _array(raw["fingers"]),
                "aperture_m": float(np.sum(raw["fingers"])),
            },
            "action": _array(action),
            "policy_task_tolerance_prediction": (
                None if not policy_step.has_predicted_tolerance else {
                    "stage_target_rotation_6d_raw": _array(
                        policy_step.stage_target_rotation_6d,
                    ),
                    "stage_target_rotation_matrix_raw": _array(
                        rotation_matrix(
                            policy_step.stage_target_rotation_vector_base_rad,
                        ),
                    ),
                    "stage_target_rotation_vector_base_rad": _array(
                        policy_step.stage_target_rotation_vector_base_rad,
                    ),
                    "rotation_tolerance_rad_raw": _array(
                        policy_step.rotation_tolerance_rad,
                    ),
                    "rotation_tolerance_rad_clipped": (
                        None
                        if filtered_prediction is None
                        else _array(
                            filtered_prediction.clipped_tolerance_bounds_rad,
                        )
                    ),
                    "ema": (
                        None
                        if filtered_prediction is None
                        else {
                            "new_weight": 0.25,
                            "old_weight": 0.75,
                            "initialized": filtered_prediction.initialized,
                            "stage_target_rotation_matrix": _array(
                                filtered_prediction.target_rotation,
                            ),
                            "stage_target_rotation_vector_base_rad": _array(
                                canonical_rotation_vector(
                                    filtered_prediction.target_rotation,
                                ),
                            ),
                            "rotation_tolerance_rad": _array(
                                filtered_prediction.tolerance_bounds_rad,
                            ),
                        }
                    ),
                }
            ),
            "task_tolerance_ground_truth": (
                self._task_tolerance_ground_truth_record(phase)
            ),
            "phase": phase.key,
            "subtask_index": int(self._active_subtask_index),
            "vla_nominal_target_pose": {
                "position_m": _array(nominal_target_position),
                "rotation_vector_base_rad": _array(
                    continuous_rotation_vector(
                        nominal_target_rotation, raw["rotation_vector"],
                    )
                ),
            },
            "controller_target_pose": {
                "position_m": _array(nominal_target_position),
                "rotation_vector_base_rad": _array(
                    continuous_rotation_vector(
                        released_target_rotation, raw["rotation_vector"],
                    )
                ),
            },
            "optimizer": {
                "iterations": int(diagnostics.iterations),
                "cost": float(diagnostics.cost),
                "elapsed_ms": float(diagnostics.elapsed_ms),
                "manipulability": float(diagnostics.manipulability or 0.0),
                "status": str(getattr(diagnostics, "status", "")),
                "requested_horizon": int(
                    getattr(diagnostics, "requested_horizon", 1),
                ),
                "feasible_horizon": int(
                    getattr(diagnostics, "feasible_horizon", 1),
                ),
                "block_feasible": bool(
                    getattr(diagnostics, "block_feasible", True),
                ),
                "solved_this_cycle": bool(
                    getattr(diagnostics, "solved_this_cycle", True),
                ),
                "execution_index": int(
                    getattr(diagnostics, "execution_index", 1),
                ),
                "plan_length": int(
                    getattr(diagnostics, "plan_length", 1),
                ),
            },
            "tolerance": self._tolerance_frame_record(
                phase, measured_rotation, release_rotation_vector,
            ),
            "orientation_reference": {
                "mode": self.config.orientation_reference_mode,
                "shadow_anchor_reset": (
                    False
                    if self._shadow_diagnostics is None
                    else self._shadow_diagnostics.anchor_reset
                ),
                "raw_historical_bias_tolerance_frame_rad": (
                    [0.0, 0.0, 0.0]
                    if self._shadow_diagnostics is None
                    else self._shadow_diagnostics
                    .raw_bias_tolerance_frame.tolist()
                ),
                "kept_historical_bias_tolerance_frame_rad": (
                    [0.0, 0.0, 0.0]
                    if self._shadow_diagnostics is None
                    else self._shadow_diagnostics
                    .kept_bias_tolerance_frame.tolist()
                ),
                "non_tolerance_residual_rad": (
                    0.0
                    if self._shadow_diagnostics is None
                    else self._shadow_diagnostics
                    .non_tolerance_residual_rad
                ),
                "applied_non_tolerance_residual_rad": (
                    0.0
                    if (
                        self._shadow_diagnostics is None
                        or self._rotational_tolerance is None
                        or not np.any(~self._rotational_tolerance.ranged)
                    )
                    else float(np.max(np.abs(
                        (
                            self._shadow_diagnostics
                            .raw_bias_tolerance_frame
                            if self.config.orientation_reference_mode
                            == ORIENTATION_REFERENCE_BASELINE
                            else self._shadow_diagnostics
                            .corrected_bias_tolerance_frame
                        )[~self._rotational_tolerance.ranged]
                    )))
                ),
            },
        })

        interpolation_start = self.joint_command.copy()
        self.metrics.begin_control_interval(
            evaluation_start_position,
            evaluation_start_rotation,
            evaluation_goal_position,
            evaluation_goal_rotation,
            joint_target,
        )
        for physics_index in range(self.physics_steps):
            alpha = (physics_index + 1) / self.physics_steps
            self.joint_command = (
                (1.0 - alpha) * interpolation_start + alpha * joint_target
            )
            actuator_command, _ = self.joint_tracker.update(
                self.joint_command,
                self.data.qpos[self.handles.qpos_ids],
                float(self.model.opt.timestep),
                self.data.qvel[self.handles.dof_ids],
            )
            self.data.ctrl[self.handles.actuator_ids] = actuator_command
            spec = self.handles.spec
            gripper_goal = (
                spec.gripper_closed_ctrl if self.gripper_closed
                else spec.gripper_open_ctrl
            )
            maximum_step = self.gripper_speed * float(self.model.opt.timestep)
            self.gripper_ctrl += float(np.clip(
                gripper_goal - self.gripper_ctrl, -maximum_step, maximum_step,
            ))
            self.data.ctrl[self.handles.gripper_id] = self.gripper_ctrl
            mujoco.mj_step(self.model, self.data)
            self.metrics.sample_physics(
                self.data,
                alpha,
                commanded=evaluation_commanded,
            )
            self.evaluator.observe_contacts(
                self.data, frame_index,
                frame_index * TELEOP_DT
                + (physics_index + 1) * float(self.model.opt.timestep),
            )

        self.evaluator.observe_frame(
            self.data, self.gripper_closed,
            frame_index, (frame_index + 1) * TELEOP_DT,
        )
        # Task evaluators own both stable success semantics and the existing
        # early-failure policy (for example prohibited robot collisions).
        # Stop as soon as either terminal condition becomes true so a VLA is
        # not asked for actions after the task has already finished.
        terminated = bool(
            self.config.terminate_on_evaluation
            and (self.evaluator.success or self.evaluator.should_abort)
        )
        if terminated:
            return self._cached_observation, True
        return self._make_observation(), False

    def result(self) -> BenchmarkEpisodeResult:
        if self._final_result is not None:
            return self._final_result
        if self.case is None:
            raise RuntimeError("Benchmark environment has not been reset")
        evaluation = self.evaluator.result(True, self._timed_out)
        if self._override_reason is not None:
            evaluation = {
                **evaluation,
                "success": False,
                "termination_reason": self._override_reason,
            }
        collision = evaluation.get("collision")
        latencies = np.asarray(self._policy_latencies_ms, dtype=float)
        mean_latency = float(np.mean(latencies)) if latencies.size else 0.0
        p95_latency = float(np.percentile(latencies, 95)) if latencies.size else 0.0
        self._final_result = BenchmarkEpisodeResult(
            scene=self.case.scene,
            task=self.case.task,
            seed=self.case.seed,
            success=bool(evaluation["success"]),
            termination_reason=str(evaluation["termination_reason"]),
            collision_count=int(collision is not None),
            elapsed_s=len(self._frames) * TELEOP_DT,
            frames=len(self._frames),
            trajectory=self.metrics.summary.actual_1khz,
            instruction=self.case.instruction,
            policy_calls=len(self._policy_latencies_ms),
            mean_policy_latency_ms=mean_latency,
            p95_policy_latency_ms=p95_latency,
        )
        self._close_media()
        payload = {
            "episode": {
                "scene": self.case.scene,
                "robot": {
                    "uid": self.handles.spec.uid,
                    "name": self.handles.spec.label,
                    "arm_dof": self.handles.spec.arm_dof,
                },
                "task": self.case.task,
                "instruction": self.case.instruction,
                "seed": self.case.seed,
                "frequency_hz": 1.0 / TELEOP_DT,
                "evaluation": {
                    "feedback_frequency_hz":
                        1.0 / float(self.model.opt.timestep),
                    "joint_state_source": "MuJoCo qpos after each physics step",
                    "cartesian_reference":
                        "10 Hz controller target interpolated at physics rate",
                },
                "action_format": {
                    "translation": "base-frame delta XYZ in metres",
                    "rotation": "base-frame rotation-vector delta RxRyRz in radians; left-multiplied",
                    "gripper": "negative open, non-negative close",
                },
                "controller": (
                    "BlockSQP coordinated action block"
                    if self.config.controller_mode == "block_sqp"
                    else (
                        "RangedIK with all six Cartesian axes Specific"
                        if self.config.tolerance_mode == TOLERANCE_MODE_OFF
                        else (
                            "TaskTol RangedIK with policy-predicted rotation tolerance"
                            if self.config.tolerance_mode == TOLERANCE_MODE_POLICY_PREDICTED
                            else "TaskTol RangedIK with hard-coded v2 ground-truth tolerance"
                        )
                    )
                ),
                "tolerance_mode": self.config.tolerance_mode,
                "ground_truth_tolerance_source": (
                    "hard_coded_v1_tolerance_summary_v2"
                    if (
                        self.config.tolerance_mode
                        == TOLERANCE_MODE_DATASET_ORACLE
                        and self._ground_truth_tolerance_bounds
                    )
                    else None
                ),
                "task_tolerance_ground_truth": {
                    "stage_target_pose_source": (
                        "seeded_preset_demonstration_endpoint"
                        if self._ground_truth_stage_plan is not None
                        else None
                    ),
                    "rotation_tolerance_source": (
                        "hard_coded_v1_tolerance_summary_v2"
                        if self._ground_truth_tolerance_bounds
                        else None
                    ),
                    "unavailable_reason": self._ground_truth_unavailable_reason,
                },
                "domain_randomization": self._domain_randomization,
                "result": evaluation,
                "policy_timing": {
                    "calls": len(self._policy_latencies_ms),
                    "mean_ms": mean_latency,
                    "p95_ms": p95_latency,
                },
            },
            # Keep the legacy field as raw physical feedback while exposing
            # all aligned domains for new analysis consumers.
            "trajectory_metrics": self.metrics.summary.actual_1khz.as_dict(),
            "trajectory_metric_domains": self.metrics.summary.as_dict(),
            "rollout": self._frames,
        }
        (self.config.output_dir / "rollout.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        return self._final_result

    def _close_media(self) -> None:
        if self._closed:
            return
        self._closed = True
        for writer in (self._main_writer, self._wrist_writer):
            if writer is not None:
                writer.close()
        for renderer in (self._main_renderer, self._wrist_renderer):
            if renderer is not None:
                renderer.close()

    def close(self) -> None:
        self._close_media()
