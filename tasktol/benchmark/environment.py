"""Offscreen MuJoCo environment for traditional seven-dimensional VLA actions."""

from __future__ import annotations

from dataclasses import dataclass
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
    GRIPPER_CLOSED_CTRL,
    GRIPPER_OPEN_CTRL,
    GRIPPER_TRAVEL_TIME,
    TELEOP_DT,
)
from ..control.dls import TargetPose
from ..control.ranged_ik import RangedIK
from ..control.ranged_ik.objective import ObjectiveSettings
from ..control.ranged_ik.types import OptimizerSettings
from ..geometry import continuous_rotation_vector, rotation_matrix
from ..policies.base import PolicyStep
from ..policies.openpi.client import franka_mujoco_observation
from ..simulation.cameras import set_wrist_camera_calibration
from ..simulation.loader import load_scene_model
from ..simulation.randomization.camera import FrontCameraRandomizer, focus_on_world_x
from ..simulation.randomization.light import LightRandomizer
from ..simulation.randomization.objects import ObjectLayoutLimits, ObjectLayoutRandomizer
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
from ..tasks.phases import ManipulationPhase, PhaseClassifier
from ..tolerance.oracle import (
    TOLERANCE_MODE_DATASET_ORACLE,
    TOLERANCE_MODE_OFF,
    TOLERANCE_MODE_POLICY_PREDICTED,
    TOLERANCE_MODES,
    PlannedTaskTolerance,
    precompute_dataset_oracle_tolerance,
)
from ..tolerance.state import RotationalToleranceState
from .metrics import BenchmarkEpisodeResult, EvaluationRecorder
from .runner import BenchmarkCase


_INITIAL_ROTATION_VECTOR = np.array((math.pi, 0.0, 0.0))
_SETTLE_TIME_S = 1.0


def _array(value: Any) -> list[Any]:
    return np.asarray(value).tolist()


def _render(renderer: mujoco.Renderer, data: mujoco.MjData, camera: str) -> np.ndarray:
    renderer.update_scene(data, camera=camera)
    return np.ascontiguousarray(renderer.render(), dtype=np.uint8)


def _layout_json(layout: Any) -> dict[str, Any]:
    return {
        "minimum_clearance_m": float(layout.minimum_clearance_m),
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
    width: int = 640
    height: int = 480
    object_clearance_m: float = 0.05
    tolerance_mode: str = TOLERANCE_MODE_OFF
    rotation_tolerance_profiles_rad: dict[str, tuple[float, float, float]] | None = None
    environment_randomization: bool = True

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0 or self.width * 3 != self.height * 4:
            raise ValueError("Benchmark RGB images must use a positive 4:3 resolution")
        if self.width % 2 or self.height % 2:
            raise ValueError("H.264 yuv420p requires even image dimensions")
        if self.tolerance_mode not in TOLERANCE_MODES:
            raise ValueError(f"Unknown tolerance mode: {self.tolerance_mode}")
        if (
            self.tolerance_mode == TOLERANCE_MODE_DATASET_ORACLE
            and not self.rotation_tolerance_profiles_rad
        ):
            raise ValueError("dataset-oracle mode requires task tolerance profiles")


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
        self._oracle_tolerance: PlannedTaskTolerance | None = None
        self._rotational_tolerance: RotationalToleranceState | None = None
        self._active_phase: ManipulationPhase | None = None

    def reset(self, case: BenchmarkCase) -> dict[str, Any]:
        if self.case is not None:
            raise RuntimeError("Create one benchmark environment per episode")
        self.case = case
        self.config.output_dir.mkdir(parents=True, exist_ok=False)

        model = load_scene_model(case.scene)
        handles = find_handles(model)
        configure_contact_solver(model, 0.001)
        configure_gripper(
            model, handles, DEFAULT_GRIPPER_FORCE_SCALE,
            DEFAULT_MAX_GRIPPER_FORCE, DEFAULT_FINGER_SLIDE_FRICTION,
        )
        data = mujoco.MjData(model)
        set_home(model, data, handles)
        scene_manager = SceneManager(model, loaded_scene=case.scene)
        scene_manager.activate(data, case.scene)

        table_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
        front_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
        wrist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_camera")
        if min(table_id, front_id, wrist_id) < 0:
            raise RuntimeError("Benchmark scene is missing table or RGB cameras")

        seed_routing = RandomizationSeedRouting(
            case.seed, self.config.environment_randomization,
        )
        table_pose = TableRandomizer(model.body_pos[table_id]).sample(
            seed_routing.environment_seed,
        )
        model.body_pos[table_id] = table_pose.position
        scene_manager.set_workspace_offset(data, table_pose.offset)
        layout = ObjectLayoutRandomizer(
            model, scene_manager,
            limits=ObjectLayoutLimits(minimum_clearance_m=self.config.object_clearance_m),
        ).apply(data, seed_routing.object_layout_seed)

        front_position = model.cam_pos[front_id].copy()
        front_quaternion = model.cam_quat[front_id].copy()
        focus = focus_on_world_x(
            front_position, front_quaternion, float(model.body_pos[table_id, 0]),
        )
        camera_pose = FrontCameraRandomizer(
            front_position, front_quaternion, focus,
        ).sample(seed_routing.environment_seed)
        model.cam_pos[front_id] = camera_pose.position
        model.cam_quat[front_id] = camera_pose.quaternion
        set_wrist_camera_calibration(model, wrist_id, 0.0, 0.004, 0.0)

        light_randomizer = LightRandomizer(model)
        lighting = light_randomizer.sample(seed_routing.environment_seed)
        light_randomizer.apply(model, lighting)
        set_gripper_fully_open(model, data, handles)
        for _ in range(max(1, int(round(_SETTLE_TIME_S / model.opt.timestep)))):
            mujoco.mj_step(model, data)

        self.model, self.data, self.handles = model, data, handles
        self.phase_classifier = PhaseClassifier(model)
        self.evaluator = create_task_evaluator(case.scene, case.task, model, data)
        position, rotation = ee_pose(data, handles)
        if self.config.tolerance_mode == TOLERANCE_MODE_DATASET_ORACLE:
            assert self.config.rotation_tolerance_profiles_rad is not None
            self._oracle_tolerance = precompute_dataset_oracle_tolerance(
                model, data, handles,
                scene=case.scene,
                task=case.task,
                seed=seed_routing.task_planning_seed,
                profiles_rad=self.config.rotation_tolerance_profiles_rad,
            )
            self._rotational_tolerance = RotationalToleranceState()
            self._configure_stable_tolerance(ManipulationPhase.PREGRASP)
        elif self.config.tolerance_mode == TOLERANCE_MODE_POLICY_PREDICTED:
            self._rotational_tolerance = RotationalToleranceState()
        self.target = TargetPose(position.copy(), rotation.copy())
        self.ik = RangedIK(
            model, handles,
            OptimizerSettings(max_iterations=24, max_time_s=float("inf")),
            ObjectiveSettings.reference_defaults(),
        )
        self.active_dofs = np.ones(6, dtype=bool)
        self.joint_command = data.qpos[handles.qpos_ids].copy()
        self.gripper_ctrl = GRIPPER_OPEN_CTRL
        self.gripper_closed = False
        self.gripper_speed = abs(GRIPPER_OPEN_CTRL - GRIPPER_CLOSED_CTRL) / GRIPPER_TRAVEL_TIME
        self.physics_steps = max(1, int(round(TELEOP_DT / float(model.opt.timestep))))
        self.previous_rotvec = _INITIAL_ROTATION_VECTOR.copy()
        self.metrics = EvaluationRecorder()
        self.metrics.toggle()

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
            "seed_routing": seed_routing.as_dict(),
            "table_offset_m": _array(table_pose.offset),
            "front_camera_local_translation_m": _array(camera_pose.local_translation),
            "front_camera_local_angles_deg": _array(camera_pose.local_angles_deg),
            "lighting_brightness": _array(lighting.brightness),
            "object_layout": _layout_json(layout),
        }
        return self._make_observation()

    def _configure_stable_tolerance(self, phase: ManipulationPhase) -> None:
        assert self._oracle_tolerance is not None
        assert self._rotational_tolerance is not None
        planned = self._oracle_tolerance.stable_stage(phase).rotation
        stage = int(phase)
        self._rotational_tolerance.configure_stage(
            stage,
            rotation_matrix(planned.target_rotation_vector_base_rad),
            rotation_matrix(planned.tolerance_frame_rotation_vector_base_rad),
            planned.symmetric_limits_rad,
        )

    def _activate_tolerance_phase(
        self,
        phase: ManipulationPhase,
        measured_rotation: np.ndarray,
        policy_step: PolicyStep,
    ) -> None:
        """Mirror the four-stage state transition used by interactive main."""
        state = self._rotational_tolerance
        if state is None:
            return
        if self.config.tolerance_mode == TOLERANCE_MODE_POLICY_PREDICTED:
            if not policy_step.has_predicted_tolerance:
                raise RuntimeError(
                    "policy-predicted tolerance mode requires stage_target_pose, "
                    "tolerance_frame and rotation_tolerance from OpenPI; start "
                    "the server with --policy.config=pi05_franka_mujoco_joint16"
                )
            previous_stage = state.active_stage
            stage = int(phase)
            if phase in (ManipulationPhase.GRASP, ManipulationPhase.RELEASE):
                state.active_stage = stage
                state.ranged[:] = False
            else:
                state.configure_stage(
                    stage,
                    rotation_matrix(
                        policy_step.stage_target_rotation_vector_base_rad,
                    ),
                    rotation_matrix(
                        policy_step.tolerance_frame_rotation_vector_base_rad,
                    ),
                    policy_step.rotation_tolerance_rad,
                    preserve_postgrasp_bias=True,
                )
                state.ranged = policy_step.rotation_tolerance_rad > 0.0
            if phase is not self._active_phase:
                state.handle_phase_transition(
                    previous_stage, state.active_stage, measured_rotation,
                )
            self._active_phase = phase
            return
        if phase is self._active_phase:
            return
        previous_stage = state.active_stage
        if phase in (ManipulationPhase.GRASP, ManipulationPhase.RELEASE):
            state.active_stage = int(phase)
            state.ranged[:] = False
        else:
            self._configure_stable_tolerance(phase)
            planned = self._oracle_tolerance.stable_stage(phase).rotation
            state.ranged = planned.ranged_axes.copy()
        state.handle_phase_transition(previous_stage, state.active_stage, measured_rotation)
        self._active_phase = phase

    def _tolerance_frame_record(
        self,
        phase: ManipulationPhase,
        measured_rotation: np.ndarray,
    ) -> dict[str, Any]:
        if self._rotational_tolerance is None:
            return {
                "mode": TOLERANCE_MODE_OFF,
                "ranged_axes": [False, False, False],
            }
        state = self._rotational_tolerance
        return {
            "mode": self.config.tolerance_mode,
            "active_stage": state.active_stage,
            "phase": phase.key,
            "ranged_axes": state.ranged.tolist(),
            "rotation_tolerance_rad": state.limits.tolist(),
            "actual_task_error_rad": state.actual_tolerance(measured_rotation).tolist(),
            "boundary_error_rad": state.boundary_tolerance(measured_rotation).tolist(),
            "intent_preference": state.intent_preference.tolist(),
            "postgrasp_error_bias_rad": state.postgrasp_error_bias.tolist(),
        }

    def _make_observation(self) -> dict[str, Any]:
        assert self.data is not None and self.case is not None
        assert self._main_renderer is not None and self._wrist_renderer is not None
        position, rotation = ee_pose(self.data, self.handles)
        rotvec = continuous_rotation_vector(rotation, self.previous_rotvec)
        self.previous_rotvec = rotvec
        fingers = self.data.qpos[self.phase_classifier.qpos_ids].copy()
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
        next_gripper_closed = bool(action[6] >= 0.0)
        phase = self.phase_classifier.update_from_data(
            self.data, next_gripper_closed,
        ).phase
        measured_rotation = np.asarray(raw["rotation"], dtype=float)
        self._activate_tolerance_phase(phase, measured_rotation, policy_step)
        self.target.position = self.target.position + action[:3]
        if self._rotational_tolerance is None:
            self.target.rotation = self.target.rotation @ rotation_matrix(action[3:6])
            tolerance_rotation = None
            self.active_dofs[:] = True
        else:
            state = self._rotational_tolerance
            state.update_intent(
                action[3:6], self.target.rotation, False, TELEOP_DT,
            )
            self.target.rotation = state.apply_increment(
                self.target.rotation, action[3:6], False,
            )
            self.active_dofs[:3] = True
            self.active_dofs[3:] = ~state.ranged
            tolerance_rotation = state.frame
            for axis in range(3):
                self.ik.set_axis_task(axis + 3, state.task(axis, measured_rotation))
        self.gripper_closed = next_gripper_closed
        nominal_target_position = self.target.position.copy()
        nominal_target_rotation = self.target.rotation.copy()
        joint_target, diagnostics = self.ik.solve(
            self.data, self.target, self.active_dofs, tolerance_rotation,
        )
        # Match main.py's receding-horizon semantics in both benchmark arms:
        # the next policy increment starts from the complete pose selected by
        # this solve. Tolerance release is therefore the only method change.
        optimized_pose = self.ik.kinematics.evaluate(
            joint_target,
            include_manipulability=False,
            include_link_points=False,
        )
        self.target.position = optimized_pose.position.copy()
        self.target.rotation = optimized_pose.rotation.copy()

        self._main_writer.send(raw["main_rgb"])
        self._wrist_writer.send(raw["wrist_rgb"])
        self._frames.append({
            "index": frame_index,
            "time_s": frame_index * TELEOP_DT,
            "video_frame_index": frame_index,
            "joint_state": {
                "position_rad": _array(self.data.qpos[self.handles.qpos_ids]),
                "velocity_rad_s": _array(self.data.qvel[self.handles.dof_ids]),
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
                    "stage_target_rotation_vector_base_rad": _array(
                        policy_step.stage_target_rotation_vector_base_rad,
                    ),
                    "tolerance_frame_rotation_vector_base_rad": _array(
                        policy_step.tolerance_frame_rotation_vector_base_rad,
                    ),
                    "rotation_tolerance_rad": _array(
                        policy_step.rotation_tolerance_rad,
                    ),
                }
            ),
            "phase": phase.key,
            "vla_nominal_target_pose": {
                "position_m": _array(nominal_target_position),
                "rotation_vector_base_rad": _array(
                    continuous_rotation_vector(
                        nominal_target_rotation, raw["rotation_vector"],
                    )
                ),
            },
            "controller_target_pose": {
                "position_m": _array(self.target.position),
                "rotation_vector_base_rad": _array(
                    continuous_rotation_vector(
                        self.target.rotation, raw["rotation_vector"],
                    )
                ),
            },
            "optimizer": {
                "iterations": int(diagnostics.iterations),
                "cost": float(diagnostics.cost),
                "elapsed_ms": float(diagnostics.elapsed_ms),
                "manipulability": float(diagnostics.manipulability or 0.0),
            },
            "tolerance": self._tolerance_frame_record(phase, measured_rotation),
        })

        interpolation_start = self.joint_command.copy()
        for physics_index in range(self.physics_steps):
            alpha = (physics_index + 1) / self.physics_steps
            self.joint_command = (
                (1.0 - alpha) * interpolation_start + alpha * joint_target
            )
            self.data.ctrl[self.handles.actuator_ids] = self.joint_command
            gripper_goal = GRIPPER_CLOSED_CTRL if self.gripper_closed else GRIPPER_OPEN_CTRL
            maximum_step = self.gripper_speed * float(self.model.opt.timestep)
            self.gripper_ctrl += float(np.clip(
                gripper_goal - self.gripper_ctrl, -maximum_step, maximum_step,
            ))
            self.data.ctrl[self.handles.gripper_id] = self.gripper_ctrl
            mujoco.mj_step(self.model, self.data)
            self.evaluator.observe_contacts(
                self.data, frame_index,
                frame_index * TELEOP_DT
                + (physics_index + 1) * float(self.model.opt.timestep),
            )

        self.evaluator.observe_frame(
            self.data, self.gripper_closed,
            frame_index, (frame_index + 1) * TELEOP_DT,
        )
        actual_position, actual_rotation = ee_pose(self.data, self.handles)
        self.metrics.sample(
            self.target.position, self.target.rotation,
            actual_position, actual_rotation,
            self.data.qpos[self.handles.qpos_ids], diagnostics.manipulability,
            TELEOP_DT,
            commanded=bool(np.linalg.norm(action[:6]) > 1e-12),
        )
        terminated = bool(self.evaluator.should_abort or self.evaluator.success)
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
            trajectory=self.metrics.summary,
            instruction=self.case.instruction,
            policy_calls=len(self._policy_latencies_ms),
            mean_policy_latency_ms=mean_latency,
            p95_policy_latency_ms=p95_latency,
        )
        self._close_media()
        payload = {
            "episode": {
                "scene": self.case.scene,
                "task": self.case.task,
                "instruction": self.case.instruction,
                "seed": self.case.seed,
                "frequency_hz": 1.0 / TELEOP_DT,
                "action_format": {
                    "translation": "base-frame delta XYZ in metres",
                    "rotation": "tool-frame rotation-vector delta RxRyRz in radians",
                    "gripper": "negative open, non-negative close",
                },
                "controller": (
                    "RangedIK with all six Cartesian axes Specific"
                    if self.config.tolerance_mode == TOLERANCE_MODE_OFF
                    else (
                        "TaskTol RangedIK with policy-predicted rotation tolerance"
                        if self.config.tolerance_mode == TOLERANCE_MODE_POLICY_PREDICTED
                        else "TaskTol RangedIK with dataset-oracle rotation tolerance"
                    )
                ),
                "tolerance_mode": self.config.tolerance_mode,
                "oracle_tolerance": (
                    None if self._oracle_tolerance is None
                    else self._oracle_tolerance.as_dict()
                ),
                "domain_randomization": self._domain_randomization,
                "result": evaluation,
                "policy_timing": {
                    "calls": len(self._policy_latencies_ms),
                    "mean_ms": mean_latency,
                    "p95_ms": p95_latency,
                },
            },
            "trajectory_metrics": self.metrics.summary.as_dict(),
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
