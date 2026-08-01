"""Headless execution of one stage-goal counterfactual trial."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any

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
from ..control.ranged_ik import RangedIK
from ..control.ranged_ik.objective import ObjectiveSettings
from ..control.ranged_ik.types import OptimizerSettings
from ..geometry import (
    rotation_error_in_frame,
    rotation_matrix,
    rotation_vector,
)
from ..simulation.loader import load_scene_model
from ..simulation.randomization.objects import (
    ObjectLayoutLimits,
    ObjectLayoutRandomizer,
)
from ..simulation.robot import (
    configure_contact_solver,
    configure_gripper,
    ee_pose,
    find_handles,
    set_gripper_fully_open,
    set_home,
)
from ..simulation.robots import get_robot_spec
from ..simulation.scenes import SceneManager
from ..tasks import create_task_evaluator, registered_tasks
from ..tasks.catalog import BLOCK_TO_PLATE_TASK, ROTATE_KNOB_TASK
from ..tasks.evaluation.press_device import PressDeviceEvaluator
from ..tasks.phases import PhaseClassifier
from ..tasks.planning.presets import (
    compile_task_actions,
    PresetTaskExecutor,
)
from ..tolerance.annotations import box_tolerance_frame
from .intervention import (
    CounterfactualPlan,
    build_counterfactual_plan,
    build_joint_counterfactual_plan,
)
from .kinematic import TrajectoryKinematicMetrics
from .video import CounterfactualVideoRecorder


_SETTLE_TIME_S = 1.0
_FINAL_EVALUATION_HOLD_FRAMES = 10
_JOINT_LIMIT_MARGIN_RAD = 1.0e-4
_STAGNATION_WINDOW_FRAMES = 15
_STAGNATION_JOINT_MOVEMENT_RAD = 1.0e-4
_STAGNATION_POSITION_ERROR_M = 0.01
_STAGNATION_ROTATION_ERROR_RAD = 0.10
_IK_FAILURE_WINDOW_FRAMES = 20
_IK_FAILURE_GRADIENT_NORM = 1.0e-3


@dataclass(frozen=True)
class CounterfactualTrialSpec:
    scene: str = "Blocks"
    task: str = BLOCK_TO_PLATE_TASK
    robot_uid: str = "panda"
    seed: int = 0
    stage: str = "pregrasp"
    axis: str = "x"
    direction: int = 1
    angle_deg: int = 1
    maximum_frames: int = 600
    object_clearance_m: float = 0.05
    target_rotation_tolerance_deg: float = 3.0
    pregrasp_rotation_vector_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    postgrasp_rotation_vector_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class CounterfactualTrialResult:
    spec: CounterfactualTrialSpec
    success: bool
    task_success: bool
    target_reached: bool
    termination_reason: str
    target_rotation_error_deg: float
    nominal_target_rotation_vector_base_rad: tuple[float, float, float]
    counterfactual_target_rotation_vector_base_rad: tuple[float, float, float]
    tolerance_frame_rotation_vector_base_rad: tuple[float, float, float]
    postgrasp_error_bias_rad: tuple[float, float, float]
    evaluation: dict[str, Any]
    hard_failure_reasons: tuple[str, ...] = ()
    trajectory_kinematics: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["spec"] = asdict(self.spec)
        return payload


class _TrajectoryRecorder:
    """Accumulate complete closed-loop kinematics at the task frame rate."""

    def __init__(self) -> None:
        self._samples = 0
        self._sums = np.zeros(6)
        self._total_movement = 0.0
        self._previous_q: np.ndarray | None = None
        self._previous_velocity: np.ndarray | None = None
        self._previous_acceleration: np.ndarray | None = None

    def sample(
        self,
        target: TargetPose,
        actual_position: np.ndarray,
        actual_rotation: np.ndarray,
        q: np.ndarray,
        manipulability: float | None,
    ) -> None:
        position_error = float(np.linalg.norm(target.position - actual_position))
        rotation_error = float(np.linalg.norm(
            rotation_vector(target.rotation.T @ actual_rotation),
        ))
        if self._previous_q is None:
            velocity = np.zeros_like(q)
            movement = 0.0
        else:
            movement = float(np.linalg.norm(q - self._previous_q))
            velocity = (q - self._previous_q) / TELEOP_DT
        acceleration = (
            np.zeros_like(q)
            if self._previous_velocity is None
            else (velocity - self._previous_velocity) / TELEOP_DT
        )
        jerk = (
            np.zeros_like(q)
            if self._previous_acceleration is None
            else (acceleration - self._previous_acceleration) / TELEOP_DT
        )
        self._previous_q = q.copy()
        self._previous_velocity = velocity.copy()
        self._previous_acceleration = acceleration.copy()
        self._samples += 1
        self._total_movement += movement
        self._sums += np.asarray((
            position_error,
            rotation_error,
            np.linalg.norm(velocity),
            np.linalg.norm(acceleration),
            np.linalg.norm(jerk),
            0.0 if manipulability is None else manipulability,
        ))

    def result(self) -> TrajectoryKinematicMetrics:
        means = (
            np.zeros(6)
            if self._samples == 0
            else self._sums / self._samples
        )
        return TrajectoryKinematicMetrics(
            self._samples,
            *(float(value) for value in means),
            float(self._total_movement),
        )


def _robot_body_ids(model: mujoco.MjModel, root_name: str) -> set[int]:
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_name)
    if root < 0:
        return set()
    bodies: set[int] = set()
    for body in range(model.nbody):
        current = body
        while current > root:
            current = int(model.body_parentid[current])
        if current == root:
            bodies.add(body)
    return bodies


def _has_robot_self_collision(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot_bodies: set[int],
) -> bool:
    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        if float(contact.dist) > 1.0e-6:
            continue
        body_a = int(model.geom_bodyid[int(contact.geom1)])
        body_b = int(model.geom_bodyid[int(contact.geom2)])
        if (
            body_a != body_b
            and body_a in robot_bodies
            and body_b in robot_bodies
        ):
            return True
    return False


def _setup_trial(
    spec: CounterfactualTrialSpec,
) -> tuple[
    mujoco.MjModel,
    mujoco.MjData,
    Any,
    CounterfactualPlan,
]:
    robot = get_robot_spec(spec.robot_uid)
    model = load_scene_model(spec.scene, spec.robot_uid)
    configure_contact_solver(model, float(model.opt.timestep))
    handles = find_handles(model, robot)
    configure_gripper(
        model,
        handles,
        DEFAULT_GRIPPER_FORCE_SCALE,
        DEFAULT_MAX_GRIPPER_FORCE,
        DEFAULT_FINGER_SLIDE_FRICTION,
    )
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    scene_manager = SceneManager(model, loaded_scene=spec.scene)
    scene_manager.activate(data, spec.scene)
    ObjectLayoutRandomizer(
        model,
        scene_manager,
        limits=ObjectLayoutLimits(
            minimum_clearance_m=spec.object_clearance_m,
        ),
    ).apply(data, spec.seed)
    set_gripper_fully_open(model, data, handles)
    for _ in range(max(1, int(round(_SETTLE_TIME_S / model.opt.timestep)))):
        mujoco.mj_step(model, data)

    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(spec.task, spec.scene, data, position, rotation)
    stage_vectors = {
        "pregrasp": np.radians(
            np.asarray(spec.pregrasp_rotation_vector_deg, dtype=float),
        ),
        "postgrasp": np.radians(
            np.asarray(spec.postgrasp_rotation_vector_deg, dtype=float),
        ),
    }
    nonzero_vectors = {
        stage: vector
        for stage, vector in stage_vectors.items()
        if np.linalg.norm(vector) > 1e-15
    }
    if nonzero_vectors:
        plan = build_joint_counterfactual_plan(
            executor.frames, nonzero_vectors,
        )
    else:
        signed_angle = math.radians(spec.direction * spec.angle_deg)
        plan = build_counterfactual_plan(
            executor.frames, spec.stage, spec.axis, signed_angle,
        )
    return model, data, handles, plan


def run_counterfactual_trial(
    spec: CounterfactualTrialSpec,
    *,
    video_path: Path | None = None,
    video_width: int = 640,
    video_height: int = 480,
    video_view: str = "combined",
) -> CounterfactualTrialResult:
    """Run one deterministic no-render counterfactual rollout."""
    if (
        spec.task not in PresetTaskExecutor.task_names(spec.scene)
        or (spec.scene, spec.task) not in registered_tasks()
    ):
        raise ValueError(
            "Counterfactual runner requires a registered preset task: "
            f"scene={spec.scene!r}, task={spec.task!r}",
        )
    if spec.direction not in (-1, 1):
        raise ValueError("Counterfactual direction must be -1 or +1")
    if not 0 <= spec.angle_deg <= 180:
        raise ValueError("Counterfactual angle must be in [0, 180] degrees")
    for vector in (
        spec.pregrasp_rotation_vector_deg,
        spec.postgrasp_rotation_vector_deg,
    ):
        array = np.asarray(vector, dtype=float)
        if array.shape != (3,) or not np.all(np.isfinite(array)):
            raise ValueError("Joint intervention vectors must contain three finite values")
        if np.any(np.abs(array) > 180.0):
            raise ValueError("Joint intervention components must be within +/-180 degrees")
    if spec.maximum_frames <= 0:
        raise ValueError("maximum_frames must be positive")

    try:
        model, data, handles, plan = _setup_trial(spec)
        robot = handles.spec
        evaluator = create_task_evaluator(spec.scene, spec.task, model, data)
        recorder = (
            CounterfactualVideoRecorder(
                model,
                video_path,
                width=video_width,
                height=video_height,
                view=video_view,
            )
            if video_path is not None
            else None
        )
        phase_classifier = PhaseClassifier(model, handles)
        ik = RangedIK(
            model,
            handles,
            OptimizerSettings(max_iterations=24, max_time_s=float("inf")),
            ObjectiveSettings.reference_defaults(),
        )
        target = TargetPose(*ee_pose(data, handles))
        actions = compile_task_actions(
            plan.frames, target.position, target.rotation,
            rotation_in_base=(spec.task == ROTATE_KNOB_TASK),
        )
        joint_command = data.qpos[handles.qpos_ids].copy()
        gripper_ctrl = robot.gripper_open_ctrl
        gripper_closed = False
        gripper_speed = abs(
            robot.gripper_open_ctrl - robot.gripper_closed_ctrl
        ) / GRIPPER_TRAVEL_TIME
        physics_steps = max(
            1, int(round(TELEOP_DT / float(model.opt.timestep))),
        )
        trajectory_recorder = _TrajectoryRecorder()
        robot_bodies = _robot_body_ids(model, robot.base_body)
        hard_failure_reasons: list[str] = []
        recent_q: list[np.ndarray] = []
        consecutive_ik_failures = 0
        active_dofs = np.ones(6, dtype=bool)
        has_closed = False
        release_complete = False
        target_errors_deg = {
            intervention.stage: float("inf")
            for intervention in plan.interventions
        }
        postgrasp_bias = np.zeros(3)
        intervention_delta = (
            plan.counterfactual_target_rotation
            @ plan.nominal_target_rotation.T
        )
        postgrasp_nominal = (
            intervention_delta.T
            @ plan.frames[plan.postgrasp_endpoint_index].rotation
        )
        postgrasp_frame = box_tolerance_frame(postgrasp_nominal)

        frame_count = min(
            spec.maximum_frames,
            len(plan.frames) + _FINAL_EVALUATION_HOLD_FRAMES,
        )
        executed_frames = 0
        try:
            for frame_index in range(frame_count):
                frame = (
                    plan.frames[frame_index]
                    if frame_index < len(plan.frames)
                    else plan.frames[-1]
                )
                if frame_index < len(actions):
                    action = actions[frame_index]
                    target.position = target.position + action.value[:3]
                    action_rotation = rotation_matrix(action.value[3:6])
                    target.rotation = (
                        action_rotation @ target.rotation
                        if action.rotation_in_base
                        else target.rotation @ action_rotation
                    )
                    gripper_closed = action.gripper_closed
                has_closed = has_closed or gripper_closed
                joint_target, diagnostics = ik.solve(
                    data, target, active_dofs,
                )
                if (
                    not np.all(np.isfinite(joint_target))
                    or not np.isfinite(diagnostics.cost)
                    or not np.isfinite(diagnostics.gradient_norm)
                ):
                    hard_failure_reasons.append("ik_non_finite")
                    break
                if (
                    diagnostics.converged is False
                    and diagnostics.gradient_norm > _IK_FAILURE_GRADIENT_NORM
                ):
                    consecutive_ik_failures += 1
                else:
                    consecutive_ik_failures = 0

                interpolation_start = joint_command.copy()
                for physics_index in range(physics_steps):
                    alpha = (physics_index + 1) / physics_steps
                    joint_command = (
                        (1.0 - alpha) * interpolation_start
                        + alpha * joint_target
                    )
                    data.ctrl[handles.actuator_ids] = joint_command
                    gripper_goal = (
                        robot.gripper_closed_ctrl
                        if gripper_closed
                        else robot.gripper_open_ctrl
                    )
                    maximum_step = gripper_speed * float(model.opt.timestep)
                    gripper_ctrl += float(np.clip(
                        gripper_goal - gripper_ctrl,
                        -maximum_step,
                        maximum_step,
                    ))
                    data.ctrl[handles.gripper_id] = gripper_ctrl
                    mujoco.mj_step(model, data)
                    evaluator.observe_contacts(
                        data,
                        frame_index,
                        frame_index * TELEOP_DT
                        + (physics_index + 1) * float(model.opt.timestep),
                    )
                    if _has_robot_self_collision(
                        model, data, robot_bodies,
                    ):
                        hard_failure_reasons.append("robot_self_collision")
                        break
                    collision = getattr(evaluator, "collision", None)
                    if collision is not None:
                        hard_failure_reasons.append(
                            str(getattr(collision, "category", "environment_collision")),
                        )
                        break
                if hard_failure_reasons:
                    break

                evaluator.observe_frame(
                    data,
                    gripper_closed,
                    frame_index,
                    (frame_index + 1) * TELEOP_DT,
                )
                if recorder is not None:
                    recorder.capture(data)
                executed_frames = frame_index + 1
                actual_position, actual_rotation = ee_pose(data, handles)
                q = data.qpos[handles.qpos_ids].copy()
                trajectory_recorder.sample(
                    target,
                    actual_position,
                    actual_rotation,
                    q,
                    diagnostics.manipulability,
                )
                if np.any(
                    q <= handles.joint_lower + _JOINT_LIMIT_MARGIN_RAD,
                ) or np.any(
                    q >= handles.joint_upper - _JOINT_LIMIT_MARGIN_RAD,
                ):
                    hard_failure_reasons.append("joint_limit_reached")
                    break

                recent_q.append(q)
                if len(recent_q) > _STAGNATION_WINDOW_FRAMES:
                    recent_q.pop(0)
                position_error = float(np.linalg.norm(
                    target.position - actual_position,
                ))
                rotation_error = float(np.linalg.norm(
                    rotation_vector(target.rotation.T @ actual_rotation),
                ))
                if (
                    len(recent_q) == _STAGNATION_WINDOW_FRAMES
                    and np.linalg.norm(recent_q[-1] - recent_q[0])
                    <= _STAGNATION_JOINT_MOVEMENT_RAD
                    and (
                        position_error > _STAGNATION_POSITION_ERROR_M
                        or rotation_error > _STAGNATION_ROTATION_ERROR_RAD
                    )
                ):
                    hard_failure_reasons.append("robot_stagnation")
                    break
                if consecutive_ik_failures >= _IK_FAILURE_WINDOW_FRAMES:
                    hard_failure_reasons.append("ik_failed_to_converge")
                    break
                if frame_index == plan.postgrasp_start_index - 1:
                    postgrasp_bias = rotation_error_in_frame(
                        actual_rotation,
                        postgrasp_nominal,
                        postgrasp_frame,
                    )
                for intervention in plan.interventions:
                    if frame_index == intervention.verification_index:
                        error = rotation_vector(
                            intervention.counterfactual_target_rotation.T
                            @ actual_rotation,
                        )
                        target_errors_deg[intervention.stage] = min(
                            target_errors_deg[intervention.stage],
                            float(np.degrees(np.linalg.norm(error))),
                        )

                fingers = phase_classifier.finger_positions(data)
                release_complete = bool(
                    has_closed
                    and not gripper_closed
                    and np.all(
                        fingers
                        >= phase_classifier.maximum_positions
                        - phase_classifier.endpoint_threshold_m
                    )
                )
                if evaluator.should_abort:
                    break
                if (
                    isinstance(evaluator, PressDeviceEvaluator)
                    and evaluator.success
                    and frame_index >= len(plan.frames) - 1
                ):
                    break
                if (
                    release_complete
                    and frame_index >= len(plan.frames) - 1
                    and evaluator.success
                ):
                    break
        finally:
            if recorder is not None:
                recorder.close()

        executor_finished = executed_frames >= len(plan.frames)
        timed_out = (
            not executor_finished
            and not evaluator.should_abort
        )
        evaluation = evaluator.result(
            executor_finished=executor_finished,
            timed_out=timed_out,
        )
        finite_target_errors = {
            stage: (value if np.isfinite(value) else 1.0e9)
            for stage, value in target_errors_deg.items()
        }
        target_error_deg = max(finite_target_errors.values(), default=1.0e9)
        target_reached = all(
            value <= spec.target_rotation_tolerance_deg
            for value in finite_target_errors.values()
        )
        evaluation["stage_target_rotation_errors_deg"] = finite_target_errors
        trajectory = trajectory_recorder.result()
        evaluation["trajectory_kinematics"] = trajectory.as_dict()
        evaluation["hard_failure_reasons"] = list(hard_failure_reasons)
        evaluation["hard_failure_thresholds"] = {
            "joint_limit_margin_rad": _JOINT_LIMIT_MARGIN_RAD,
            "stagnation_window_frames": _STAGNATION_WINDOW_FRAMES,
            "stagnation_joint_movement_rad": _STAGNATION_JOINT_MOVEMENT_RAD,
            "stagnation_position_error_m": _STAGNATION_POSITION_ERROR_M,
            "stagnation_rotation_error_rad": _STAGNATION_ROTATION_ERROR_RAD,
            "ik_failure_window_frames": _IK_FAILURE_WINDOW_FRAMES,
            "ik_failure_gradient_norm": _IK_FAILURE_GRADIENT_NORM,
        }
        task_success = bool(evaluation["success"]) and not hard_failure_reasons
        success = task_success and target_reached
        if hard_failure_reasons:
            reason = f"hard_failure:{hard_failure_reasons[0]}"
        elif not target_reached:
            reason = "counterfactual_target_not_reached"
        else:
            reason = str(evaluation["termination_reason"])
        return CounterfactualTrialResult(
            spec=spec,
            success=success,
            task_success=task_success,
            target_reached=target_reached,
            termination_reason=reason,
            target_rotation_error_deg=target_error_deg,
            nominal_target_rotation_vector_base_rad=tuple(
                float(x) for x in rotation_vector(
                    plan.nominal_target_rotation,
                )
            ),
            counterfactual_target_rotation_vector_base_rad=tuple(
                float(x) for x in rotation_vector(
                    plan.counterfactual_target_rotation,
                )
            ),
            tolerance_frame_rotation_vector_base_rad=tuple(
                float(x) for x in rotation_vector(
                    plan.tolerance_frame_rotation,
                )
            ),
            postgrasp_error_bias_rad=tuple(float(x) for x in postgrasp_bias),
            evaluation=evaluation,
            hard_failure_reasons=tuple(hard_failure_reasons),
            trajectory_kinematics=trajectory.as_dict(),
        )
    except Exception as error:
        return CounterfactualTrialResult(
            spec=spec,
            success=False,
            task_success=False,
            target_reached=False,
            termination_reason=f"runner_error:{type(error).__name__}",
            target_rotation_error_deg=1.0e9,
            nominal_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            counterfactual_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            tolerance_frame_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            postgrasp_error_bias_rad=(0.0, 0.0, 0.0),
            evaluation={
                "error": str(error),
                "hard_failure_reasons": ["ik_or_runner_exception"],
            },
            hard_failure_reasons=("ik_or_runner_exception",),
            trajectory_kinematics={},
        )
