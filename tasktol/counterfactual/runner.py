"""Headless execution of one stage-goal counterfactual trial."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..config import (
    DEFAULT_FINGER_SLIDE_FRICTION,
    DEFAULT_GRIPPER_FORCE_SCALE,
    DEFAULT_MAX_GRIPPER_FORCE,
    DEFAULT_MAX_PHYSICS_TIMESTEP,
    GRIPPER_TRAVEL_TIME,
    TELEOP_DT,
)
from ..control.dls import TargetPose
from ..control.joint_tracker import JointReferenceTracker
from ..control.constrained_sqp import ConstrainedSQPIK, SQPSettings
from ..control.ranged_ik import RangedIK
from ..control.ranged_ik.objective import ObjectiveSettings
from ..control.ranged_ik.types import OptimizerSettings
from ..geometry import (
    canonical_rotation_vector,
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
from ..tasks.catalog import (
    BLOCK_TO_PLATE_TASK,
    pot_lid_task_variant_index,
)
from ..tasks.evaluation.press_device import PressDeviceEvaluator
from ..tasks.phases import ManipulationPhase, PhaseClassifier
from ..tasks.planning.presets import (
    compile_task_actions,
    PresetTaskExecutor,
)
from ..tolerance.annotations import box_tolerance_frame
from ..tolerance.context import resolve_task_tolerance_context
from ..tolerance.runtime import (
    advance_reference_pose,
    configure_rotation_axis_tasks,
    handoff_rotation_phase,
    project_rotation_cycle_target,
)
from ..tolerance.state import RotationalToleranceState
from .intervention import (
    CounterfactualPlan,
    build_counterfactual_plan,
    build_joint_counterfactual_plan,
)
from .kinematic import TrajectoryKinematicMetrics
from .video import CounterfactualVideoRecorder


_SETTLE_TIME_S = 1.0
_FINAL_EVALUATION_HOLD_FRAMES = 10
_JOINT_LIMIT_DIAGNOSTIC_MARGIN_RAD = 1.0e-5
_STAGNATION_WINDOW_FRAMES = 15
_STAGNATION_JOINT_MOVEMENT_RAD = 1.0e-4
_STAGNATION_POSITION_ERROR_M = 0.01
_STAGNATION_ROTATION_ERROR_RAD = 0.10
_IK_FAILURE_WINDOW_FRAMES = 20
_IK_FAILURE_GRADIENT_NORM = 1.0e-3
_RELAXED_FINGER_COLLISION_MAX_NORMAL_FORCE_N = 45.0
_ROBOTIQ_RELAXED_FINGER_COLLISION_MAX_NORMAL_FORCE_N = 60.0
_RELAXED_FINGER_COLLISION_MAX_PENETRATION_M = 0.0025
_RELAXED_FINGER_COLLISION_CATEGORIES = frozenset({
    "robot_receptacle_collision",
    "robot_distractor_collision",
    "robot_table_collision",
})
# Offline annotation must be independent of worker count and host load.  The
# UI keeps its real-time deadline, while counterfactual SQP always runs its
# fixed iteration budget to completion.
_COUNTERFACTUAL_SQP_SETTINGS = SQPSettings(
    max_iterations=20,
    max_time_s=float("inf"),
)

# Version 44 adds the common decoupled joint-reference tracking layer. Older
# rollouts used raw kinematic references as actuator commands.
COUNTERFACTUAL_CACHE_VERSION = 44


@dataclass(frozen=True)
class CounterfactualTrialSpec:
    scene: str = "Blocks"
    task: str = BLOCK_TO_PLATE_TASK
    robot_uid: str = "panda"
    seed: int = 0
    stage: str = "pregrasp"
    subtask_index: int = 0
    axis: str = "x"
    direction: int = 1
    angle_deg: int = 1
    maximum_frames: int = 600
    object_clearance_m: float = 0.05
    target_rotation_tolerance_deg: float = 3.0
    pregrasp_rotation_vector_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    postgrasp_rotation_vector_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    controller_mode: str = "ranged"
    sqp_symmetric_limits_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sqp_stage_rotation_masks: tuple[
        tuple[int, int, int], tuple[int, int, int]
    ] = ((0, 0, 0), (0, 0, 0))
    sqp_stage_negative_limits_deg: tuple[
        tuple[float, float, float], tuple[float, float, float]
    ] = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    sqp_stage_positive_limits_deg: tuple[
        tuple[float, float, float], tuple[float, float, float]
    ] = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    sqp_subtask_stage_rotation_masks: tuple[
        tuple[tuple[int, int, int], tuple[int, int, int]], ...
    ] = ()
    sqp_subtask_stage_negative_limits_deg: tuple[
        tuple[tuple[float, float, float], tuple[float, float, float]], ...
    ] = ()
    sqp_subtask_stage_positive_limits_deg: tuple[
        tuple[tuple[float, float, float], tuple[float, float, float]], ...
    ] = ()
    sqp_objective_weights: tuple[
        float, float, float, float, float, float, float, float, float
    ] = (50.0, 10.0, 0.7, 0.5, 0.3, 0.1, 1.0, 0.01, 1.0)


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
        payload["counterfactual_cache_version"] = COUNTERFACTUAL_CACHE_VERSION
        return payload


class _RelaxedFingerCollisionTracker:
    """Allow bounded finger contact while preserving serious collision failures."""

    def __init__(
        self,
        max_normal_force_n: float = (
            _RELAXED_FINGER_COLLISION_MAX_NORMAL_FORCE_N
        ),
    ) -> None:
        self.max_normal_force_n = float(max_normal_force_n)
        self._contacts: dict[tuple[int, int, str], dict[str, Any]] = {}

    def inspect(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        evaluator: Any,
    ) -> str | None:
        monitor = getattr(evaluator, "contacts", None)
        if (
            monitor is None
            or not hasattr(monitor, "collision_category")
            or not hasattr(monitor, "finger_bodies")
        ):
            collision = getattr(evaluator, "collision", None)
            return (
                None if collision is None
                else str(getattr(collision, "category", "environment_collision"))
            )

        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            if float(contact.dist) > 1.0e-6:
                continue
            geom_a, geom_b = int(contact.geom1), int(contact.geom2)
            body_a = int(model.geom_bodyid[geom_a])
            body_b = int(model.geom_bodyid[geom_b])
            category = monitor.collision_category(body_a, body_b)
            if category is None:
                continue

            bodies = {body_a, body_b}
            is_relaxable = (
                category in _RELAXED_FINGER_COLLISION_CATEGORIES
                and bool(bodies & set(monitor.finger_bodies))
            )
            if not is_relaxable:
                return str(category)

            contact_force = np.zeros(6, dtype=float)
            mujoco.mj_contactForce(
                model, data, contact_index, contact_force,
            )
            normal_force = abs(float(contact_force[0]))
            penetration = max(0.0, -float(contact.dist))
            key = (*tuple(sorted((body_a, body_b))), str(category))
            record = self._contacts.setdefault(key, {
                "category": str(category),
                "body_a": mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, body_a,
                ),
                "body_b": mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, body_b,
                ),
                "contact_time_s": 0.0,
                "max_normal_force_n": 0.0,
                "max_penetration_m": 0.0,
            })
            record["contact_time_s"] += float(model.opt.timestep)
            record["max_normal_force_n"] = max(
                float(record["max_normal_force_n"]), normal_force,
            )
            record["max_penetration_m"] = max(
                float(record["max_penetration_m"]), penetration,
            )
            if (
                normal_force > self.max_normal_force_n
                or penetration > _RELAXED_FINGER_COLLISION_MAX_PENETRATION_M
            ):
                record["exceeded_budget"] = True
                return str(category)
        return None

    def result(self) -> dict[str, Any]:
        contacts = list(self._contacts.values())
        return {
            "enabled": True,
            "scope": "counterfactual_rollout_finger_environment_contacts_only",
            "max_normal_force_n": self.max_normal_force_n,
            "max_penetration_m": _RELAXED_FINGER_COLLISION_MAX_PENETRATION_M,
            "observed_contacts": contacts,
            "accepted_contact_count": sum(
                not bool(contact.get("exceeded_budget", False))
                for contact in contacts
            ),
        }


def _clear_accepted_evaluator_collision(
    evaluator: Any,
    collision_reason: str | None,
) -> None:
    """Clear an eager evaluator abort accepted by the bounded tracker."""
    if collision_reason is not None:
        return
    collision = getattr(evaluator, "collision", None)
    category = getattr(collision, "category", None)
    if category not in _RELAXED_FINGER_COLLISION_CATEGORIES:
        return
    monitor = getattr(evaluator, "contacts", None)
    if monitor is not None and hasattr(monitor, "collision"):
        monitor.collision = None


class _TrajectoryRecorder:
    """Accumulate complete closed-loop kinematics at the task frame rate."""

    def __init__(self) -> None:
        self._samples = 0
        self._sums = np.zeros(4)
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
        rotation_error_rad: float | None = None,
    ) -> None:
        # Cartesian tracking errors are controller diagnostics, not
        # counterfactual annotation quality metrics.
        if self._previous_q is None:
            velocity = np.zeros_like(q)
        else:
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
        self._sums += np.asarray((
            np.linalg.norm(velocity),
            np.linalg.norm(acceleration),
            np.linalg.norm(jerk),
            0.0 if manipulability is None else manipulability,
        ))

    def result(self) -> TrajectoryKinematicMetrics:
        means = (
            np.zeros(4)
            if self._samples == 0
            else self._sums / self._samples
        )
        return TrajectoryKinematicMetrics(
            self._samples,
            *(float(value) for value in means),
        )


def _body_subtree_ids(model: mujoco.MjModel, root: int) -> set[int]:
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


def _robot_body_ids(model: mujoco.MjModel, root_name: str) -> set[int]:
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_name)
    return _body_subtree_ids(model, root)


def _has_robot_self_collision(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot_bodies: set[int],
    gripper_bodies: set[int] | None = None,
) -> bool:
    gripper_bodies = gripper_bodies or set()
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
            # Contacts wholly inside the articulated gripper are expected
            # while closing (especially for Robotiq-style coupled fingers).
            # A finger touching an arm link is still a genuine self-collision.
            if body_a in gripper_bodies and body_b in gripper_bodies:
                continue
            return True
    return False


def _setup_trial(
    spec: CounterfactualTrialSpec,
) -> tuple[
    mujoco.MjModel,
    mujoco.MjData,
    Any,
    CounterfactualPlan,
    PresetTaskExecutor,
]:
    robot = get_robot_spec(spec.robot_uid)
    model = load_scene_model(spec.scene, spec.robot_uid)
    configure_contact_solver(model, DEFAULT_MAX_PHYSICS_TIMESTEP)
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
    ).apply(
        data,
        spec.seed,
        variant_index=pot_lid_task_variant_index(spec.task),
    )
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
            executor.frames,
            spec.stage,
            spec.axis,
            signed_angle,
            subtask_index=spec.subtask_index,
        )
    return model, data, handles, plan, executor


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
    if spec.controller_mode not in (
        "ranged",
        "ranged_release",
        "sqp_specific",
        "sqp_release",
        "hybrid_stage_release",
    ):
        raise ValueError(
            "unsupported counterfactual controller_mode",
        )
    sqp_limits_deg = np.asarray(spec.sqp_symmetric_limits_deg, dtype=float)
    sqp_masks = np.asarray(spec.sqp_stage_rotation_masks, dtype=int)
    sqp_negative_deg = np.asarray(
        spec.sqp_stage_negative_limits_deg, dtype=float,
    )
    sqp_positive_deg = np.asarray(
        spec.sqp_stage_positive_limits_deg, dtype=float,
    )
    subtask_sqp_masks = np.asarray(
        spec.sqp_subtask_stage_rotation_masks, dtype=int,
    )
    subtask_sqp_negative_deg = np.asarray(
        spec.sqp_subtask_stage_negative_limits_deg, dtype=float,
    )
    subtask_sqp_positive_deg = np.asarray(
        spec.sqp_subtask_stage_positive_limits_deg, dtype=float,
    )
    sqp_objective_weights = np.asarray(
        spec.sqp_objective_weights, dtype=float,
    )
    if (
        sqp_limits_deg.shape != (3,)
        or not np.all(np.isfinite(sqp_limits_deg))
        or np.any(sqp_limits_deg < 0.0)
        or sqp_masks.shape != (2, 3)
        or np.any((sqp_masks != 0) & (sqp_masks != 1))
        or sqp_negative_deg.shape != (2, 3)
        or sqp_positive_deg.shape != (2, 3)
        or not np.all(np.isfinite(sqp_negative_deg))
        or not np.all(np.isfinite(sqp_positive_deg))
        or np.any(sqp_negative_deg < 0.0)
        or np.any(sqp_positive_deg < 0.0)
        or spec.subtask_index < 0
        or sqp_objective_weights.shape != (9,)
        or not np.all(np.isfinite(sqp_objective_weights))
        or np.any(sqp_objective_weights < 0.0)
    ):
        raise ValueError("Invalid SQP limits or stage masks")
    has_subtask_release = subtask_sqp_masks.size > 0
    if has_subtask_release:
        if (
            subtask_sqp_masks.ndim != 3
            or subtask_sqp_masks.shape[1:] != (2, 3)
            or np.any((subtask_sqp_masks != 0) & (subtask_sqp_masks != 1))
            or subtask_sqp_negative_deg.shape != subtask_sqp_masks.shape
            or subtask_sqp_positive_deg.shape != subtask_sqp_masks.shape
            or not np.all(np.isfinite(subtask_sqp_negative_deg))
            or not np.all(np.isfinite(subtask_sqp_positive_deg))
            or np.any(subtask_sqp_negative_deg < 0.0)
            or np.any(subtask_sqp_positive_deg < 0.0)
        ):
            raise ValueError("Invalid per-subtask SQP limits or stage masks")
    elif (
        subtask_sqp_negative_deg.size > 0
        or subtask_sqp_positive_deg.size > 0
    ):
        raise ValueError("Per-subtask SQP bounds require per-subtask masks")
    if (
        spec.controller_mode in (
            "ranged_release", "sqp_release", "hybrid_stage_release",
        )
        and not (
            np.any(subtask_sqp_masks) if has_subtask_release
            else np.any(sqp_masks)
        )
    ):
        raise ValueError("SQP release mode requires at least one released axis")

    try:
        model, data, handles, plan, executor = _setup_trial(spec)
        result_plan = plan
        runtime_frames = list(plan.frames)
        runtime_interventions = list(plan.interventions)
        deferred_replan_index = executor.deferred_replan_index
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
        ranged_ik = RangedIK(
            model,
            handles,
            OptimizerSettings(max_iterations=24, max_time_s=float("inf")),
            ObjectiveSettings.reference_defaults(),
        )
        sqp_ik = None
        if spec.controller_mode in (
            "sqp_specific", "sqp_release", "hybrid_stage_release",
        ):
            sqp_ik = ConstrainedSQPIK(
                model,
                handles,
                _COUNTERFACTUAL_SQP_SETTINGS,
                ObjectiveSettings.reference_defaults(),
            )
            sqp_ik.set_objective_weights(sqp_objective_weights)
        target = TargetPose(*ee_pose(data, handles))
        actions = compile_task_actions(
            runtime_frames, target.position, target.rotation,
        )
        joint_command = data.qpos[handles.qpos_ids].copy()
        joint_tracker = JointReferenceTracker(
            handles.joint_lower,
            handles.joint_upper,
        )
        maximum_joint_tracking_error_rad = 0.0
        maximum_joint_tracking_correction_rad = 0.0
        joint_tracking_saturation_steps = 0
        gripper_ctrl = robot.gripper_open_ctrl
        gripper_closed = False
        gripper_speed = abs(
            robot.gripper_open_ctrl - robot.gripper_closed_ctrl
        ) / GRIPPER_TRAVEL_TIME
        physics_steps = max(
            1, int(round(TELEOP_DT / float(model.opt.timestep))),
        )
        trajectory_recorder = _TrajectoryRecorder()
        optimized_trajectory_recorder = _TrajectoryRecorder()
        robot_bodies = _robot_body_ids(model, robot.base_body)
        gripper_bodies = _body_subtree_ids(
            model, int(model.site_bodyid[handles.ee_site_id]),
        )
        # Some models place the EE site on the wrist immediately above the
        # coupled gripper.  Include every explicitly driven finger subtree as
        # well, without broadening the exemption to upstream arm links.
        for finger_joint_id in handles.finger_joint_ids:
            gripper_bodies.update(_body_subtree_ids(
                model, int(model.jnt_bodyid[int(finger_joint_id)]),
            ))
        relaxed_collision_tracker = _RelaxedFingerCollisionTracker(
            _ROBOTIQ_RELAXED_FINGER_COLLISION_MAX_NORMAL_FORCE_N
            if robot.uid in ("ur5e", "xarm7")
            else _RELAXED_FINGER_COLLISION_MAX_NORMAL_FORCE_N
        )
        hard_failure_reasons: list[str] = []
        hard_failure_details: list[dict[str, Any]] = []
        joint_limit_diagnostics: dict[tuple[int, str], dict[str, Any]] = {}
        recent_q: list[np.ndarray] = []
        consecutive_ik_failures = 0
        active_dofs = np.ones(6, dtype=bool)
        has_closed = False
        release_complete = False
        target_errors_deg = {
            intervention.stage: float("inf")
            for intervention in runtime_interventions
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
        if not np.any(sqp_negative_deg) and not np.any(sqp_positive_deg):
            sqp_negative_deg = np.tile(sqp_limits_deg, (2, 1))
            sqp_positive_deg = np.tile(sqp_limits_deg, (2, 1))
        sqp_negative_rad = np.radians(sqp_negative_deg)
        sqp_positive_rad = np.radians(sqp_positive_deg)
        sqp_masks_array = np.asarray(
            spec.sqp_stage_rotation_masks, dtype=bool,
        )
        if has_subtask_release:
            sqp_subtask_masks_array = subtask_sqp_masks.astype(bool)
            sqp_subtask_negative_rad = np.radians(
                subtask_sqp_negative_deg,
            )
            sqp_subtask_positive_rad = np.radians(
                subtask_sqp_positive_deg,
            )
        else:
            sqp_subtask_masks_array = np.empty((0, 2, 3), dtype=bool)
            sqp_subtask_negative_rad = np.empty((0, 2, 3), dtype=float)
            sqp_subtask_positive_rad = np.empty((0, 2, 3), dtype=float)

        def release_for_subtask(
            subtask_index: int,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if not has_subtask_release:
                return sqp_masks_array, sqp_negative_rad, sqp_positive_rad
            index = min(
                max(int(subtask_index), 0),
                len(sqp_subtask_masks_array) - 1,
            )
            return (
                sqp_subtask_masks_array[index],
                sqp_subtask_negative_rad[index],
                sqp_subtask_positive_rad[index],
            )
        rotational_tolerance: RotationalToleranceState | None = None
        resolved_tolerance = None
        instantaneous_rotation_target = target.rotation.copy()
        active_phase = ManipulationPhase.PREGRASP
        previous_phase = active_phase
        if spec.controller_mode != "ranged":
            resolved_tolerance = resolve_task_tolerance_context(
                model,
                data,
                handles,
                spec.scene,
                spec.task,
                target.position,
                target.rotation,
            )
            initial_masks, initial_negative, initial_positive = (
                release_for_subtask(0)
            )
            pre_limits = 0.5 * (
                initial_negative[0] + initial_positive[0]
            )
            rotational_tolerance = RotationalToleranceState(
                target=resolved_tolerance.pregrasp.target_rotation,
                frame=resolved_tolerance.pregrasp.tolerance_frame,
                limits=pre_limits,
                negative_limits=initial_negative[0],
                positive_limits=initial_positive[0],
            )
            rotational_tolerance.configure_stage(
                int(ManipulationPhase.POSTGRASP),
                resolved_tolerance.postgrasp.target_rotation,
                resolved_tolerance.postgrasp.tolerance_frame,
                0.5 * (initial_negative[1] + initial_positive[1]),
                negative_limits=initial_negative[1],
                positive_limits=initial_positive[1],
            )
            rotational_tolerance.configure_stage(
                int(ManipulationPhase.PREGRASP),
                resolved_tolerance.pregrasp.target_rotation,
                resolved_tolerance.pregrasp.tolerance_frame,
                pre_limits,
                negative_limits=initial_negative[0],
                positive_limits=initial_positive[0],
            )
            rotational_tolerance.ranged = initial_masks[0].copy()
        sqp_endpoint_release = {
            "pregrasp": np.zeros(3),
            "postgrasp": np.zeros(3),
        }
        release_subtask_count = max(
            1,
            len(sqp_subtask_masks_array),
        )
        sqp_stage_release_extrema = [
            {
                stage: {
                    "negative": np.zeros(3),
                    "positive": np.zeros(3),
                }
                for stage in ("pregrasp", "postgrasp")
            }
            for _ in range(release_subtask_count)
        ]

        executed_frames = 0
        dynamic_replan_count = 0
        try:
            for frame_index in range(spec.maximum_frames):
                if frame_index >= (
                    len(runtime_frames) + _FINAL_EVALUATION_HOLD_FRAMES
                ):
                    break
                if (
                    deferred_replan_index is not None
                    and frame_index == deferred_replan_index
                ):
                    live_position, live_rotation = ee_pose(data, handles)
                    replanned_frames = executor.replan_deferred_subtask(
                        live_position, live_rotation,
                    )
                    signed_angle = math.radians(
                        spec.direction * spec.angle_deg,
                    )
                    stage_vectors = {
                        "pregrasp": np.radians(np.asarray(
                            spec.pregrasp_rotation_vector_deg, dtype=float,
                        )),
                        "postgrasp": np.radians(np.asarray(
                            spec.postgrasp_rotation_vector_deg, dtype=float,
                        )),
                    }
                    nonzero_vectors = {
                        stage: vector
                        for stage, vector in stage_vectors.items()
                        if np.linalg.norm(vector) > 1e-15
                    }
                    targets_replanned_subtask = spec.subtask_index == 1
                    if targets_replanned_subtask and nonzero_vectors:
                        replanned_plan = build_joint_counterfactual_plan(
                            replanned_frames, nonzero_vectors,
                        )
                    else:
                        replanned_plan = build_counterfactual_plan(
                            replanned_frames,
                            spec.stage,
                            spec.axis,
                            signed_angle if targets_replanned_subtask else 0.0,
                            subtask_index=0,
                        )
                    runtime_frames[frame_index:] = replanned_plan.frames
                    actions[frame_index:] = compile_task_actions(
                        replanned_plan.frames,
                        live_position,
                        live_rotation,
                    )
                    # UI starts the new scripted increments at the measured
                    # handoff pose.  Keeping the preview reference here would
                    # apply the released ball orientation a second time.
                    target.position = live_position.copy()
                    target.rotation = live_rotation.copy()
                    instantaneous_rotation_target = live_rotation.copy()
                    if targets_replanned_subtask:
                        result_plan = replanned_plan
                        runtime_interventions = [
                            intervention
                            for intervention in runtime_interventions
                            if intervention.verification_index
                            < frame_index
                        ]
                        runtime_interventions.extend(
                            replace(
                                intervention,
                                start_index=(
                                    intervention.start_index + frame_index
                                ),
                                endpoint_index=(
                                    intervention.endpoint_index + frame_index
                                ),
                                verification_index=(
                                    intervention.verification_index
                                    + frame_index
                                ),
                            )
                            for intervention in replanned_plan.interventions
                        )
                    deferred_replan_index = None
                    dynamic_replan_count += 1
                frame = (
                    runtime_frames[frame_index]
                    if frame_index < len(runtime_frames)
                    else runtime_frames[-1]
                )
                if (
                    rotational_tolerance is not None
                    and active_phase is not previous_phase
                ):
                    previous_ranged = rotational_tolerance.ranged.copy()
                    resolved_subtask = resolved_tolerance.subtask(
                        phase_classifier.subtask_index,
                    )
                    (
                        active_subtask_masks,
                        active_subtask_negative,
                        active_subtask_positive,
                    ) = release_for_subtask(
                        phase_classifier.subtask_index,
                    )
                    if active_phase in (
                        ManipulationPhase.PREGRASP,
                        ManipulationPhase.POSTGRASP,
                    ):
                        stage_index = (
                            0
                            if active_phase is ManipulationPhase.PREGRASP
                            else 1
                        )
                        resolved_stage = (
                            resolved_subtask.pregrasp
                            if stage_index == 0
                            else resolved_subtask.postgrasp
                        )
                        rotational_tolerance.configure_stage(
                            int(active_phase),
                            resolved_stage.target_rotation,
                            resolved_stage.tolerance_frame,
                            0.5 * (
                                active_subtask_negative[stage_index]
                                + active_subtask_positive[stage_index]
                            ),
                            preserve_postgrasp_bias=True,
                            negative_limits=(
                                active_subtask_negative[stage_index]
                            ),
                            positive_limits=(
                                active_subtask_positive[stage_index]
                            ),
                        )
                        rotational_tolerance.ranged = (
                            active_subtask_masks[stage_index].copy()
                        )
                    else:
                        # UI semantics: Grasp and Release retain the adjacent
                        # stable coordinate frame but force all rotations to
                        # Specific while the fingers are moving.
                        rotational_tolerance.active_stage = int(active_phase)
                        rotational_tolerance.ranged[:] = False
                    target.rotation = handoff_rotation_phase(
                        rotational_tolerance,
                        int(previous_phase),
                        int(active_phase),
                        target.rotation,
                        instantaneous_rotation_target,
                        previous_ranged,
                    )
                    previous_phase = active_phase

                action = None
                if frame_index < len(actions):
                    action = actions[frame_index]
                    target.position, target.rotation = advance_reference_pose(
                        target.position,
                        target.rotation,
                        action.value,
                        tolerance=rotational_tolerance,
                        dt=(
                            TELEOP_DT
                            if rotational_tolerance is not None
                            else None
                        ),
                    )
                    gripper_closed = action.gripper_closed
                has_closed = has_closed or gripper_closed
                sqp_stage = (
                    "pregrasp"
                    if active_phase is ManipulationPhase.PREGRASP
                    else "postgrasp"
                    if active_phase is ManipulationPhase.POSTGRASP
                    else None
                )
                sqp_stage_index = (
                    0 if sqp_stage == "pregrasp"
                    else 1 if sqp_stage == "postgrasp"
                    else None
                )
                use_sqp = sqp_ik is not None
                use_rotation_runtime = rotational_tolerance is not None
                if use_rotation_runtime:
                    assert rotational_tolerance is not None
                    controller = sqp_ik if use_sqp else ranged_ik
                    assert controller is not None
                    rotation_tasks = configure_rotation_axis_tasks(
                        rotational_tolerance,
                        target.rotation,
                        (controller,),
                    )
                    active_dofs[3:] = ~rotational_tolerance.ranged
                    cycle_rotation_target = target.rotation.copy()
                    joint_target, diagnostics = controller.solve(
                        data,
                        target,
                        active_dofs,
                        rotational_tolerance.frame,
                    )
                    optimized_state = controller.kinematics.evaluate(
                        joint_target,
                        include_manipulability=True,
                        include_link_points=False,
                    )
                    if sqp_stage is not None and np.any(
                        rotational_tolerance.ranged,
                    ):
                        instantaneous_rotation_target, _ = (
                            project_rotation_cycle_target(
                                rotational_tolerance,
                                cycle_rotation_target,
                                optimized_state.rotation,
                                rotation_tasks,
                            )
                        )
                    else:
                        instantaneous_rotation_target = (
                            cycle_rotation_target.copy()
                        )
                    # This is the UI's sole projected expectation: the next
                    # VLA increment advances the optimizer-selected legal
                    # release, not the old nominal branch.
                    target.rotation = instantaneous_rotation_target.copy()
                else:
                    active_dofs[3:] = True
                    joint_target, diagnostics = ranged_ik.solve(
                        data, target, active_dofs,
                    )
                if (
                    not np.all(np.isfinite(joint_target))
                    or not np.isfinite(diagnostics.cost)
                ):
                    hard_failure_reasons.append("ik_non_finite")
                    break
                sqp_failed = bool(
                    use_sqp
                    and not diagnostics.feasible
                )
                ranged_failed = bool(
                    not use_sqp
                    and diagnostics.converged is False
                    and diagnostics.gradient_norm > _IK_FAILURE_GRADIENT_NORM
                )
                if sqp_failed or ranged_failed:
                    consecutive_ik_failures += 1
                else:
                    consecutive_ik_failures = 0

                if not use_rotation_runtime:
                    optimized_state = ranged_ik.kinematics.evaluate(
                        joint_target,
                        include_manipulability=True,
                        include_link_points=False,
                    )
                optimized_rotation_error = float(np.linalg.norm(
                    rotation_vector(
                        target.rotation.T @ optimized_state.rotation,
                    ),
                ))
                optimized_trajectory_recorder.sample(
                    target,
                    optimized_state.position,
                    optimized_state.rotation,
                    joint_target,
                    optimized_state.manipulability,
                    rotation_error_rad=optimized_rotation_error,
                )

                interpolation_start = joint_command.copy()
                for physics_index in range(physics_steps):
                    alpha = (physics_index + 1) / physics_steps
                    joint_command = (
                        (1.0 - alpha) * interpolation_start
                        + alpha * joint_target
                    )
                    actuator_command, tracking_diagnostics = (
                        joint_tracker.update(
                            joint_command,
                            data.qpos[handles.qpos_ids],
                            float(model.opt.timestep),
                        )
                    )
                    data.ctrl[handles.actuator_ids] = actuator_command
                    maximum_joint_tracking_error_rad = max(
                        maximum_joint_tracking_error_rad,
                        tracking_diagnostics.maximum_error_rad,
                    )
                    maximum_joint_tracking_correction_rad = max(
                        maximum_joint_tracking_correction_rad,
                        tracking_diagnostics.maximum_correction_rad,
                    )
                    joint_tracking_saturation_steps += int(
                        tracking_diagnostics.saturated
                    )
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
                        model, data, robot_bodies, gripper_bodies,
                    ):
                        hard_failure_reasons.append("robot_self_collision")
                        break
                    collision_reason = relaxed_collision_tracker.inspect(
                        model, data, evaluator,
                    )
                    _clear_accepted_evaluator_collision(
                        evaluator, collision_reason,
                    )
                    if collision_reason is not None:
                        # robot_target_collision (non-finger robot body
                        # touching the object) is no longer treated as a
                        # hard failure for tolerance analysis.  Other
                        # contact categories (self/receptacle/distractor)
                        # still abort the trial.
                        if collision_reason != "robot_target_collision":
                            hard_failure_reasons.append(collision_reason)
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
                actual_kinematic_state = ranged_ik.kinematics.evaluate(
                    q,
                    include_manipulability=True,
                    include_link_points=False,
                )
                tolerance_aware_rotation_error = None
                if use_rotation_runtime:
                    # The projected target already contains only legal
                    # tolerance release, exactly as in the UI.  Measure the
                    # physical tracking residual to that target, rather than
                    # charging the legal stage-level release as pose error.
                    tolerance_aware_rotation_error = float(np.linalg.norm(
                        rotation_vector(target.rotation.T @ actual_rotation),
                    ))
                    if sqp_stage is not None:
                        assert rotational_tolerance is not None
                        cumulative_release = (
                            rotational_tolerance.boundary_tolerance(
                                actual_rotation,
                            )
                        )
                        cumulative_release[
                            ~rotational_tolerance.ranged
                        ] = 0.0
                        release_subtask_index = min(
                            max(int(phase_classifier.subtask_index), 0),
                            release_subtask_count - 1,
                        )
                        extrema = sqp_stage_release_extrema[
                            release_subtask_index
                        ][sqp_stage]
                        extrema["negative"] = np.maximum(
                            extrema["negative"],
                            np.maximum(-cumulative_release, 0.0),
                        )
                        extrema["positive"] = np.maximum(
                            extrema["positive"],
                            np.maximum(cumulative_release, 0.0),
                        )
                        endpoint_index = (
                            plan.pregrasp_endpoint_index
                            if sqp_stage == "pregrasp"
                            else plan.postgrasp_endpoint_index
                        )
                        if frame_index == endpoint_index:
                            sqp_endpoint_release[sqp_stage] = (
                                cumulative_release.copy()
                            )
                trajectory_recorder.sample(
                    target,
                    actual_position,
                    actual_rotation,
                    q,
                    actual_kinematic_state.manipulability,
                    rotation_error_rad=tolerance_aware_rotation_error,
                )
                below_lower = (
                    q < handles.joint_lower
                    - _JOINT_LIMIT_DIAGNOSTIC_MARGIN_RAD
                )
                above_upper = (
                    q > handles.joint_upper
                    + _JOINT_LIMIT_DIAGNOSTIC_MARGIN_RAD
                )
                if np.any(below_lower) or np.any(above_upper):
                    for joint_index in np.flatnonzero(
                        below_lower | above_upper,
                    ):
                        side = "lower" if below_lower[joint_index] else "upper"
                        bound = (
                            handles.joint_lower[joint_index]
                            if side == "lower"
                            else handles.joint_upper[joint_index]
                        )
                        distance_rad = float(abs(q[joint_index] - bound))
                        key = (int(joint_index), side)
                        existing = joint_limit_diagnostics.get(key)
                        observation = {
                            "diagnostic": "joint_limit_reached",
                            "joint_index": int(joint_index),
                            "joint_number": int(joint_index + 1),
                            "side": side,
                            "limit_rad": float(bound),
                            "limit_deg": float(np.degrees(bound)),
                            "diagnostic_margin_rad": (
                                _JOINT_LIMIT_DIAGNOSTIC_MARGIN_RAD
                            ),
                            "first_frame_index": (
                                frame_index
                                if existing is None
                                else existing["first_frame_index"]
                            ),
                            "last_frame_index": frame_index,
                            "last_position_rad": float(q[joint_index]),
                            "last_position_deg": float(np.degrees(q[joint_index])),
                            "maximum_distance_beyond_limit_rad": max(
                                distance_rad,
                                0.0 if existing is None else float(
                                    existing["maximum_distance_beyond_limit_rad"]
                                ),
                            ),
                        }
                        observation["maximum_distance_beyond_limit_deg"] = (
                            float(np.degrees(
                                observation["maximum_distance_beyond_limit_rad"]
                            ))
                        )
                        joint_limit_diagnostics[key] = observation

                recent_q.append(q)
                if len(recent_q) > _STAGNATION_WINDOW_FRAMES:
                    recent_q.pop(0)
                position_error = float(np.linalg.norm(
                    target.position - actual_position,
                ))
                rotation_error = float(np.linalg.norm(
                    rotation_vector(target.rotation.T @ actual_rotation),
                ))
                commanded_motion = bool(
                    frame_index < len(actions)
                    and np.linalg.norm(actions[frame_index].value[:6]) > 1e-12
                )
                if (
                    commanded_motion
                    and len(recent_q) == _STAGNATION_WINDOW_FRAMES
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
                    if rotational_tolerance is not None:
                        postgrasp_bias = (
                            rotational_tolerance.postgrasp_error_bias
                        )
                    else:
                        postgrasp_bias = rotation_error_in_frame(
                            actual_rotation,
                            postgrasp_nominal,
                            postgrasp_frame,
                        )
                for intervention in runtime_interventions:
                    if frame_index == intervention.verification_index:
                        verification_rotation = (
                            intervention.counterfactual_target_rotation
                        )
                        error = rotation_vector(
                            verification_rotation.T
                            @ actual_rotation,
                        )
                        target_errors_deg[intervention.stage] = min(
                            target_errors_deg[intervention.stage],
                            float(np.degrees(np.linalg.norm(error))),
                        )

                phase_observation = phase_classifier.update_from_data(
                    data,
                    gripper_closed,
                )
                active_phase = phase_observation.phase
                if rotational_tolerance is not None:
                    postgrasp_bias = (
                        rotational_tolerance.postgrasp_error_bias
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
                    and frame_index >= len(runtime_frames) - 1
                ):
                    break
                if (
                    release_complete
                    and frame_index >= len(runtime_frames) - 1
                    and evaluator.success
                ):
                    break
        finally:
            if recorder is not None:
                recorder.close()

        executor_finished = executed_frames >= len(runtime_frames)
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
        if spec.controller_mode != "ranged":
            release_signs: dict[str, list[int]] = {}
            fallback_axes: dict[str, list[bool]] = {}
            for stage in ("pregrasp", "postgrasp"):
                values = sqp_endpoint_release[stage]
                fallback = np.abs(values) <= 1.0e-8
                signs = np.where(fallback, 1, np.sign(values)).astype(int)
                mask_index = 0 if stage == "pregrasp" else 1
                signs[~sqp_masks_array[mask_index]] = 0
                fallback[~sqp_masks_array[mask_index]] = False
                release_signs[stage] = signs.tolist()
                fallback_axes[stage] = fallback.tolist()
            evaluation["controller_mode"] = spec.controller_mode
            evaluation["sqp_symmetric_limits_deg"] = list(
                spec.sqp_symmetric_limits_deg,
            )
            evaluation["sqp_stage_negative_limits_deg"] = (
                sqp_negative_deg.tolist()
            )
            evaluation["sqp_stage_positive_limits_deg"] = (
                sqp_positive_deg.tolist()
            )
            evaluation["sqp_stage_endpoint_release_deg"] = {
                stage: np.degrees(values).tolist()
                for stage, values in sqp_endpoint_release.items()
            }
            evaluation["sqp_subtask_stage_release_extrema_deg"] = [
                {
                    "subtask_index": subtask_index,
                    **{
                        stage: {
                            side: np.degrees(values).tolist()
                            for side, values in sides.items()
                        }
                        for stage, sides in stages.items()
                    },
                }
                for subtask_index, stages in enumerate(
                    sqp_stage_release_extrema
                )
            ]
            evaluation["sqp_stage_release_extrema_deg"] = {
                stage: {
                    side: np.degrees(values).tolist()
                    for side, values in sides.items()
                }
                for stage, sides in sqp_stage_release_extrema[0].items()
            }
            evaluation["sqp_release_measurement"] = (
                "running positive and negative extrema of the UI-equivalent "
                "bias-adjusted actual EE rotation error on every released "
                "axis, sampled throughout each subtask stage relative to "
                "that stage's fixed stable target"
            )
            evaluation["sqp_release_signs"] = release_signs
            evaluation["sqp_zero_release_fallback_axes"] = fallback_axes
        trajectory = trajectory_recorder.result()
        optimized_trajectory = optimized_trajectory_recorder.result()
        evaluation["trajectory_kinematics"] = trajectory.as_dict()
        evaluation["optimized_10hz_trajectory_kinematics"] = (
            optimized_trajectory.as_dict()
        )
        evaluation["trajectory_metric_sources"] = {
            "trajectory_kinematics": (
                "actual MuJoCo qpos sampled at each 10 Hz control endpoint"
            ),
            "optimized_10hz_trajectory_kinematics": (
                "RangedIK/SQP joint_target and its FK at 10 Hz"
            ),
        }
        evaluation["joint_reference_tracking"] = {
            "controller": "decoupled_bounded_pi_outer_loop",
            "reference_source": (
                "unmodified RangedIK/SQP joint reference"
            ),
            "maximum_error_rad": maximum_joint_tracking_error_rad,
            "maximum_correction_rad": (
                maximum_joint_tracking_correction_rad
            ),
            "saturation_steps": joint_tracking_saturation_steps,
        }
        evaluation["dynamic_replan_count"] = dynamic_replan_count
        evaluation["dynamic_replan_policy"] = (
            "subtask 2 is replanned from measured EE position and rotation "
            "at the same deferred boundary used by UI"
        )
        evaluation["rotation_error_metric"] = (
            "actual EE tracking residual to the UI-projected legal rotation "
            "target; legal fixed-stage tolerance release is excluded"
        )
        evaluation["relaxed_collision_policy"] = (
            relaxed_collision_tracker.result()
        )
        evaluation["hard_failure_reasons"] = list(hard_failure_reasons)
        evaluation["hard_failure_details"] = hard_failure_details
        evaluation["joint_limit_policy"] = (
            "diagnostic_only; reaching or slightly exceeding a joint limit "
            "does not fail or terminate the rollout"
        )
        evaluation["joint_limit_diagnostics"] = [
            joint_limit_diagnostics[key]
            for key in sorted(joint_limit_diagnostics)
        ]
        evaluation["hard_failure_thresholds"] = {
            "stagnation_window_frames": _STAGNATION_WINDOW_FRAMES,
            "stagnation_joint_movement_rad": _STAGNATION_JOINT_MOVEMENT_RAD,
            "stagnation_position_error_m": _STAGNATION_POSITION_ERROR_M,
            "stagnation_rotation_error_rad": _STAGNATION_ROTATION_ERROR_RAD,
            "ik_failure_window_frames": _IK_FAILURE_WINDOW_FRAMES,
            "ik_failure_gradient_norm": _IK_FAILURE_GRADIENT_NORM,
        }
        task_success = bool(evaluation["success"]) and not hard_failure_reasons
        if spec.controller_mode in (
            "ranged_release", "sqp_specific", "sqp_release",
        ):
            # These are zero-intervention controller-evaluation trajectories.
            # Their task outcome is authoritative; the counterfactual
            # verification probe is only meaningful during axis search.
            target_reached = True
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
                    result_plan.nominal_target_rotation,
                )
            ),
            counterfactual_target_rotation_vector_base_rad=tuple(
                float(x) for x in rotation_vector(
                    result_plan.counterfactual_target_rotation,
                )
            ),
            tolerance_frame_rotation_vector_base_rad=tuple(
                float(x) for x in canonical_rotation_vector(
                    result_plan.tolerance_frame_rotation,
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
