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
from ..control.constrained_sqp import (
    MAX_CONSECUTIVE_SOLVER_FAILURES,
    ConstrainedSQPIK,
    SQPSettings,
)
from ..control.ipopt import IpoptSettings
from ..control.ranged_ik import RangedIK
from ..control.ranged_ik.objective import ObjectiveSettings
from ..control.ranged_ik.types import OptimizerSettings
from ..geometry import (
    canonical_rotation_vector,
    continuous_rotation_vector,
    rotation_error_in_frame,
    rotation_matrix,
    rotation_vector,
)
from ..simulation.loader import load_scene_model
from ..simulation.randomization.camera import (
    FrontCameraRandomizer,
    focus_on_world_x,
)
from ..simulation.randomization.light import LightRandomizer
from ..simulation.randomization.objects import (
    ObjectLayoutLimits,
    ObjectLayoutRandomizer,
)
from ..simulation.randomization.table import TableRandomizer
from ..reachability.layout import apply_training_workspace_boundary
from ..simulation.robot import (
    configure_contact_solver,
    configure_gripper,
    ee_pose,
    find_handles,
    set_gripper_fully_open,
    set_home,
)
from ..simulation.robots import dataset_joint_state, get_robot_spec
from ..simulation.scenes import SceneManager
from ..tasks import create_task_evaluator, registered_tasks
from ..tasks.catalog import (
    BLOCK_TO_PLATE_TASK,
    pot_lid_task_variant_index,
)
from ..tasks.phases import (
    ManipulationPhase,
    PhaseClassifier,
    scripted_manipulation_phase,
)
from ..tasks.joint_safety import trajectory_controller_handles
from ..tasks.planning.presets import (
    compile_task_actions,
    PresetTaskExecutor,
)
from ..tolerance.annotations import box_tolerance_frame
from ..tolerance.context import resolve_task_tolerance_context
from ..tolerance.runtime import (
    advance_reference_pose,
    rebase_rotation_subtask,
    solve_stage_relative_target,
)
from ..tolerance.state import RotationalToleranceState
from ..tolerance.release_state import RotationReleaseState
from .intervention import (
    apply_counterfactual_action_interventions,
    CounterfactualPlan,
    build_counterfactual_plan,
    build_joint_counterfactual_plan,
)
from .kinematic import TrajectoryKinematicMetrics
from .video import CounterfactualDatasetVideoRecorder, CounterfactualVideoRecorder


_SETTLE_TIME_S = 1.0
_FINAL_EVALUATION_HOLD_FRAMES = 2
_JOINT_LIMIT_DIAGNOSTIC_MARGIN_RAD = 1.0e-5
_STAGNATION_WINDOW_FRAMES = 15
_STAGNATION_JOINT_MOVEMENT_RAD = 1.0e-4
_STAGNATION_POSITION_ERROR_M = 0.01
_STAGNATION_ROTATION_ERROR_RAD = 0.10
_IK_FAILURE_WINDOW_FRAMES = 20
_IK_FAILURE_GRADIENT_NORM = 1.0e-3
_RELAXED_FINGER_COLLISION_MAX_NORMAL_FORCE_N = 45.0
_ROBOTIQ_RELAXED_FINGER_COLLISION_MAX_NORMAL_FORCE_N = 60.0
_RELAXED_FINGER_COLLISION_MAX_PENETRATION_M = 0.001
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
    trust_region=1.0,
)

# Reference transport and multi-subtask planning are trajectory semantics;
# records produced by the former fixed-offset/deferred-replan path must not be
# reused by the current controller.
COUNTERFACTUAL_CACHE_VERSION = 48


@dataclass(frozen=True)
class CounterfactualTrialSpec:
    scene: str = "Blocks"
    task: str = BLOCK_TO_PLATE_TASK
    robot_uid: str = "panda"
    seed: int = 0
    # Environment interference follows the source dataset's per-episode
    # routing.  Keeping this separate from ``seed`` preserves object-layout
    # randomization for every episode while allowing nominal environments to
    # remain cache-compatible with older trials.
    environment_seed: int = -1
    environment_randomization_probability: float = 0.0
    workspace_boundary: bool = False
    workspace_boundary_distance_min: float = 0.9
    workspace_boundary_distance_max: float = 2.0
    workspace_boundary_map_directory: str | None = None
    # Lock a source dataset's single allowed object variant during replay.
    # None preserves the existing seed-selected behavior.
    scene_variant_index: int | None = None
    trajectory_revision: int = 0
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
    # Numerical backend for the SQP-specific/release controller family.
    # Kept separate from controller_mode so historical experiment semantics
    # and serialized trial specs remain stable.
    sqp_backend: str = "constrained_sqp"
    # ``simulation`` is the historical closed-loop task rollout.  ``kinematic``
    # runs the same stage-local counterfactual over FK/IK only: no physics
    # stepping and no object/environment task evaluator.
    execution_mode: str = "simulation"
    # Release every enabled stable-stage rotation axis without a finite wall.
    # This is an experiment-only mode; normal UI/dataset tolerances remain
    # bounded by their configured directional limits.
    sqp_unbounded_rotation: bool = False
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
    sqp_loss_profile: str = "ranged"
    sqp_loss_weights: tuple[float, float, float] = (1.0, 0.0, 0.1)
    sqp_conditioning_eta_low: float = 0.05
    sqp_conditioning_eta_high: float = 0.10
    sqp_conditioning_sigma_epsilon: float = 1.0e-12
    sqp_conditioning_fd_relative_step: float = 1.0e-5
    # Zero disables the wall-clock deadline, matching offline dataset runs.
    # A positive value reproduces the real-time UI budget.
    sqp_max_time_s: float = 0.0
    ipopt_max_iterations: int = 20
    sqp_trust_region: float = 1.0
    sqp_hessian_mode: str = "profile"
    sqp_fixed_hessian_scale: float = 2.0
    sqp_diagnose_conditioning_gradient: bool = False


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
    evaluation: dict[str, Any]
    domain_randomization: dict[str, Any] = field(default_factory=dict)
    hard_failure_reasons: tuple[str, ...] = ()
    trajectory_kinematics: dict[str, Any] = field(default_factory=dict)
    dataset_trajectory: tuple[dict[str, Any], ...] = ()
    dataset_source_frame_count: int = 0

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["spec"] = asdict(self.spec)
        if not self.dataset_trajectory:
            payload.pop("dataset_trajectory", None)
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
        self._minimum_q: np.ndarray | None = None
        self._maximum_q: np.ndarray | None = None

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
        self._minimum_q = (
            q.copy() if self._minimum_q is None else np.minimum(self._minimum_q, q)
        )
        self._maximum_q = (
            q.copy() if self._maximum_q is None else np.maximum(self._maximum_q, q)
        )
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

    def joint_position_extrema_deg(self) -> dict[str, list[float]]:
        if self._minimum_q is None or self._maximum_q is None:
            return {"minimum": [], "maximum": []}
        return {
            "minimum": [float(value) for value in np.degrees(self._minimum_q)],
            "maximum": [float(value) for value in np.degrees(self._maximum_q)],
        }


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
    *,
    kinematic_only: bool = False,
) -> tuple[
    mujoco.MjModel,
    mujoco.MjData,
    Any,
    CounterfactualPlan,
    PresetTaskExecutor,
    dict[str, Any],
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

    work_surface_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "work_surface",
    )
    if work_surface_id < 0:
        raise RuntimeError("Counterfactual scene is missing work_surface")
    table_pose = TableRandomizer(model.body_pos[work_surface_id]).sample(
        spec.environment_seed,
    )
    model.body_pos[work_surface_id] = table_pose.position
    scene_manager.set_workspace_offset(data, table_pose.offset)

    layout = ObjectLayoutRandomizer(
        model,
        scene_manager,
        limits=ObjectLayoutLimits(
            minimum_clearance_m=spec.object_clearance_m,
        ),
    ).apply(
        data,
        spec.seed,
        variant_index=(
            spec.scene_variant_index
            if spec.scene_variant_index is not None
            else pot_lid_task_variant_index(spec.task)
        ),
    )
    boundary_layout = None
    if spec.workspace_boundary:
        boundary_layout = apply_training_workspace_boundary(
            model,
            data,
            scene_manager,
            handles,
            spec.task,
            "pre_boundary",
            spec.seed,
            distance_factor_lower=spec.workspace_boundary_distance_min,
            distance_factor_upper=spec.workspace_boundary_distance_max,
            map_directory=(
                None
                if spec.workspace_boundary_map_directory is None
                else Path(spec.workspace_boundary_map_directory)
            ),
        )

    front_camera_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view",
    )
    camera_pose = None
    if front_camera_id >= 0:
        front_base_position = model.cam_pos[front_camera_id].copy()
        front_base_quaternion = model.cam_quat[front_camera_id].copy()
        front_focus = focus_on_world_x(
            front_base_position,
            front_base_quaternion,
            float(model.body_pos[work_surface_id, 0]),
        )
        camera_pose = FrontCameraRandomizer(
            front_base_position,
            front_base_quaternion,
            front_focus,
        ).sample(spec.environment_seed)
        model.cam_pos[front_camera_id] = camera_pose.position
        model.cam_quat[front_camera_id] = camera_pose.quaternion

    light_randomizer = LightRandomizer(model)
    lighting = light_randomizer.sample(spec.environment_seed)
    light_randomizer.apply(model, lighting)
    set_gripper_fully_open(model, data, handles)
    # Kinematic annotation deliberately has no dynamics/physics phase.  The
    # planner only needs a forward-kinematic scene snapshot to derive the same
    # scripted frames used by the normal counterfactual path.
    if not kinematic_only:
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
    environment = {
        "seed_routing": {
            "episode_seed": int(spec.seed),
            "environment_randomization_enabled": spec.environment_seed != -1,
            "environment_randomization_probability": (
                spec.environment_randomization_probability
            ),
            "environment_seed": int(spec.environment_seed),
            "table_seed": int(spec.environment_seed),
            "front_camera_seed": int(spec.environment_seed),
            "lighting_seed": int(spec.environment_seed),
            "object_layout_seed": int(spec.seed),
        },
        "table_offset_m": table_pose.offset.tolist(),
        "front_camera_local_translation_m": (
            [0.0, 0.0, 0.0]
            if camera_pose is None else camera_pose.local_translation.tolist()
        ),
        "front_camera_local_angles_deg": (
            [0.0, 0.0, 0.0]
            if camera_pose is None else camera_pose.local_angles_deg.tolist()
        ),
        "lighting_brightness": lighting.brightness.tolist(),
        "object_layout_seed": int(spec.seed),
        "object_layout_placement_count": len(layout.placements),
        "active_scene_bodies": list(scene_manager.active_body_names),
        "active_geometry_color": scene_manager.active_geometry_color_name,
        "reachability_guided_layout": boundary_layout,
    }
    return model, data, handles, plan, executor, environment


def _run_kinematic_only_trial(
    spec: CounterfactualTrialSpec,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: Any,
    plan: CounterfactualPlan,
    executor: PresetTaskExecutor,
    environment: dict[str, Any],
) -> CounterfactualTrialResult:
    """Evaluate a counterfactual without dynamics or task interaction.

    The scripted frames and stage-local intervention are identical to the
    normal runner.  Only the arm's bounded IK, FK, joint limits and
    robot-vs-robot contacts participate in the result.  In particular, no
    evaluator is constructed and ``mj_step`` is never called here.
    """
    robot = handles.spec
    target = TargetPose(*ee_pose(data, handles))
    actions = compile_task_actions(plan.frames, target.position, target.rotation)
    actions, interventions = apply_counterfactual_action_interventions(
        actions, target.rotation, plan.interventions,
    )
    if interventions:
        plan = replace(
            plan,
            counterfactual_target_rotation=interventions[-1].counterfactual_target_rotation.copy(),
            interventions=interventions,
        )
    controller_handles = trajectory_controller_handles(handles, spec.scene)
    ik = RangedIK(
        model,
        controller_handles,
        OptimizerSettings(max_iterations=24, max_time_s=float("inf")),
        ObjectiveSettings.reference_defaults(),
    )
    q = data.qpos[handles.qpos_ids].copy()
    active_dofs = np.ones(6, dtype=bool)
    recorder = _TrajectoryRecorder()
    hard_failures: list[str] = []
    target_error_deg = float("inf")
    max_position_error = 0.0
    max_rotation_error = 0.0
    executed = 0
    nominal_position = target.position.copy()
    nominal_rotation = target.rotation.copy()
    nominal_target = TargetPose(nominal_position, nominal_rotation)
    robot_bodies = _robot_body_ids(model, handles.spec.base_body)
    for frame_index, action in enumerate(actions[:spec.maximum_frames]):
        delta = np.asarray(action.value[:6], dtype=float)
        target.position = target.position + delta[:3]
        target.rotation = rotation_matrix(delta[3:6]) @ target.rotation
        data.qpos[handles.qpos_ids] = q
        mujoco.mj_forward(model, data)
        try:
            q_next, diagnostics = ik.solve(data, target, active_dofs)
        except (FloatingPointError, ValueError, RuntimeError) as error:
            hard_failures.append(f"ik_exception:{type(error).__name__}")
            break
        q_next = np.asarray(q_next, dtype=float)
        if q_next.shape != q.shape or not np.all(np.isfinite(q_next)):
            hard_failures.append("ik_non_finite")
            break
        if np.any(q_next < handles.joint_lower - _JOINT_LIMIT_DIAGNOSTIC_MARGIN_RAD) or np.any(
            q_next > handles.joint_upper + _JOINT_LIMIT_DIAGNOSTIC_MARGIN_RAD
        ):
            hard_failures.append("joint_limit_violation")
            break
        q = np.clip(q_next, handles.joint_lower, handles.joint_upper)
        data.qpos[handles.qpos_ids] = q
        mujoco.mj_forward(model, data)
        state = ik.kinematics.evaluate(q, include_manipulability=True, include_link_points=False)
        position_error = float(np.linalg.norm(target.position - state.position))
        rotation_error = float(np.linalg.norm(rotation_vector(target.rotation.T @ state.rotation)))
        max_position_error = max(max_position_error, position_error)
        max_rotation_error = max(max_rotation_error, rotation_error)
        recorder.sample(target, state.position, state.rotation, q, state.manipulability)
        if _has_robot_self_collision(model, data, robot_bodies):
            hard_failures.append("robot_self_collision")
            break
        # A bounded IK point that cannot realize the requested frame is not
        # reachable, even though the optimizer returned a legal joint vector.
        if position_error > _STAGNATION_POSITION_ERROR_M or rotation_error > _STAGNATION_ROTATION_ERROR_RAD:
            hard_failures.append("ik_target_unreachable")
            break
        executed = frame_index + 1
        if interventions:
            for intervention in interventions:
                if frame_index == intervention.verification_index:
                    target_error_deg = min(
                        target_error_deg,
                        float(np.degrees(np.linalg.norm(
                            rotation_vector(intervention.counterfactual_target_rotation.T @ state.rotation)
                        ))),
                    )
    success = not hard_failures and executed == min(len(actions), spec.maximum_frames)
    if not np.isfinite(target_error_deg):
        target_error_deg = float(np.degrees(max_rotation_error))
    metrics = recorder.result().as_dict()
    evaluation = {
        "backend": "kinematic_only",
        "physics_steps": 0,
        "task_interaction": False,
        "objects_considered": False,
        "self_collision_scope": "robot_links_only",
        "executed_frames": executed,
        "max_position_error_m": max_position_error,
        "max_rotation_error_rad": max_rotation_error,
        "ik_converged": not bool(hard_failures),
        "trajectory_kinematics": metrics,
    }
    return CounterfactualTrialResult(
        spec=spec,
        success=success,
        task_success=success,
        target_reached=success,
        termination_reason=("kinematic_success" if success else hard_failures[0]),
        target_rotation_error_deg=float(target_error_deg),
        nominal_target_rotation_vector_base_rad=tuple(rotation_vector(nominal_rotation)),
        counterfactual_target_rotation_vector_base_rad=tuple(rotation_vector(plan.counterfactual_target_rotation)),
        tolerance_frame_rotation_vector_base_rad=tuple(rotation_vector(plan.tolerance_frame_rotation)),
        evaluation=evaluation,
        domain_randomization={"execution_mode": "kinematic", "task_interaction": False},
        hard_failure_reasons=tuple(hard_failures),
        trajectory_kinematics=metrics,
    )


def run_counterfactual_trial(
    spec: CounterfactualTrialSpec,
    *,
    video_path: Path | None = None,
    video_width: int = 640,
    video_height: int = 480,
    video_view: str = "combined",
    dataset_video_dir: Path | None = None,
    dataset_video_frame_count: int | None = None,
    dataset_video_source_indices: tuple[int, ...] | None = None,
    dataset_nominal_frames: tuple[dict[str, Any], ...] | None = None,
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
    if not 0.0 <= spec.environment_randomization_probability <= 1.0:
        raise ValueError("environment randomization probability must be in [0, 1]")
    if not (
        0.0 <= spec.workspace_boundary_distance_min
        <= spec.workspace_boundary_distance_max <= 2.0
    ):
        raise ValueError(
            "workspace-boundary factors must satisfy 0 <= min <= max <= 2",
        )
    if dataset_video_source_indices is not None and dataset_video_dir is None:
        raise ValueError(
            "dataset_video_source_indices requires dataset_video_dir",
        )
    if (
        dataset_nominal_frames is not None
        and dataset_video_source_indices is not None
        and len(dataset_nominal_frames) != len(dataset_video_source_indices)
    ):
        raise ValueError(
            "dataset_nominal_frames must match supplied source indices",
        )
    if spec.execution_mode not in ("simulation", "kinematic"):
        raise ValueError("execution_mode must be 'simulation' or 'kinematic'")
    if spec.controller_mode not in (
        "ranged",
        "kinematic",
        "sqp_specific",
        "sqp_release",
        "hybrid_stage_release",
    ):
        raise ValueError(
            "unsupported counterfactual controller_mode",
        )
    if spec.sqp_backend not in ("constrained_sqp", "ipopt"):
        raise ValueError("sqp_backend must be constrained_sqp or ipopt")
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
    sqp_loss_weights = np.asarray(spec.sqp_loss_weights, dtype=float)
    sqp_profiles = (
        "ranged",
        "delta_q_squared_only",
        "delta_q_squared_sigma_min_legacy",
        "delta_q_squared_conditioning_safeguard",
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
        or spec.sqp_loss_profile not in sqp_profiles
        or sqp_loss_weights.shape != (3,)
        or not np.all(np.isfinite(sqp_loss_weights))
        or np.any(sqp_loss_weights < 0.0)
        or not np.isfinite(spec.sqp_conditioning_eta_low)
        or not np.isfinite(spec.sqp_conditioning_eta_high)
        or not (
            0.0 <= spec.sqp_conditioning_eta_low
            < spec.sqp_conditioning_eta_high <= 1.0
        )
        or not np.isfinite(spec.sqp_conditioning_sigma_epsilon)
        or spec.sqp_conditioning_sigma_epsilon <= 0.0
        or not np.isfinite(spec.sqp_conditioning_fd_relative_step)
        or spec.sqp_conditioning_fd_relative_step <= 0.0
        or not np.isfinite(spec.sqp_max_time_s)
        or spec.sqp_max_time_s < 0.0
        or spec.ipopt_max_iterations <= 0
        or not np.isfinite(spec.sqp_trust_region)
        or spec.sqp_trust_region <= 0.0
        or spec.sqp_hessian_mode not in ("profile", "bfgs", "fixed")
        or not np.isfinite(spec.sqp_fixed_hessian_scale)
        or spec.sqp_fixed_hessian_scale <= 0.0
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
            "sqp_release", "hybrid_stage_release",
        )
        and not (
            np.any(subtask_sqp_masks) if has_subtask_release
            else np.any(sqp_masks)
        )
    ):
        raise ValueError("SQP release mode requires at least one released axis")
    if (
        spec.sqp_unbounded_rotation
        and spec.controller_mode not in (
            "sqp_release", "hybrid_stage_release",
        )
    ):
        raise ValueError(
            "Unbounded rotation requires a release controller mode",
        )

    try:
        model, data, handles, plan, executor, environment = _setup_trial(
            spec,
            kinematic_only=(
                spec.execution_mode == "kinematic"
                or spec.controller_mode == "kinematic"
            ),
        )
        if spec.execution_mode == "kinematic" or spec.controller_mode == "kinematic":
            return _run_kinematic_only_trial(
                spec, model, data, handles, plan, executor, environment,
            )
        runtime_frames = list(plan.frames)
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
        dataset_recorder = (
            CounterfactualDatasetVideoRecorder(
                model,
                dataset_video_dir,
                width=video_width,
                height=video_height,
                frame_limit=dataset_video_frame_count,
                source_frame_indices=dataset_video_source_indices,
            )
            if dataset_video_dir is not None
            else None
        )
        phase_classifier = PhaseClassifier(model, handles)
        controller_handles = trajectory_controller_handles(
            handles, spec.scene,
        )
        ranged_ik = RangedIK(
            model,
            controller_handles,
            OptimizerSettings(max_iterations=24, max_time_s=float("inf")),
            ObjectiveSettings.reference_defaults(),
        )
        sqp_ik = None
        if spec.controller_mode in (
            "sqp_specific", "sqp_release", "hybrid_stage_release",
        ):
            if spec.sqp_loss_profile == "ranged":
                sqp_settings = ObjectiveSettings.reference_defaults()
            elif spec.sqp_loss_profile == "delta_q_squared_only":
                sqp_settings = replace(
                    ObjectiveSettings.delta_q_squared_only(),
                    squared_delta_q_weight=float(sqp_loss_weights[0]),
                )
            elif spec.sqp_loss_profile == "delta_q_squared_sigma_min_legacy":
                sqp_settings = ObjectiveSettings.delta_q_squared_sigma_min_legacy(
                    motion_weight=float(sqp_loss_weights[0]),
                    acceleration_weight=float(sqp_loss_weights[1]),
                    sigma_min_weight=float(sqp_loss_weights[2]),
                )
            else:
                sqp_settings = (
                    ObjectiveSettings.delta_q_squared_conditioning_safeguard(
                        motion_weight=float(sqp_loss_weights[0]),
                        conditioning_weight=float(sqp_loss_weights[2]),
                        eta_low=float(spec.sqp_conditioning_eta_low),
                        eta_high=float(spec.sqp_conditioning_eta_high),
                        sigma_epsilon=float(
                            spec.sqp_conditioning_sigma_epsilon
                        ),
                        finite_difference_relative_step=float(
                            spec.sqp_conditioning_fd_relative_step
                        ),
                    )
                )
            sqp_ik = ConstrainedSQPIK(
                model,
                controller_handles,
                replace(
                    _COUNTERFACTUAL_SQP_SETTINGS,
                    max_time_s=(
                        float("inf")
                        if spec.sqp_max_time_s <= 0.0
                        else float(spec.sqp_max_time_s)
                    ),
                    trust_region=float(spec.sqp_trust_region),
                    hessian_mode=spec.sqp_hessian_mode,
                    fixed_hessian_scale=float(
                        spec.sqp_fixed_hessian_scale
                    ),
                ),
                sqp_settings,
                diagnose_conditioning_gradient=(
                    spec.sqp_diagnose_conditioning_gradient
                ),
            )
            if spec.sqp_loss_profile == "ranged":
                sqp_ik.set_objective_weights(sqp_objective_weights)
        target = TargetPose(*ee_pose(data, handles))
        # Keep the preset/action-integrated target independent from the
        # controller reference.  Rotational tolerance is allowed to change
        # only the latter; dataset supervision must remain the nominal pose
        # requested by the scripted action sequence.
        dataset_nominal_position = target.position.copy()
        dataset_nominal_rotation = target.rotation.copy()
        dataset_previous_nominal_rotvec = rotation_vector(target.rotation)
        dataset_previous_actual_rotvec = dataset_previous_nominal_rotvec.copy()
        actions = compile_task_actions(
            runtime_frames, target.position, target.rotation,
        )
        actions, updated_interventions = (
            apply_counterfactual_action_interventions(
                actions, target.rotation, plan.interventions,
            )
        )
        plan = replace(
            plan,
            counterfactual_target_rotation=(
                updated_interventions[-1].counterfactual_target_rotation.copy()
            ),
            interventions=updated_interventions,
        )
        result_plan = plan
        runtime_interventions = list(updated_interventions)
        joint_command = data.qpos[handles.qpos_ids].copy()
        joint_target = joint_command.copy()
        release_state = RotationReleaseState(
            rotation_for_joint=(
                None
                if sqp_ik is None
                else lambda q: sqp_ik.kinematics.evaluate(
                    q, include_manipulability=False, include_link_points=False,
                ).rotation
            ),
        )
        joint_tracker = JointReferenceTracker(
            controller_handles.joint_lower,
            controller_handles.joint_upper,
        )
        maximum_joint_tracking_error_rad = 0.0
        maximum_joint_tracking_correction_rad = 0.0
        joint_tracking_saturation_steps = 0
        sqp_conditioning_samples: list[dict[str, object]] = []
        sqp_solver_statuses: list[str] = []
        sqp_solver_elapsed_ms: list[float] = []
        sqp_solver_rejected = 0
        sqp_solver_trace: list[dict[str, Any]] = []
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
        dataset_trajectory: list[dict[str, Any]] = []
        if dataset_nominal_frames is None:
            dataset_output_indices = (
                {index: index for index in range(spec.maximum_frames)}
                if dataset_video_dir is not None else {}
            )
        elif dataset_video_source_indices is None:
            dataset_output_indices = {
                index: index for index in range(len(dataset_nominal_frames))
            }
        else:
            dataset_output_indices = {
                source_index: output_index
                for output_index, source_index in enumerate(
                    dataset_video_source_indices
                )
            }
        hard_failure_reasons: list[str] = []
        hard_failure_details: list[dict[str, Any]] = []
        phase_upright_angles: dict[str, list[float]] = {}
        joint_limit_diagnostics: dict[tuple[int, str], dict[str, Any]] = {}
        active_dofs = np.ones(6, dtype=bool)
        target_errors_deg = {
            intervention.stage: float("inf")
            for intervention in runtime_interventions
        }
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
        if spec.sqp_unbounded_rotation:
            sqp_negative_rad = np.where(
                sqp_masks_array, np.inf, sqp_negative_rad,
            )
            sqp_positive_rad = np.where(
                sqp_masks_array, np.inf, sqp_positive_rad,
            )
        if has_subtask_release:
            sqp_subtask_masks_array = subtask_sqp_masks.astype(bool)
            sqp_subtask_negative_rad = np.radians(
                subtask_sqp_negative_deg,
            )
            sqp_subtask_positive_rad = np.radians(
                subtask_sqp_positive_deg,
            )
            if spec.sqp_unbounded_rotation:
                sqp_subtask_negative_rad = np.where(
                    sqp_subtask_masks_array,
                    np.inf,
                    sqp_subtask_negative_rad,
                )
                sqp_subtask_positive_rad = np.where(
                    sqp_subtask_masks_array,
                    np.inf,
                    sqp_subtask_positive_rad,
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
        previous_subtask_index = 0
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
                stage_key=("postgrasp", 0),
            )
            rotational_tolerance.configure_stage(
                int(ManipulationPhase.PREGRASP),
                resolved_tolerance.pregrasp.target_rotation,
                resolved_tolerance.pregrasp.tolerance_frame,
                pre_limits,
                negative_limits=initial_negative[0],
                positive_limits=initial_positive[0],
                stage_key=("pregrasp", 0),
            )
            rotational_tolerance.ranged = initial_masks[0].copy()
            if sqp_ik is not None:
                release_state.begin_stage(
                    ("pregrasp", 0),
                    optimized_rotation=release_state.rotation_for_joint(joint_target),
                    nominal_rotation=target.rotation,
                )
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
        sqp_stage_final_release = [
            {
                stage: np.zeros(3)
                for stage in ("pregrasp", "postgrasp")
            }
            for _ in range(release_subtask_count)
        ]
        sqp_stage_release_sample_counts = [
            {
                stage: 0
                for stage in (
                    "pregrasp", "grasp", "postgrasp", "release",
                )
            }
            for _ in range(release_subtask_count)
        ]

        executed_frames = 0
        try:
            for frame_index in range(spec.maximum_frames):
                if frame_index >= (
                    len(runtime_frames) + _FINAL_EVALUATION_HOLD_FRAMES
                ):
                    break
                frame = (
                    runtime_frames[frame_index]
                    if frame_index < len(runtime_frames)
                    else runtime_frames[-1]
                )
                dataset_output_index = dataset_output_indices.get(frame_index)
                dataset_observation = None
                if dataset_output_index is not None:
                    observed_position, observed_rotation = ee_pose(data, handles)
                    dataset_observation = {
                        "position": observed_position.copy(),
                        "rotation": observed_rotation.copy(),
                        "qpos": data.qpos[handles.qpos_ids].copy(),
                        "qvel": data.qvel[handles.dof_ids].copy(),
                        "fingers": phase_classifier.finger_positions(data).copy(),
                        "phase": active_phase.key,
                        "subtask_index": int(phase_classifier.subtask_index),
                    }
                # Dataset observations are captured before applying this
                # frame's action, matching the causal convention used by the
                # normal dataset collector.
                if dataset_recorder is not None:
                    dataset_recorder.capture(data)
                if (
                    rotational_tolerance is not None
                    and active_phase is not previous_phase
                ):
                    current_subtask_index = int(
                        phase_classifier.subtask_index
                    )
                    new_subtask = (
                        current_subtask_index != previous_subtask_index
                    )
                    resolved_subtask = resolved_tolerance.subtask(
                        current_subtask_index,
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
                            negative_limits=(
                                active_subtask_negative[stage_index]
                            ),
                            positive_limits=(
                                active_subtask_positive[stage_index]
                            ),
                            stage_key=(
                                active_phase.key,
                                int(phase_classifier.subtask_index),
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
                    if sqp_ik is not None:
                        handoff_state = sqp_ik.kinematics.evaluate(
                            joint_target,
                            include_manipulability=False,
                            include_link_points=False,
                        )
                        stage_key = (
                            active_phase.key,
                            current_subtask_index,
                        )
                        if new_subtask:
                            rebase_rotation_subtask(
                                target,
                                rotational_tolerance,
                                release_state,
                                stage_key=stage_key,
                                accepted_rotation=handoff_state.rotation,
                            )
                        else:
                            release_state.begin_stage(
                                stage_key,
                                optimized_rotation=handoff_state.rotation,
                                nominal_rotation=target.rotation,
                            )
                        instantaneous_rotation_target = (
                            handoff_state.rotation.copy()
                        )
                    previous_phase = active_phase
                    previous_subtask_index = current_subtask_index

                action = None
                if frame_index < len(actions):
                    action = actions[frame_index]
                    (
                        dataset_nominal_position,
                        dataset_nominal_rotation,
                    ) = advance_reference_pose(
                        dataset_nominal_position,
                        dataset_nominal_rotation,
                        action.value,
                    )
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
                use_rotation_runtime = rotational_tolerance is not None
                if use_rotation_runtime:
                    assert rotational_tolerance is not None
                    assert sqp_ik is not None
                    controller = sqp_ik
                    assert release_state.stage_key is not None
                    (
                        joint_target,
                        diagnostics,
                        _,
                        release_mask,
                        release_step,
                    ) = solve_stage_relative_target(
                        controller,
                        data,
                        target,
                        rotational_tolerance,
                        release_state,
                        active_dofs,
                        solver_backend=spec.sqp_backend,
                        ipopt_settings=IpoptSettings(
                            max_iterations=spec.ipopt_max_iterations,
                            max_cpu_time_s=(
                                1.0e6
                                if spec.sqp_max_time_s <= 0.0
                                else float(spec.sqp_max_time_s)
                            ),
                        ),
                    )
                    optimized_state = controller.kinematics.evaluate(
                        joint_target,
                        include_manipulability=True,
                        include_link_points=False,
                    )
                    instantaneous_rotation_target = (
                        release_state.accepted_rotation.copy()
                    )
                    sqp_solver_statuses.append(str(diagnostics.status))
                    sqp_solver_elapsed_ms.append(float(diagnostics.elapsed_ms))
                    if spec.sqp_diagnose_conditioning_gradient:
                        sqp_solver_trace.append({
                            "frame": int(frame_index),
                            "phase": int(active_phase),
                            "phase_name": active_phase.key,
                            "subtask_index": int(
                                phase_classifier.subtask_index
                            ),
                            "status": str(diagnostics.status),
                            "publishable": bool(diagnostics.feasible),
                            "consecutive_failures": int(
                                diagnostics.consecutive_failures
                            ),
                            "converged": bool(diagnostics.converged),
                            "iterations": int(diagnostics.iterations),
                            "optimality": float(diagnostics.optimality),
                            "elapsed_ms": float(diagnostics.elapsed_ms),
                            "position_residual": float(
                                diagnostics.position_residual
                            ),
                            "rotation_residual": float(
                                diagnostics.strict_rotation_residual
                            ),
                            "effective_constraint_violation": float(
                                diagnostics.effective_constraint_violation
                            ),
                            "inverse_condition_index": float(
                                diagnostics
                                .conditioning_diagnostic_inverse_condition_index
                                if diagnostics
                                .conditioning_diagnostic_inverse_condition_index
                                is not None
                                else diagnostics.inverse_condition_index
                            ),
                            "sigma_min_gap_normalized": float(
                                diagnostics
                                .conditioning_diagnostic_sigma_min_gap_normalized
                                if diagnostics
                                .conditioning_diagnostic_sigma_min_gap_normalized
                                is not None
                                else diagnostics.sigma_min_gap_normalized
                            ),
                            "conditioning_gradient_norm": (
                                diagnostics.conditioning_gradient_norm
                            ),
                            "gradient_relative_error_half_step": (
                                diagnostics
                                .conditioning_gradient_relative_error_half_step
                            ),
                            "gradient_relative_error_double_step": (
                                diagnostics
                                .conditioning_gradient_relative_error_double_step
                            ),
                            "gradient_cosine_half_step": (
                                diagnostics
                                .conditioning_gradient_cosine_half_step
                            ),
                            "gradient_cosine_double_step": (
                                diagnostics
                                .conditioning_gradient_cosine_double_step
                            ),
                        })
                    if not diagnostics.feasible:
                        sqp_solver_rejected += 1
                    else:
                        sqp_conditioning_samples.append({
                            "sigma_min_raw": float(diagnostics.sigma_min_raw),
                            "sigma_min_normalized": float(
                                diagnostics.sigma_min_normalized
                            ),
                            "sigma_max_normalized": float(
                                diagnostics.sigma_max_normalized
                            ),
                            "sigma_min_gap_normalized": float(
                                diagnostics.sigma_min_gap_normalized
                            ),
                            "inverse_condition_index": float(
                                diagnostics.inverse_condition_index
                            ),
                            "conditioning_penalty": float(
                                diagnostics.conditioning_penalty
                            ),
                            "conditioning_activation": float(
                                diagnostics.conditioning_activation
                            ),
                            "conditioning_region": (
                                diagnostics.conditioning_region
                            ),
                            "conditioning_active": bool(
                                diagnostics.conditioning_active
                            ),
                        })
                    if (
                        diagnostics.consecutive_failures
                        >= MAX_CONSECUTIVE_SOLVER_FAILURES
                    ):
                        hard_failure_reasons.append("optimizer_failure")
                        hard_failure_details.append({
                            "frame": int(frame_index),
                            "phase": active_phase.key,
                            "subtask_index": int(
                                phase_classifier.subtask_index
                            ),
                            "status": str(diagnostics.status),
                            "consecutive_failures": int(
                                diagnostics.consecutive_failures
                            ),
                        })
                        break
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

                if dataset_output_index is not None:
                    assert dataset_observation is not None
                    nominal_frame = (
                        None
                        if dataset_nominal_frames is None
                        else dataset_nominal_frames[dataset_output_index]
                    )
                    if nominal_frame is None:
                        nominal_rotvec = continuous_rotation_vector(
                            dataset_nominal_rotation,
                            dataset_previous_nominal_rotvec,
                        )
                        actual_rotvec = continuous_rotation_vector(
                            dataset_observation["rotation"],
                            dataset_previous_actual_rotvec,
                            reference=nominal_rotvec,
                            reference_weight=0.7,
                        )
                        nominal_target = {
                            "position_m": dataset_nominal_position.tolist(),
                            "rotation_vector_base_rad": nominal_rotvec.tolist(),
                        }
                        dataset_previous_nominal_rotvec = nominal_rotvec.copy()
                        dataset_previous_actual_rotvec = actual_rotvec.copy()
                    else:
                        nominal_target = nominal_frame.get(
                            "nominal_target_pose", {},
                        )
                        nominal_rotvec = np.asarray(
                            nominal_target.get(
                                "rotation_vector_base_rad",
                                canonical_rotation_vector(target.rotation),
                            ),
                            dtype=float,
                        )
                        actual_rotvec = continuous_rotation_vector(
                            dataset_observation["rotation"],
                            np.asarray(
                                nominal_frame["ee_state"][
                                    "rotation_vector_base_rad"
                                ],
                                dtype=float,
                            ),
                            reference=nominal_rotvec,
                            reference_weight=0.7,
                        )
                    controller_rotvec = continuous_rotation_vector(
                        target.rotation,
                        nominal_rotvec,
                        reference=nominal_rotvec,
                        reference_weight=1.0,
                    )
                    output_frame: dict[str, Any] = {
                        "index": dataset_output_index,
                        "time_s": dataset_output_index * TELEOP_DT,
                        "video_frame_index": dataset_output_index,
                        "joint_state": {
                            "position_rad": dataset_joint_state(
                                dataset_observation["qpos"], robot,
                            ).tolist(),
                            "velocity_rad_s": dataset_joint_state(
                                dataset_observation["qvel"], robot,
                            ).tolist(),
                        },
                        "ee_state": {
                            "position_m": dataset_observation[
                                "position"
                            ].tolist(),
                            "rotation_vector_base_rad": actual_rotvec.tolist(),
                        },
                        "gripper_state": {
                            "finger_positions_m": dataset_observation[
                                "fingers"
                            ].tolist(),
                            "aperture_m": float(np.sum(
                                dataset_observation["fingers"],
                            )),
                        },
                        # Record the preset Cartesian command before SQP. The
                        # optimizer may realize legal tolerance release in
                        # joint space, but that release never enters action.
                        "action": (
                            action.value.tolist()
                            if action is not None
                            else [
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                1.0 if gripper_closed else -1.0,
                            ]
                        ),
                        "phase": dataset_observation["phase"],
                        "subtask_index": dataset_observation["subtask_index"],
                        "nominal_target_pose": nominal_target,
                        "controller_target_pose": {
                            "position_m": target.position.tolist(),
                            "rotation_vector_base_rad": controller_rotvec.tolist(),
                        },
                        "optimizer": {
                            "iterations": int(diagnostics.iterations),
                            "cost": float(diagnostics.cost),
                        },
                        "observation_variant": (
                            "sqp_tolerance_release"
                            if spec.controller_mode == "sqp_release"
                            else "nominal_sqp_specific"
                        ),
                    }
                    if (
                        nominal_frame is not None
                        and "stage_annotation_id" in nominal_frame
                    ):
                        output_frame["stage_annotation_id"] = nominal_frame[
                            "stage_annotation_id"
                        ]
                    dataset_trajectory.append(output_frame)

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
                            data.qvel[handles.dof_ids],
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
                    if evaluator.should_abort:
                        collision = getattr(evaluator, "collision", None)
                        hard_failure_reasons.append(
                            str(getattr(
                                collision,
                                "category",
                                "robot_safety_collision",
                            ))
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
                target_body = getattr(evaluator, "target_body", None)
                if target_body is not None:
                    bottle_axis = data.xmat[int(target_body)].reshape(3, 3)[:, 2]
                    phase_upright_angles.setdefault(active_phase.key, []).append(
                        float(np.arccos(np.clip(bottle_axis[2], -1.0, 1.0)))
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
                    phase_sample_subtask_index = min(
                        max(int(phase_classifier.subtask_index), 0),
                        release_subtask_count - 1,
                    )
                    sqp_stage_release_sample_counts[
                        phase_sample_subtask_index
                    ][active_phase.key] += 1
                    # Physical FK lag and contact disturbance are not
                    # tolerance release; telemetry follows the last accepted
                    # optimizer rotation in this cycle's frozen chart.
                    tolerance_aware_rotation_error = float(np.linalg.norm(
                        rotation_vector(target.rotation.T @ actual_rotation),
                    ))
                    if sqp_stage is not None:
                        assert rotational_tolerance is not None
                        assert release_step is not None
                        accepted_candidate = release_state.candidate(
                            release_state.accepted_rotation,
                            release_step,
                        )
                        current_release = (
                            accepted_candidate.stage_relative_tolerance_release_rad
                        )
                        release_subtask_index = min(
                            max(int(phase_classifier.subtask_index), 0),
                            release_subtask_count - 1,
                        )
                        extrema = sqp_stage_release_extrema[
                            release_subtask_index
                        ][sqp_stage]
                        extrema["negative"] = np.maximum(
                            extrema["negative"],
                            np.maximum(-current_release, 0.0),
                        )
                        extrema["positive"] = np.maximum(
                            extrema["positive"],
                            np.maximum(current_release, 0.0),
                        )
                        sqp_stage_final_release[
                            release_subtask_index
                        ][sqp_stage] = current_release.copy()
                        endpoint_index = (
                            plan.pregrasp_endpoint_index
                            if sqp_stage == "pregrasp"
                            else plan.postgrasp_endpoint_index
                        )
                        if frame_index == endpoint_index:
                            sqp_endpoint_release[sqp_stage] = (
                                current_release.copy()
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

                position_error = float(np.linalg.norm(
                    target.position - actual_position,
                ))
                rotation_error = float(np.linalg.norm(
                    rotation_vector(target.rotation.T @ actual_rotation),
                ))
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
                    phase_override=scripted_manipulation_phase(
                        frame.phase,
                        gripper_closed,
                        active_phase,
                        has_future_grasp=any(
                            future.gripper_closed
                            for future in runtime_frames[
                                min(frame_index + 1, len(runtime_frames)):
                            ]
                        ),
                    ),
                )
                active_phase = phase_observation.phase
                if evaluator.should_abort:
                    break
        finally:
            if recorder is not None:
                recorder.close()
            if dataset_recorder is not None:
                dataset_recorder.close()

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
        evaluation["orientation_reference"] = {
            "mode": (
                "stage_relative_release"
                if rotational_tolerance is not None
                else "not_applicable"
            ),
        }
        evaluation["counterfactual_intervention"] = {
            "mode": "stage_local_action_injection",
            "nominal_actions_preserved_outside_stage": True,
        }
        evaluation["executed_frames"] = int(executed_frames)
        if spec.controller_mode != "ranged":
            evaluation["sqp_loss_profile"] = spec.sqp_loss_profile
            evaluation["sqp_loss_weights"] = list(spec.sqp_loss_weights)
            evaluation["sqp_hessian"] = {
                "policy": spec.sqp_hessian_mode,
                "mode": sqp_ik.solver.settings.hessian_mode,
                "fixed_scale": float(
                    sqp_ik.solver.settings.fixed_hessian_scale
                ),
            }
            status_counts = {
                status: sqp_solver_statuses.count(status)
                for status in sorted(set(sqp_solver_statuses))
            }
            evaluation["sqp_solver"] = {
                "cycles": len(sqp_solver_statuses),
                "accepted_cycles": (
                    len(sqp_solver_statuses) - sqp_solver_rejected
                ),
                "rejected_cycles": sqp_solver_rejected,
                "status_counts": status_counts,
                "maximum_elapsed_ms": (
                    max(sqp_solver_elapsed_ms)
                    if sqp_solver_elapsed_ms else 0.0
                ),
                "mean_elapsed_ms": (
                    float(np.mean(sqp_solver_elapsed_ms))
                    if sqp_solver_elapsed_ms else 0.0
                ),
                "time_budget_ms": (
                    None
                    if spec.sqp_max_time_s <= 0.0
                    else 1000.0 * spec.sqp_max_time_s
                ),
            }
            if sqp_solver_trace:
                evaluation["sqp_solver_trace"] = sqp_solver_trace
            if sqp_conditioning_samples:
                eta = np.asarray([
                    sample["inverse_condition_index"]
                    for sample in sqp_conditioning_samples
                ], dtype=float)
                raw = np.asarray([
                    sample["sigma_min_raw"]
                    for sample in sqp_conditioning_samples
                ], dtype=float)
                normalized = np.asarray([
                    sample["sigma_min_normalized"]
                    for sample in sqp_conditioning_samples
                ], dtype=float)
                penalties = np.asarray([
                    sample["conditioning_penalty"]
                    for sample in sqp_conditioning_samples
                ], dtype=float)
                active = np.asarray([
                    sample["conditioning_active"]
                    for sample in sqp_conditioning_samples
                ], dtype=bool)
                activation = np.asarray([
                    sample["conditioning_activation"]
                    for sample in sqp_conditioning_samples
                ], dtype=float)
                regions = np.asarray([
                    sample["conditioning_region"]
                    for sample in sqp_conditioning_samples
                ], dtype=object)
                evaluation["sqp_conditioning"] = {
                    "samples": int(eta.size),
                    "minimum_inverse_condition_index": float(np.min(eta)),
                    "mean_inverse_condition_index": float(np.mean(eta)),
                    "fraction_below_eta_high": float(np.mean(
                        eta < spec.sqp_conditioning_eta_high
                    )),
                    "minimum_sigma_min_raw": float(np.min(raw)),
                    "minimum_sigma_min_normalized": float(
                        np.min(normalized)
                    ),
                    "maximum_conditioning_penalty": float(
                        np.max(penalties)
                    ),
                    "active_fraction": float(np.mean(active)),
                    "mean_activation": float(np.mean(activation)),
                    "healthy_fraction": float(np.mean(
                        regions == "healthy"
                    )),
                    "transition_fraction": float(np.mean(
                        regions == "transition"
                    )),
                    "critical_fraction": float(np.mean(
                        regions == "critical"
                    )),
                    "eta_low": float(spec.sqp_conditioning_eta_low),
                    "eta_high": float(spec.sqp_conditioning_eta_high),
                    "eta_target": float(spec.sqp_conditioning_eta_high),
                }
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
            evaluation["optimizer_backend"] = (
                spec.sqp_backend
                if spec.controller_mode != "ranged"
                else "ranged"
            )
            evaluation["sqp_unbounded_rotation"] = bool(
                spec.sqp_unbounded_rotation,
            )
            evaluation["sqp_stage_rotation_masks"] = (
                sqp_masks_array.astype(int).tolist()
            )
            evaluation["sqp_symmetric_limits_deg"] = list(
                spec.sqp_symmetric_limits_deg,
            )
            evaluation["sqp_stage_negative_limits_deg"] = (
                [
                    [
                        None if not np.isfinite(value) else float(value)
                        for value in row
                    ]
                    for row in np.degrees(sqp_negative_rad)
                ]
            )
            evaluation["sqp_stage_positive_limits_deg"] = (
                [
                    [
                        None if not np.isfinite(value) else float(value)
                        for value in row
                    ]
                    for row in np.degrees(sqp_positive_rad)
                ]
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
            evaluation["sqp_subtask_stage_final_release_deg"] = [
                {
                    "subtask_index": subtask_index,
                    **{
                        stage: np.degrees(values).tolist()
                        for stage, values in stages.items()
                    },
                }
                for subtask_index, stages in enumerate(
                    sqp_stage_final_release
                )
            ]
            evaluation["sqp_subtask_stage_release_sample_counts"] = [
                {
                    "subtask_index": subtask_index,
                    **counts,
                }
                for subtask_index, counts in enumerate(
                    sqp_stage_release_sample_counts
                )
            ]
            evaluation["sqp_release_measurement"] = (
                "running positive and negative extrema of the optimizer-owned "
                "stage-relative SO(3) release on every released axis; "
                "physical FK lag and contact disturbance are excluded"
            )
            evaluation["sqp_release_signs"] = release_signs
            evaluation["sqp_zero_release_fallback_axes"] = fallback_axes
        trajectory = trajectory_recorder.result()
        optimized_trajectory = optimized_trajectory_recorder.result()
        evaluation["trajectory_kinematics"] = trajectory.as_dict()
        evaluation["optimized_10hz_trajectory_kinematics"] = (
            optimized_trajectory.as_dict()
        )
        evaluation["joint_position_extrema_deg"] = (
            trajectory_recorder.joint_position_extrema_deg()
        )
        evaluation["optimized_joint_position_extrema_deg"] = (
            optimized_trajectory_recorder.joint_position_extrema_deg()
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
            "controller": "decoupled_bounded_leaky_pid_outer_loop",
            "reference_source": (
                "unmodified RangedIK/SQP joint reference"
            ),
            "maximum_error_rad": maximum_joint_tracking_error_rad,
            "maximum_correction_rad": (
                maximum_joint_tracking_correction_rad
            ),
            "saturation_steps": joint_tracking_saturation_steps,
        }
        evaluation["trajectory_planning_policy"] = (
            "all subtask frames and actions are fixed before execution; "
            "realized tolerance release does not trigger replanning"
        )
        evaluation["rotation_error_metric"] = (
            "actual EE tracking residual to the UI-projected legal rotation "
            "target; legal fixed-stage tolerance release is excluded"
        )
        evaluation["collision_policy"] = {
            "prohibited": [
                "robot_table_collision",
                "robot_self_collision",
            ],
            "penetration_tolerance_m": 0.003,
        }
        evaluation["hard_failure_reasons"] = list(hard_failure_reasons)
        evaluation["hard_failure_details"] = hard_failure_details
        evaluation["phase_upright_angles_deg"] = {
            phase: [float(np.degrees(value)) for value in values]
            for phase, values in phase_upright_angles.items()
        }
        evaluation["joint_limit_policy"] = (
            "diagnostic_only; reaching or slightly exceeding a joint limit "
            "does not fail or terminate the rollout"
        )
        evaluation["joint_limit_diagnostics"] = [
            joint_limit_diagnostics[key]
            for key in sorted(joint_limit_diagnostics)
        ]
        evaluation["hard_failure_thresholds"] = {
            "robot_collision_penetration_tolerance_m": 0.003,
        }
        task_success = bool(evaluation["success"]) and not hard_failure_reasons
        if spec.controller_mode in (
            "sqp_specific", "sqp_release",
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
            evaluation=evaluation,
            domain_randomization=environment,
            hard_failure_reasons=tuple(hard_failure_reasons),
            trajectory_kinematics=trajectory.as_dict(),
            dataset_trajectory=tuple(dataset_trajectory),
            dataset_source_frame_count=(
                dataset_recorder.source_frame_index
                if dataset_recorder is not None
                else 0
            ),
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
            evaluation={
                "error": str(error),
                "hard_failure_reasons": ["ik_or_runner_exception"],
            },
            domain_randomization={},
            hard_failure_reasons=("ik_or_runner_exception",),
            trajectory_kinematics={},
        )
