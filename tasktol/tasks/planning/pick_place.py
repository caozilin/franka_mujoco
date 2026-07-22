"""Minimal pick skills and the shared plate-placement skill used by Blocks."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from ...geometry import axis_angle_matrix, rotation_vector
from .types import MotionLimits, TaskFrame


_HEIGHT_RANDOMIZATION_STREAM = 0x5441534B48454947  # "TASKHEIG"
_APPROACH_RANDOMIZATION_STREAM = 0x415050524F414348  # "APPROACH"
_SPEED_RANDOMIZATION_STREAM = 0x4D4F54494F4E5350  # "MOTIONSP"
_APPROACH_OFFSET_LIMIT_M = 0.010
_COARSE_LINEAR_SPEED_M_S = 0.150
# Fine XYZ correction from the randomized pre-alignment point to the exact
# above-object point.
_ALIGNMENT_LINEAR_SPEED_M_S = 0.0525
# Final downward grasp approach.
_GRASP_DESCENT_LINEAR_SPEED_M_S = 0.0525
_PRECISION_LINEAR_SPEED_M_S = 0.0525
_LIFT_LINEAR_SPEED_M_S = 0.0525
_TRANSFER_LINEAR_SPEED_M_S = 0.120
_SCURVE_RAMP_FRACTION = 0.20
_SCURVE_DURATION_FACTOR = 1.0 / (1.0 - _SCURVE_RAMP_FRACTION)
_MINIMUM_GRIPPER_BASE_CLEARANCE_M = 0.005
# The specific-goal collector can overshoot 6--9 mm during the final descent.
# Reserve 10 mm in the nominal geometry so the physical clearance remains at
# least 5 mm instead of merely satisfying it in the planned pose.
_GRASP_TRACKING_RESERVE_M = 0.010


def sample_height_variation(seed: int) -> tuple[float, float, float]:
    """Return deterministic grasp, release and transfer-height variations.

    The first value is a uniform [0, 1] coordinate in the grasp-height range
    derived from the gripper and object geometry.  The second raises release
    height by up to 15% of the object's vertical half-extent.  The final value
    is a 5--15 mm safety margin above the container/obstacle minimum.  With
    randomization disabled the grasp uses the deterministic range midpoint.
    """
    if seed < -1:
        raise ValueError("Domain seed must be -1 (disabled) or non-negative")
    if seed == -1:
        return 0.5, 0.0, 0.010
    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence((int(seed), _HEIGHT_RANDOMIZATION_STREAM))
    ))
    return (
        float(rng.uniform(0.0, 1.0)),
        float(rng.uniform(0.0, 0.15)),
        float(rng.uniform(0.005, 0.015)),
    )


def sample_approach_offset(seed: int) -> np.ndarray:
    """Return a reproducible XYZ pre-alignment error within +/-10 mm."""
    if seed < -1:
        raise ValueError("Domain seed must be -1 (disabled) or non-negative")
    if seed == -1:
        # The nominal episode still demonstrates coarse-to-fine alignment.
        return np.array((0.010, -0.010, 0.010), dtype=float)
    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence((int(seed), _APPROACH_RANDOMIZATION_STREAM))
    ))
    return rng.uniform(-_APPROACH_OFFSET_LIMIT_M, _APPROACH_OFFSET_LIMIT_M, 3)


def sample_motion_speed_scale(seed: int) -> float:
    """Return a reproducible human-like per-episode speed scale."""
    if seed < -1:
        raise ValueError("Domain seed must be -1 (disabled) or non-negative")
    if seed == -1:
        return 1.0
    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence((int(seed), _SPEED_RANDOMIZATION_STREAM))
    ))
    return float(rng.uniform(0.85, 1.15))


def _quintic_ramp_integral(fraction: float) -> float:
    """Integral of 10u^3 - 15u^4 + 6u^5 on [0, fraction]."""
    u = float(np.clip(fraction, 0.0, 1.0))
    return u**4 * (2.5 - 3.0 * u + u**2)


def _s_curve_progress(fraction: float) -> float:
    """Fast rest-to-rest progress with smooth 20% ramps and 60% cruise."""
    u = float(np.clip(fraction, 0.0, 1.0))
    ramp = _SCURVE_RAMP_FRACTION
    raw_total = 1.0 - ramp
    if u < ramp:
        raw = ramp * _quintic_ramp_integral(u / ramp)
    elif u <= 1.0 - ramp:
        raw = 0.5 * ramp + (u - ramp)
    else:
        remaining = ramp * _quintic_ramp_integral((1.0 - u) / ramp)
        raw = raw_total - remaining
    return raw / raw_total


def _limited_linear_speed(limits: MotionLimits, speed_m_s: float) -> MotionLimits:
    episode_scale = limits.linear_speed_m_s / _COARSE_LINEAR_SPEED_M_S
    return MotionLimits(
        linear_speed_m_s=min(limits.linear_speed_m_s, speed_m_s * episode_scale),
        angular_speed_rad_s=limits.angular_speed_rad_s,
        command_rate_hz=limits.command_rate_hz,
    )


def _body_id(model: mujoco.MjModel, name: str) -> int:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id < 0:
        raise RuntimeError(f"Task body not found: {name}")
    return body_id


def _geom_id(model: mujoco.MjModel, name: str) -> int:
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if geom_id < 0:
        raise RuntimeError(f"Task geometry not found: {name}")
    return geom_id


def _mesh_vertices_in_body(model: mujoco.MjModel, geom_id: int) -> np.ndarray:
    """Return a mesh geom's vertices in its owning body frame."""
    mesh_id = int(model.geom_dataid[geom_id])
    first = int(model.mesh_vertadr[mesh_id])
    count = int(model.mesh_vertnum[mesh_id])
    vertices = model.mesh_vert[first:first + count]
    rotation_flat = np.empty(9)
    mujoco.mju_quat2Mat(rotation_flat, model.geom_quat[geom_id])
    rotation = rotation_flat.reshape(3, 3)
    return vertices @ rotation.T + model.geom_pos[geom_id]


@dataclass(frozen=True)
class GripperVerticalEnvelope:
    """Tool-axis dimensions used by every top/side pinch grasp."""

    base_above_ee_m: float
    contact_upper_above_ee_m: float

    def object_center_offset_range(self, vertical_half_extent: float) -> tuple[float, float]:
        """Return deepest-to-shallowest legal EE heights from object centre."""
        top = float(vertical_half_extent)
        deepest = top - (
            self.base_above_ee_m
            - _MINIMUM_GRIPPER_BASE_CLEARANCE_M
            - _GRASP_TRACKING_RESERVE_M
        )
        shallowest = top - self.contact_upper_above_ee_m
        if deepest > shallowest:
            raise RuntimeError(
                "The gripper geometry has no legal vertical grasp interval "
                f"({deepest=:.4f}, {shallowest=:.4f})"
            )
        return deepest, shallowest


def panda_gripper_vertical_envelope(model: mujoco.MjModel) -> GripperVerticalEnvelope:
    """Measure the Panda palm and fingertip-pad envelope from the MJCF model."""
    hand_id = _body_id(model, "hand")
    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    if ee_site_id < 0 or int(model.site_bodyid[ee_site_id]) != hand_id:
        raise RuntimeError("Panda ee_site must be attached directly to hand")
    ee_z = float(model.site_pos[ee_site_id, 2])

    hand_meshes = [
        geom_id for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) == hand_id
        and int(model.geom_contype[geom_id]) != 0
        and int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_MESH)
    ]
    if not hand_meshes:
        raise RuntimeError("Panda hand has no collision mesh")
    base_lowest_z = max(
        float(np.max(_mesh_vertices_in_body(model, geom_id)[:, 2]))
        for geom_id in hand_meshes
    )
    base_above_ee = ee_z - base_lowest_z

    pad_upper_z: list[float] = []
    for finger_name in ("left_finger", "right_finger"):
        finger_id = _body_id(model, finger_name)
        if int(model.body_parentid[finger_id]) != hand_id:
            raise RuntimeError("Panda fingers must be direct children of hand")
        # The current Panda model rotates fingers only around local Z, so their
        # local Z coordinates are identical in the hand frame.
        for geom_id in range(model.ngeom):
            if (
                int(model.geom_bodyid[geom_id]) == finger_id
                and int(model.geom_contype[geom_id]) != 0
                and int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_BOX)
            ):
                half = model.geom_size[geom_id]
                rotation_flat = np.empty(9)
                mujoco.mju_quat2Mat(rotation_flat, model.geom_quat[geom_id])
                rotation = rotation_flat.reshape(3, 3)
                vertical_half = float(np.abs(rotation[2]) @ half)
                pad_upper_z.append(
                    float(model.body_pos[finger_id, 2] + model.geom_pos[geom_id, 2] - vertical_half)
                )
    if not pad_upper_z:
        raise RuntimeError("Panda fingers have no fingertip pad collision boxes")
    contact_upper_above_ee = ee_z - min(pad_upper_z)
    return GripperVerticalEnvelope(base_above_ee, contact_upper_above_ee)


def append_dwell(
    frames: list[TaskFrame],
    position: np.ndarray,
    rotation: np.ndarray,
    gripper_closed: bool,
    phase: str,
    ticks: int,
) -> None:
    frames.extend(
        TaskFrame(position.copy(), rotation.copy(), gripper_closed, phase)
        for _ in range(ticks)
    )


def append_blended_motion(
    frames: list[TaskFrame],
    start_position: np.ndarray,
    start_rotation: np.ndarray,
    goal_position: np.ndarray,
    goal_rotation: np.ndarray,
    gripper_closed: bool,
    phase: str,
    limits: MotionLimits,
    start_speed_m_s: float,
    end_speed_m_s: float,
) -> None:
    """Append a segment with nonzero, continuous scalar boundary speeds.

    Cubic Hermite path timing avoids stopping at intermediate waypoints.  The
    geometric segment remains straight, preserving obstacle clearances; only
    its scalar speed is blended with adjacent segments.
    """
    delta = goal_position - start_position
    distance = float(np.linalg.norm(delta))
    if distance <= 1e-12:
        return
    start_speed = float(np.clip(start_speed_m_s, 0.0, limits.linear_speed_m_s))
    end_speed = float(np.clip(end_speed_m_s, 0.0, limits.linear_speed_m_s))
    relative_vector = rotation_vector(start_rotation.T @ goal_rotation)
    angle = float(np.linalg.norm(relative_vector))
    duration = max(
        distance / limits.linear_speed_m_s,
        _SCURVE_DURATION_FACTOR * angle / limits.angular_speed_rad_s,
        1.0 / limits.command_rate_hz,
    )

    # Increase duration until the Hermite segment respects its speed cap.
    samples = np.linspace(0.0, 1.0, 129)
    for _ in range(12):
        derivative = (
            distance * (-6.0 * samples**2 + 6.0 * samples)
            + duration * start_speed * (3.0 * samples**2 - 4.0 * samples + 1.0)
            + duration * end_speed * (3.0 * samples**2 - 2.0 * samples)
        ) / duration
        peak_speed = float(np.max(derivative))
        if peak_speed <= limits.linear_speed_m_s * (1.0 + 1e-9):
            break
        duration *= peak_speed / limits.linear_speed_m_s * 1.001

    steps = max(1, int(math.ceil(duration * limits.command_rate_hz)))
    while True:
        duration = steps / limits.command_rate_hz
        derivative = (
            distance * (-6.0 * samples**2 + 6.0 * samples)
            + duration * start_speed * (3.0 * samples**2 - 4.0 * samples + 1.0)
            + duration * end_speed * (3.0 * samples**2 - 2.0 * samples)
        ) / duration
        if float(np.max(derivative)) <= limits.linear_speed_m_s * (1.0 + 1e-9):
            break
        steps += 1
    for step in range(1, steps + 1):
        u = step / steps
        h01 = -2.0 * u**3 + 3.0 * u**2
        h10 = u**3 - 2.0 * u**2 + u
        h11 = u**3 - u**2
        travelled = (
            h01 * distance
            + h10 * duration * start_speed
            + h11 * duration * end_speed
        )
        fraction = float(np.clip(travelled / distance, 0.0, 1.0))
        position = start_position + fraction * delta
        rotation_fraction = _s_curve_progress(u)
        if angle > 1e-9:
            rotation = start_rotation @ axis_angle_matrix(
                relative_vector / angle, rotation_fraction * angle,
            )
        else:
            rotation = start_rotation.copy()
        frames.append(TaskFrame(position.copy(), rotation.copy(), gripper_closed, phase))


@dataclass(frozen=True)
class PickResult:
    frames: tuple[TaskFrame, ...]
    grasp_position: np.ndarray
    grasp_rotation: np.ndarray
    lifted_position: np.ndarray
    object_vertical_half_extent: float
    object_horizontal_radius: float
    gripper_offset_z: float
    object_label: str
    object_body_id: int


def _nearest_downward_rotation(current_rotation: np.ndarray) -> np.ndarray:
    """Keep the current horizontal finger direction while pointing tool Z down."""
    closing_axis = current_rotation[:, 1].copy()
    closing_axis[2] = 0.0
    if np.linalg.norm(closing_axis) < 1e-9:
        closing_axis = np.array((0.0, 1.0, 0.0))
    closing_axis /= np.linalg.norm(closing_axis)
    tool_z = np.array((0.0, 0.0, -1.0))
    tool_x = np.cross(closing_axis, tool_z)
    tool_x /= np.linalg.norm(tool_x)
    return np.column_stack((tool_x, closing_axis, tool_z))


def _plan_top_pick(
    center: np.ndarray,
    vertical_half_extent: float,
    horizontal_radius: float,
    gripper_envelope: GripperVerticalEnvelope,
    grasp_rotation: np.ndarray,
    current_position: np.ndarray,
    current_rotation: np.ndarray,
    limits: MotionLimits,
    grasp_height_sample: float,
    approach_offset: np.ndarray,
    approach_clearance_m: float,
    lift_clearance_m: float,
    object_label: str,
    object_body_id: int,
) -> PickResult:
    if not 0.0 <= grasp_height_sample <= 1.0:
        raise ValueError("grasp_height_sample must be in [0, 1]")
    deepest, shallowest = gripper_envelope.object_center_offset_range(
        vertical_half_extent,
    )
    gripper_offset_z = float(
        deepest + grasp_height_sample * (shallowest - deepest)
    )
    grasp_position = center.copy()
    grasp_position[2] += gripper_offset_z
    above_position = grasp_position.copy()
    above_position[2] = max(
        float(current_position[2]),
        float(center[2] + vertical_half_extent + approach_clearance_m),
    )
    approach_offset = np.asarray(approach_offset, dtype=float)
    if approach_offset.shape != (3,):
        raise ValueError("approach_offset must contain XYZ offsets")
    prealign_position = above_position + np.clip(
        approach_offset, -_APPROACH_OFFSET_LIMIT_M, _APPROACH_OFFSET_LIMIT_M,
    )
    lifted_position = grasp_position.copy()
    lifted_position[2] += lift_clearance_m

    frames: list[TaskFrame] = []
    append_dwell(frames, current_position, current_rotation, False, "Open gripper", 10)
    alignment_limits = _limited_linear_speed(limits, _ALIGNMENT_LINEAR_SPEED_M_S)
    descent_limits = _limited_linear_speed(limits, _GRASP_DESCENT_LINEAR_SPEED_M_S)
    lift_limits = _limited_linear_speed(limits, _LIFT_LINEAR_SPEED_M_S)
    alignment_speed = alignment_limits.linear_speed_m_s
    descent_speed = descent_limits.linear_speed_m_s
    append_blended_motion(
        frames, current_position, current_rotation,
        prealign_position, grasp_rotation, False,
        f"Move near {object_label}", limits,
        start_speed_m_s=0.0, end_speed_m_s=alignment_speed,
    )
    append_blended_motion(
        frames, prealign_position, grasp_rotation,
        above_position, grasp_rotation, False,
        f"Move above {object_label}", alignment_limits,
        start_speed_m_s=alignment_speed, end_speed_m_s=descent_speed,
    )
    append_blended_motion(
        frames, above_position, grasp_rotation,
        grasp_position, grasp_rotation, False,
        f"Descend to {object_label}", descent_limits,
        start_speed_m_s=descent_speed, end_speed_m_s=0.0,
    )
    append_dwell(frames, grasp_position, grasp_rotation, True, "Close gripper", 12)
    append_blended_motion(
        frames, grasp_position, grasp_rotation,
        lifted_position, grasp_rotation, True, f"Lift {object_label}", lift_limits,
        start_speed_m_s=0.0, end_speed_m_s=lift_limits.linear_speed_m_s,
    )
    return PickResult(
        tuple(frames), grasp_position, grasp_rotation, lifted_position,
        vertical_half_extent, horizontal_radius, gripper_offset_z, object_label,
        object_body_id,
    )


class PickBox:
    """Top-grasp the one box requested by the current Blocks task."""

    def __init__(
        self,
        model: mujoco.MjModel,
        body_name: str,
        geom_name: str,
        approach_clearance_m: float = 0.100,
        lift_clearance_m: float = 0.040,
    ) -> None:
        self.model = model
        self.body_id = _body_id(model, body_name)
        self.geom_id = _geom_id(model, geom_name)
        self.gripper_envelope = panda_gripper_vertical_envelope(model)
        self.approach_clearance_m = approach_clearance_m
        self.lift_clearance_m = lift_clearance_m

    def plan(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
        grasp_height_sample: float = 0.5,
        approach_offset: np.ndarray | None = None,
    ) -> PickResult:
        center = data.xpos[self.body_id].copy()
        object_rotation = data.xmat[self.body_id].reshape(3, 3).copy()
        half_size = self.model.geom_size[self.geom_id, :3].copy()
        vertical_half_extent = float(np.sum(np.abs(object_rotation[2]) * half_size))
        horizontal_radius = float(np.linalg.norm(half_size[:2]))
        grasp_rotation = self._downward_grasp_rotation(object_rotation, half_size, current_rotation)
        return _plan_top_pick(
            center, vertical_half_extent, horizontal_radius,
            self.gripper_envelope, grasp_rotation,
            current_position, current_rotation, limits, grasp_height_sample,
            np.zeros(3) if approach_offset is None else approach_offset,
            self.approach_clearance_m, self.lift_clearance_m, "block", self.body_id,
        )

    @staticmethod
    def _downward_grasp_rotation(
        object_rotation: np.ndarray,
        half_size: np.ndarray,
        current_rotation: np.ndarray,
    ) -> np.ndarray:
        # Panda fingers close along tool Y.  Align that axis with the narrower
        # horizontal box axis, choosing the smaller wrist turn for a square.
        candidates = (object_rotation[:, 0].copy(), object_rotation[:, 1].copy())
        if abs(half_size[0] - half_size[1]) < 1e-6:
            axis_index = int(abs(candidates[1] @ current_rotation[:, 1]) > abs(candidates[0] @ current_rotation[:, 1]))
        else:
            axis_index = int(half_size[1] < half_size[0])
        closing_axis = candidates[axis_index]
        closing_axis[2] = 0.0
        closing_axis /= max(np.linalg.norm(closing_axis), 1e-12)
        if closing_axis @ current_rotation[:, 1] < 0.0:
            closing_axis *= -1.0
        tool_z = np.array((0.0, 0.0, -1.0))
        tool_x = np.cross(closing_axis, tool_z)
        tool_x /= max(np.linalg.norm(tool_x), 1e-12)
        return np.column_stack((tool_x, closing_axis, tool_z))


class PickSphere:
    """Top-grasp a sphere through its centre with a symmetric finger pose."""

    def __init__(
        self,
        model: mujoco.MjModel,
        body_name: str,
        geom_name: str,
        approach_clearance_m: float = 0.100,
        lift_clearance_m: float = 0.040,
    ) -> None:
        self.model = model
        self.body_id = _body_id(model, body_name)
        self.geom_id = _geom_id(model, geom_name)
        self.gripper_envelope = panda_gripper_vertical_envelope(model)
        self.approach_clearance_m = approach_clearance_m
        self.lift_clearance_m = lift_clearance_m

    def plan(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
        grasp_height_sample: float = 0.5,
        approach_offset: np.ndarray | None = None,
    ) -> PickResult:
        radius = float(self.model.geom_size[self.geom_id, 0])
        return _plan_top_pick(
            data.xpos[self.body_id].copy(), radius, radius,
            self.gripper_envelope, _nearest_downward_rotation(current_rotation),
            current_position, current_rotation, limits, grasp_height_sample,
            np.zeros(3) if approach_offset is None else approach_offset,
            self.approach_clearance_m, self.lift_clearance_m, "ball", self.body_id,
        )


class PickCylinder:
    """Top-grasp the currently required upright circular cylinder."""

    def __init__(
        self,
        model: mujoco.MjModel,
        body_name: str,
        geom_name: str,
        approach_clearance_m: float = 0.100,
        lift_clearance_m: float = 0.040,
    ) -> None:
        self.model = model
        self.body_id = _body_id(model, body_name)
        self.geom_id = _geom_id(model, geom_name)
        self.gripper_envelope = panda_gripper_vertical_envelope(model)
        self.approach_clearance_m = approach_clearance_m
        self.lift_clearance_m = lift_clearance_m

    def plan(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
        grasp_height_sample: float = 0.5,
        approach_offset: np.ndarray | None = None,
    ) -> PickResult:
        object_rotation = data.xmat[self.body_id].reshape(3, 3)
        if abs(float(object_rotation[2, 2])) < 0.95:
            raise RuntimeError("The current cylinder skill supports upright cylinders only.")
        radius = float(self.model.geom_size[self.geom_id, 0])
        half_height = float(self.model.geom_size[self.geom_id, 1])
        return _plan_top_pick(
            data.xpos[self.body_id].copy(), half_height, radius,
            self.gripper_envelope, _nearest_downward_rotation(current_rotation),
            current_position, current_rotation, limits, grasp_height_sample,
            np.zeros(3) if approach_offset is None else approach_offset,
            self.approach_clearance_m, self.lift_clearance_m, "cylinder", self.body_id,
        )


class PlaceOnPlate:
    """Move the held object above the requested plate, lower and release it."""

    def __init__(
        self,
        model: mujoco.MjModel,
        body_name: str,
        bottom_geom_name: str,
        top_geom_name: str,
        obstacle_body_names: tuple[str, ...] = (),
        approach_clearance_m: float = 0.040,
        obstacle_vertical_margin_m: float = 0.010,
        corridor_margin_m: float = 0.020,
    ) -> None:
        self.model = model
        self.body_id = _body_id(model, body_name)
        self.bottom_geom_id = _geom_id(model, bottom_geom_name)
        self.top_geom_id = _geom_id(model, top_geom_name)
        self.obstacle_body_ids = tuple(
            body_id for name in obstacle_body_names
            if (body_id := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)) >= 0
            and body_id != self.body_id
        )
        self.approach_clearance_m = approach_clearance_m
        self.obstacle_vertical_margin_m = obstacle_vertical_margin_m
        self.corridor_margin_m = corridor_margin_m

    def _body_geom_ids(self, root_body_id: int) -> np.ndarray:
        descendants = []
        for candidate in range(self.model.nbody):
            ancestor = candidate
            while ancestor > root_body_id:
                ancestor = int(self.model.body_parentid[ancestor])
            if ancestor == root_body_id:
                descendants.append(candidate)
        return np.flatnonzero(np.isin(self.model.geom_bodyid, descendants))

    @staticmethod
    def _point_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
        delta = end - start
        denominator = float(delta @ delta)
        if denominator <= 1e-16:
            return float(np.linalg.norm(point - start))
        fraction = float(np.clip((point - start) @ delta / denominator, 0.0, 1.0))
        return float(np.linalg.norm(point - (start + fraction * delta)))

    def _transfer_height(
        self,
        data: mujoco.MjData,
        pick: PickResult,
        destination_xy: np.ndarray,
        minimum_height: float,
    ) -> float:
        """Find a conservative straight-line height over active scene objects."""
        required_height = minimum_height
        # The closed gripper can extend below O_T_EE farther than a small ball;
        # retain a conservative 60 mm lower swept extent in that case.
        carried_below_ee = max(
            pick.object_vertical_half_extent + pick.gripper_offset_z,
            0.060,
        )
        carried_radius = max(pick.object_horizontal_radius, 0.045)
        start_xy = pick.grasp_position[:2]

        for body_id in self.obstacle_body_ids:
            if body_id == pick.object_body_id:
                continue
            geom_ids = self._body_geom_ids(body_id)
            geom_ids = geom_ids[
                (self.model.geom_contype[geom_ids] != 0)
                | (self.model.geom_conaffinity[geom_ids] != 0)
            ]
            if geom_ids.size == 0:
                continue
            intersects_corridor = False
            for geom_id in geom_ids:
                obstacle_radius = float(self.model.geom_rbound[geom_id])
                distance = self._point_segment_distance(
                    data.geom_xpos[geom_id, :2], start_xy, destination_xy,
                )
                if distance <= carried_radius + obstacle_radius + self.corridor_margin_m:
                    intersects_corridor = True
                    break
            if not intersects_corridor:
                continue
            obstacle_top = max(
                float(data.geom_xpos[geom_id, 2] + self.model.geom_rbound[geom_id])
                for geom_id in geom_ids
            )
            required_height = max(
                required_height,
                obstacle_top + carried_below_ee + self.obstacle_vertical_margin_m,
            )
        return required_height

    def plan(
        self,
        data: mujoco.MjData,
        pick: PickResult,
        limits: MotionLimits,
        release_height_fraction: float = 0.0,
    ) -> tuple[TaskFrame, ...]:
        plate_center = data.xpos[self.body_id].copy()
        plate_radius = float(self.model.geom_size[self.bottom_geom_id, 0])
        if pick.object_horizontal_radius + 0.010 >= plate_radius:
            raise RuntimeError(f"The {pick.object_label} does not fit inside the plate with a safe margin.")
        plate_top = float(
            data.geom_xpos[self.top_geom_id, 2]
            + abs(data.geom_xmat[self.top_geom_id].reshape(3, 3)[2, 2])
            * self.model.geom_size[self.top_geom_id, 1]
        )
        extra_release_clearance = min(
            max(release_height_fraction, 0.0) * pick.object_vertical_half_extent,
            0.006,
        )
        place_position = np.array((
            plate_center[0],
            plate_center[1],
            plate_top + pick.object_vertical_half_extent + 0.002
            + pick.gripper_offset_z + extra_release_clearance,
        ))
        minimum_transfer_height = max(
            float(pick.lifted_position[2]),
            float(place_position[2] + self.approach_clearance_m),
        )
        transfer_height = self._transfer_height(
            data, pick, plate_center[:2], minimum_transfer_height,
        )
        raised_position = pick.lifted_position.copy()
        raised_position[2] = transfer_height
        above_plate = np.array((plate_center[0], plate_center[1], transfer_height))

        # Once the object is grasped, all placement segments keep the exact
        # grasp orientation: in particular there is no additional tool-Z yaw.
        frames: list[TaskFrame] = []
        lift_limits = _limited_linear_speed(limits, _LIFT_LINEAR_SPEED_M_S)
        transfer_limits = _limited_linear_speed(limits, _TRANSFER_LINEAR_SPEED_M_S)
        precision_limits = _limited_linear_speed(limits, _PRECISION_LINEAR_SPEED_M_S)
        lift_speed = lift_limits.linear_speed_m_s
        precision_speed = precision_limits.linear_speed_m_s
        if transfer_height > pick.lifted_position[2] + 1e-9:
            append_blended_motion(
                frames, pick.lifted_position, pick.grasp_rotation,
                raised_position, pick.grasp_rotation, True,
                "Raise to transfer height", lift_limits,
                start_speed_m_s=lift_speed, end_speed_m_s=lift_speed,
            )
        append_blended_motion(
            frames, raised_position, pick.grasp_rotation,
            above_plate, pick.grasp_rotation, True, "Move above plate", transfer_limits,
            start_speed_m_s=lift_speed, end_speed_m_s=precision_speed,
        )
        append_blended_motion(
            frames, above_plate, pick.grasp_rotation,
            place_position, pick.grasp_rotation, True, "Lower into plate", precision_limits,
            start_speed_m_s=precision_speed, end_speed_m_s=0.0,
        )
        append_dwell(
            frames, place_position, pick.grasp_rotation,
            False, f"Release {pick.object_label}", 12,
        )
        return tuple(frames)
