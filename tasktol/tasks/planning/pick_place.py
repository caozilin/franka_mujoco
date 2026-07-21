"""Minimal pick skills and the shared plate-placement skill used by Blocks."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from ...geometry import axis_angle_matrix, rotation_vector
from .types import MotionLimits, TaskFrame


_HEIGHT_RANDOMIZATION_STREAM = 0x5441534B48454947  # "TASKHEIG"


def sample_height_variation(seed: int) -> tuple[float, float, float]:
    """Return deterministic grasp, release and transfer-height variations.

    The first value offsets the nominal grasp height by at most 15% of the
    object's vertical half-extent.  The second raises release height by up to
    15% of that extent.  The final value is a 5--15 mm safety margin added
    above the container/obstacle minimum.  With randomization disabled it uses
    the deterministic midpoint rather than scraping the geometric boundary.
    """
    if seed < -1:
        raise ValueError("Domain seed must be -1 (disabled) or non-negative")
    if seed == -1:
        return 0.0, 0.0, 0.010
    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence((int(seed), _HEIGHT_RANDOMIZATION_STREAM))
    ))
    return (
        float(rng.uniform(-0.15, 0.15)),
        float(rng.uniform(0.0, 0.15)),
        float(rng.uniform(0.005, 0.015)),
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


def append_motion(
    frames: list[TaskFrame],
    start_position: np.ndarray,
    start_rotation: np.ndarray,
    goal_position: np.ndarray,
    goal_rotation: np.ndarray,
    gripper_closed: bool,
    phase: str,
    limits: MotionLimits,
) -> None:
    """Append one speed-limited Cartesian segment."""
    distance = float(np.linalg.norm(goal_position - start_position))
    relative_vector = rotation_vector(start_rotation.T @ goal_rotation)
    angle = float(np.linalg.norm(relative_vector))
    duration = max(
        distance / limits.linear_speed_m_s,
        angle / limits.angular_speed_rad_s,
        1.0 / limits.command_rate_hz,
    )
    steps = max(1, int(math.ceil(duration * limits.command_rate_hz)))
    for step in range(1, steps + 1):
        fraction = step / steps
        position = (1.0 - fraction) * start_position + fraction * goal_position
        if angle > 1e-9:
            rotation = start_rotation @ axis_angle_matrix(relative_vector / angle, fraction * angle)
        else:
            rotation = start_rotation.copy()
        frames.append(TaskFrame(position.copy(), rotation.copy(), gripper_closed, phase))


def append_approach_path(
    frames: list[TaskFrame],
    start_position: np.ndarray,
    start_rotation: np.ndarray,
    waypoints: tuple[tuple[np.ndarray, str], ...],
    goal_rotation: np.ndarray,
    gripper_closed: bool,
    limits: MotionLimits,
) -> None:
    """Follow positional waypoints while spreading rotation over the whole path.

    This is used before grasping: position first reaches a point above the
    object and then descends.  Wrist rotation is not assigned to either phase;
    it progresses uniformly over every generated 10 Hz command.
    """
    points = (start_position,) + tuple(position for position, _ in waypoints)
    lengths = np.asarray([
        np.linalg.norm(points[index + 1] - points[index])
        for index in range(len(waypoints))
    ], dtype=float)
    total_distance = float(np.sum(lengths))
    relative_vector = rotation_vector(start_rotation.T @ goal_rotation)
    angle = float(np.linalg.norm(relative_vector))
    duration = max(
        total_distance / limits.linear_speed_m_s,
        angle / limits.angular_speed_rad_s,
        len(waypoints) / limits.command_rate_hz,
    )
    total_steps = max(len(waypoints), int(math.ceil(duration * limits.command_rate_hz)))

    if total_distance > 1e-12:
        raw_counts = total_steps * lengths / total_distance
    else:
        raw_counts = np.full(len(waypoints), total_steps / len(waypoints))
    counts = np.maximum(1, np.floor(raw_counts).astype(int))
    while int(np.sum(counts)) < total_steps:
        index = int(np.argmax(raw_counts - counts))
        counts[index] += 1
    while int(np.sum(counts)) > total_steps:
        candidates = np.flatnonzero(counts > 1)
        index = int(candidates[np.argmax(counts[candidates] - raw_counts[candidates])])
        counts[index] -= 1

    completed_steps = 0
    for segment_index, ((goal_position, phase), steps) in enumerate(zip(waypoints, counts, strict=True)):
        segment_start = points[segment_index]
        for step in range(1, int(steps) + 1):
            position_fraction = step / int(steps)
            position = (1.0 - position_fraction) * segment_start + position_fraction * goal_position
            rotation_fraction = (completed_steps + step) / total_steps
            if angle > 1e-9:
                rotation = start_rotation @ axis_angle_matrix(relative_vector / angle, rotation_fraction * angle)
            else:
                rotation = start_rotation.copy()
            frames.append(TaskFrame(position.copy(), rotation.copy(), gripper_closed, phase))
        completed_steps += int(steps)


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
    nominal_gripper_offset: float,
    grasp_rotation: np.ndarray,
    current_position: np.ndarray,
    current_rotation: np.ndarray,
    limits: MotionLimits,
    grasp_height_fraction: float,
    approach_clearance_m: float,
    lift_clearance_m: float,
    object_label: str,
    object_body_id: int,
) -> PickResult:
    gripper_offset_z = float(np.clip(
        nominal_gripper_offset + grasp_height_fraction * vertical_half_extent,
        -0.60 * vertical_half_extent,
        0.60 * vertical_half_extent,
    ))
    grasp_position = center.copy()
    grasp_position[2] += gripper_offset_z
    above_position = grasp_position.copy()
    above_position[2] = max(
        float(current_position[2]),
        float(center[2] + vertical_half_extent + approach_clearance_m),
    )
    lifted_position = grasp_position.copy()
    lifted_position[2] += lift_clearance_m

    frames: list[TaskFrame] = []
    append_dwell(frames, current_position, current_rotation, False, "Open gripper", 10)
    append_approach_path(
        frames,
        current_position,
        current_rotation,
        (
            (above_position, f"Move above {object_label}"),
            (grasp_position, f"Descend to {object_label}"),
        ),
        grasp_rotation,
        False,
        limits,
    )
    append_dwell(frames, grasp_position, grasp_rotation, True, "Close gripper", 12)
    append_motion(
        frames, grasp_position, grasp_rotation,
        lifted_position, grasp_rotation, True, f"Lift {object_label}", limits,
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
        self.approach_clearance_m = approach_clearance_m
        self.lift_clearance_m = lift_clearance_m

    def plan(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
        grasp_height_fraction: float = 0.0,
    ) -> PickResult:
        center = data.xpos[self.body_id].copy()
        object_rotation = data.xmat[self.body_id].reshape(3, 3).copy()
        half_size = self.model.geom_size[self.geom_id, :3].copy()
        vertical_half_extent = float(np.sum(np.abs(object_rotation[2]) * half_size))
        horizontal_radius = float(np.linalg.norm(half_size[:2]))
        grasp_rotation = self._downward_grasp_rotation(object_rotation, half_size, current_rotation)
        nominal_gripper_offset = min(0.020, 0.50 * vertical_half_extent)
        # Keep the grasp near the already verified nominal contact band.  For
        # the 90 mm block this is approximately +/-6.75 mm.
        return _plan_top_pick(
            center, vertical_half_extent, horizontal_radius,
            nominal_gripper_offset, grasp_rotation,
            current_position, current_rotation, limits, grasp_height_fraction,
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
        self.approach_clearance_m = approach_clearance_m
        self.lift_clearance_m = lift_clearance_m

    def plan(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
        grasp_height_fraction: float = 0.0,
    ) -> PickResult:
        radius = float(self.model.geom_size[self.geom_id, 0])
        return _plan_top_pick(
            data.xpos[self.body_id].copy(), radius, radius,
            0.0, _nearest_downward_rotation(current_rotation),
            current_position, current_rotation, limits, grasp_height_fraction,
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
        self.approach_clearance_m = approach_clearance_m
        self.lift_clearance_m = lift_clearance_m

    def plan(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
        grasp_height_fraction: float = 0.0,
    ) -> PickResult:
        object_rotation = data.xmat[self.body_id].reshape(3, 3)
        if abs(float(object_rotation[2, 2])) < 0.95:
            raise RuntimeError("The current cylinder skill supports upright cylinders only.")
        radius = float(self.model.geom_size[self.geom_id, 0])
        half_height = float(self.model.geom_size[self.geom_id, 1])
        nominal_offset = min(0.018, 0.45 * half_height)
        return _plan_top_pick(
            data.xpos[self.body_id].copy(), half_height, radius,
            nominal_offset, _nearest_downward_rotation(current_rotation),
            current_position, current_rotation, limits, grasp_height_fraction,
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
        if transfer_height > pick.lifted_position[2] + 1e-9:
            append_motion(
                frames, pick.lifted_position, pick.grasp_rotation,
                raised_position, pick.grasp_rotation, True,
                "Raise to transfer height", limits,
            )
        append_motion(
            frames, raised_position, pick.grasp_rotation,
            above_plate, pick.grasp_rotation, True, "Move above plate", limits,
        )
        append_motion(
            frames, above_plate, pick.grasp_rotation,
            place_position, pick.grasp_rotation, True, "Lower into plate", limits,
        )
        append_dwell(
            frames, place_position, pick.grasp_rotation,
            False, f"Release {pick.object_label}", 12,
        )
        return tuple(frames)
