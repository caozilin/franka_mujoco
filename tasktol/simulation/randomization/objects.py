"""Deterministic tabletop object layouts inside a conservative Panda workspace."""

from __future__ import annotations

from dataclasses import dataclass
import math
import zlib

import mujoco
import numpy as np

from ...config import WORKCELL_ELEVATION_M
from ..scenes import LayoutObject, SceneManager


@dataclass(frozen=True)
class PandaWorkspace:
    """Approximate base-frame reach envelope for tabletop grasping."""

    shoulder_height_m: float = WORKCELL_ELEVATION_M + 0.333
    maximum_reach_m: float = 0.82
    minimum_planar_reach_m: float = 0.18
    nominal_grasp_height_m: float = 0.10

    def planar_outer_radius(self, table_height_m: float) -> float:
        vertical = table_height_m + self.nominal_grasp_height_m - self.shoulder_height_m
        return math.sqrt(max(self.maximum_reach_m**2 - vertical**2, 0.0))


@dataclass(frozen=True)
class ObjectLayoutLimits:
    minimum_clearance_m: float = 0.05
    table_edge_margin_m: float = 0.015
    # Position samples are Gaussian around the joint table/reach centre.  The
    # standard deviation is a fraction of each full table span; hard geometry
    # checks below turn it into a truncated distribution.
    position_std_fraction: tuple[float, float] = (0.14, 0.14)
    maximum_layout_attempts: int = 96
    maximum_group_attempts: int = 2500

    def __post_init__(self) -> None:
        if not 0.0 <= self.minimum_clearance_m <= 0.15:
            raise ValueError("Object clearance must be between 0 and 0.15 m")
        if not 0.0 <= self.table_edge_margin_m <= 0.10:
            raise ValueError("Table edge margin must be between 0 and 0.10 m")
        if len(self.position_std_fraction) != 2 or any(not 0.05 <= value <= 0.50 for value in self.position_std_fraction):
            raise ValueError("Position standard-deviation fractions must be in [0.05, 0.50]")
        if self.maximum_layout_attempts <= 0 or self.maximum_group_attempts <= 0:
            raise ValueError("Object placement attempt limits must be positive")


@dataclass(frozen=True)
class LayoutPlacement:
    names: tuple[str, ...]
    anchor_xy: np.ndarray
    yaw_rad: float
    footprint: np.ndarray


@dataclass(frozen=True)
class RandomizedObjectLayout:
    seed: int
    table_bounds_xy: np.ndarray
    planar_reach_m: tuple[float, float]
    preferred_center_xy: np.ndarray
    position_std_xy: np.ndarray
    placements: tuple[LayoutPlacement, ...]
    minimum_clearance_m: float


@dataclass(frozen=True)
class _GroupTemplate:
    members: tuple[LayoutObject, ...]
    anchor_xy: np.ndarray
    footprint_local: np.ndarray


_BOUND_GROUPS: dict[str, tuple[tuple[str, ...], ...]] = {
    "Pot + lid": (
        ("teleop_pot", "teleop_pot_lid"),
        ("teleop_pot_lift", "teleop_pot_lift_lid"),
    ),
    "RoboCasa saucepans": tuple(
        (f"robocasa_saucepan_{suffix}", f"robocasa_lid_{suffix}")
        for suffix in ("002", "003", "004", "006", "008", "013")
    ),
}


def _convex_hull(points: np.ndarray) -> np.ndarray:
    points = np.unique(np.asarray(points, dtype=float), axis=0)
    if points.shape[0] <= 2:
        return points
    ordered = points[np.lexsort((points[:, 1], points[:, 0]))]

    def cross(origin: np.ndarray, first: np.ndarray, second: np.ndarray) -> float:
        first_delta = first - origin
        second_delta = second - origin
        return float(first_delta[0] * second_delta[1] - first_delta[1] * second_delta[0])

    lower: list[np.ndarray] = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper: list[np.ndarray] = []
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1])


def _circle_points(radius: float, count: int = 24) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    return np.column_stack((radius * np.cos(angles), radius * np.sin(angles), np.zeros(count)))


def _sphere_points(radius: float) -> np.ndarray:
    points = []
    for z in (-1.0, -0.5, 0.0, 0.5, 1.0):
        ring_radius = math.sqrt(max(1.0 - z * z, 0.0))
        for angle in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
            points.append((radius * ring_radius * math.cos(angle), radius * ring_radius * math.sin(angle), radius * z))
    return np.asarray(points)


def _geom_world_points(model: mujoco.MjModel, data: mujoco.MjData, geom_id: int) -> np.ndarray:
    geom_type = int(model.geom_type[geom_id])
    size = model.geom_size[geom_id]
    if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
        local = np.array([
            (sx * size[0], sy * size[1], sz * size[2])
            for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)
        ])
    elif geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        local = _sphere_points(float(size[0]))
    elif geom_type in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
        rings = []
        for z in (-float(size[1]), float(size[1])):
            ring = _circle_points(float(size[0]))
            ring[:, 2] = z
            rings.append(ring)
        local = np.vstack(rings)
        if geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            sphere = _sphere_points(float(size[0]))
            local = np.vstack((local, sphere + (0.0, 0.0, -float(size[1])), sphere + (0.0, 0.0, float(size[1]))))
    elif geom_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        local = _sphere_points(1.0) * size
    elif geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
        mesh_id = int(model.geom_dataid[geom_id])
        address = int(model.mesh_vertadr[mesh_id])
        count = int(model.mesh_vertnum[mesh_id])
        local = model.mesh_vert[address:address + count].copy()
    else:
        local = _circle_points(float(model.geom_rbound[geom_id]))
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    return local @ rotation.T + data.geom_xpos[geom_id]


def _polygons_overlap(first: np.ndarray, second: np.ndarray) -> bool:
    edges = np.vstack((np.roll(first, -1, axis=0) - first, np.roll(second, -1, axis=0) - second))
    axes = np.column_stack((-edges[:, 1], edges[:, 0]))
    norms = np.linalg.norm(axes, axis=1)
    axes = axes[norms > 1e-12] / norms[norms > 1e-12, None]
    first_projection = first @ axes.T
    second_projection = second @ axes.T
    separated = (first_projection.max(axis=0) < second_projection.min(axis=0)) | (second_projection.max(axis=0) < first_projection.min(axis=0))
    return not bool(np.any(separated))


def _points_to_polygon_edges(points: np.ndarray, polygon: np.ndarray) -> float:
    starts = polygon
    deltas = np.roll(polygon, -1, axis=0) - polygon
    denominator = np.einsum("ij,ij->i", deltas, deltas)
    relative = points[:, None, :] - starts[None, :, :]
    numerator = np.einsum("pij,ij->pi", relative, deltas)
    fractions = np.divide(numerator, denominator[None, :], out=np.zeros_like(numerator), where=denominator[None, :] > 1e-16)
    fractions = np.clip(fractions, 0.0, 1.0)
    nearest = starts[None, :, :] + fractions[:, :, None] * deltas[None, :, :]
    distances = np.linalg.norm(points[:, None, :] - nearest, axis=2)
    return float(np.min(distances))


def polygon_distance(first: np.ndarray, second: np.ndarray) -> float:
    if _polygons_overlap(first, second):
        return 0.0
    return min(_points_to_polygon_edges(first, second), _points_to_polygon_edges(second, first))


class ObjectLayoutRandomizer:
    """Randomize all active object groups in XY and world-Z yaw only."""

    _RNG_STREAM_ID = 0x4F424A454354  # "OBJECT", independent of other domains.

    def __init__(
        self,
        model: mujoco.MjModel,
        scene_manager: SceneManager,
        workspace: PandaWorkspace | None = None,
        limits: ObjectLayoutLimits | None = None,
    ) -> None:
        self.model = model
        self.scene_manager = scene_manager
        self.workspace = workspace or PandaWorkspace()
        self.limits = limits or ObjectLayoutLimits()
        self._table_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
        if self._table_body_id < 0:
            raise RuntimeError("Object randomization requires work_surface")
        table_geoms = np.flatnonzero(model.geom_bodyid == self._table_body_id)
        if table_geoms.size == 0:
            raise RuntimeError("work_surface has no geometry")
        self._table_geom_id = int(table_geoms[np.argmax(np.prod(model.geom_size[table_geoms, :2], axis=1))])

    def _table_bounds(self, data: mujoco.MjData) -> tuple[np.ndarray, float]:
        geom_id = self._table_geom_id
        center = data.geom_xpos[geom_id]
        rotation = data.geom_xmat[geom_id].reshape(3, 3)
        half = np.abs(rotation[:2]) @ self.model.geom_size[geom_id]
        bounds = np.array(((center[0] - half[0], center[0] + half[0]), (center[1] - half[1], center[1] + half[1])))
        table_height = float(center[2] + np.abs(rotation[2]) @ self.model.geom_size[geom_id])
        return bounds, table_height

    def _groups(self, data: mujoco.MjData) -> tuple[_GroupTemplate, ...]:
        objects = {item.body_name: item for item in self.scene_manager.layout_objects(data)}
        configured = _BOUND_GROUPS.get(self.scene_manager.current_name, ())
        member_groups: list[tuple[str, ...]] = [group for group in configured if all(name in objects for name in group)]
        already_grouped = {name for group in member_groups for name in group}
        member_groups.extend((name,) for name in objects if name not in already_grouped)

        templates = []
        for names in member_groups:
            members = tuple(objects[name] for name in names)
            anchor = np.mean([member.position[:2] for member in members], axis=0)
            points = []
            for member in members:
                contact_geoms = [
                    int(geom_id) for geom_id in member.geom_ids
                    if self.model.geom_contype[geom_id] or self.model.geom_conaffinity[geom_id]
                ]
                if not contact_geoms:
                    contact_geoms = [int(geom_id) for geom_id in member.geom_ids]
                for geom_id in contact_geoms:
                    points.append(_geom_world_points(self.model, data, geom_id)[:, :2])
            footprint = _convex_hull(np.vstack(points))
            if footprint.shape[0] < 3:
                centre = np.mean(footprint, axis=0)
                footprint = centre + np.array(((-0.01, -0.01), (0.01, -0.01), (0.01, 0.01), (-0.01, 0.01)))
            templates.append(_GroupTemplate(members, anchor, footprint - anchor))
        # Largest footprints are placed first to make dense scenes reliable.
        templates.sort(key=lambda group: (-float(np.ptp(group.footprint_local[:, 0]) * np.ptp(group.footprint_local[:, 1])), group.members[0].body_name))
        return tuple(templates)

    @staticmethod
    def _rotate(points: np.ndarray, yaw: float) -> np.ndarray:
        cosine, sine = math.cos(yaw), math.sin(yaw)
        rotation = np.array(((cosine, -sine), (sine, cosine)))
        return points @ rotation.T

    def _valid_footprint(
        self,
        footprint: np.ndarray,
        table_bounds: np.ndarray,
        outer_reach: float,
        accepted: list[np.ndarray],
    ) -> bool:
        margin = self.limits.table_edge_margin_m
        if np.any(footprint[:, 0] < table_bounds[0, 0] + margin) or np.any(footprint[:, 0] > table_bounds[0, 1] - margin):
            return False
        if np.any(footprint[:, 1] < table_bounds[1, 0] + margin) or np.any(footprint[:, 1] > table_bounds[1, 1] - margin):
            return False
        radii = np.linalg.norm(footprint, axis=1)
        if np.any(radii > outer_reach) or np.any(radii < self.workspace.minimum_planar_reach_m):
            return False
        return all(polygon_distance(footprint, other) >= self.limits.minimum_clearance_m for other in accepted)

    def _preferred_distribution(self, table_bounds: np.ndarray, outer_reach: float) -> tuple[np.ndarray, np.ndarray]:
        """Blend table centre with the middle of the Panda reach annulus."""
        table_center = np.mean(table_bounds, axis=1)
        direction_norm = float(np.linalg.norm(table_center))
        direction = np.array((1.0, 0.0)) if direction_norm <= 1e-12 else table_center / direction_norm
        preferred_radius = 0.5 * (self.workspace.minimum_planar_reach_m + outer_reach)
        reach_center = preferred_radius * direction
        preferred = 0.5 * (table_center + reach_center)
        margin = self.limits.table_edge_margin_m
        preferred = np.clip(preferred, table_bounds[:, 0] + margin, table_bounds[:, 1] - margin)
        span = table_bounds[:, 1] - table_bounds[:, 0]
        standard_deviation = span * np.asarray(self.limits.position_std_fraction)
        return preferred, standard_deviation

    def _apply_group(self, data: mujoco.MjData, group: _GroupTemplate, anchor: np.ndarray, yaw: float) -> None:
        yaw_quaternion = np.array((math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)))
        for member in group.members:
            position = member.position.copy()
            position[:2] = anchor + self._rotate((member.position[:2] - group.anchor_xy)[None, :], yaw)[0]
            quaternion = np.empty(4)
            mujoco.mju_mulQuat(quaternion, yaw_quaternion, member.quaternion)
            self.scene_manager.set_layout_pose(data, member.body_name, position, quaternion)

    def apply(self, data: mujoco.MjData, seed: int) -> RandomizedObjectLayout:
        if seed < -1:
            raise ValueError("Domain seed must be -1 (disabled) or a non-negative integer")
        # Always start from the scene's nominal pose at the current table offset.
        self.scene_manager.activate(data, self.scene_manager.current_name)
        table_bounds, table_height = self._table_bounds(data)
        outer_reach = self.workspace.planar_outer_radius(table_height)
        preferred_center, position_std = self._preferred_distribution(table_bounds, outer_reach)
        if seed == -1:
            return RandomizedObjectLayout(
                seed, table_bounds, (self.workspace.minimum_planar_reach_m, outer_reach),
                preferred_center, position_std, (), self.limits.minimum_clearance_m,
            )

        scene_stream = zlib.crc32(self.scene_manager.current_name.encode("utf-8"))
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence((int(seed), self._RNG_STREAM_ID, scene_stream))))
        groups = self._groups(data)
        for _ in range(self.limits.maximum_layout_attempts):
            accepted: list[np.ndarray] = []
            placements: list[tuple[_GroupTemplate, np.ndarray, float, np.ndarray]] = []
            successful = True
            for group in groups:
                for _ in range(self.limits.maximum_group_attempts):
                    anchor = rng.normal(preferred_center, position_std)
                    yaw = float(rng.uniform(-np.pi, np.pi))
                    footprint = self._rotate(group.footprint_local, yaw) + anchor
                    if self._valid_footprint(footprint, table_bounds, outer_reach, accepted):
                        accepted.append(footprint)
                        placements.append((group, anchor, yaw, footprint))
                        break
                else:
                    successful = False
                    break
            if successful:
                for group, anchor, yaw, _ in placements:
                    self._apply_group(data, group, anchor, yaw)
                mujoco.mj_forward(self.model, data)
                minimum = min(
                    (polygon_distance(first, second) for index, first in enumerate(accepted) for second in accepted[index + 1:]),
                    default=float("inf"),
                )
                return RandomizedObjectLayout(
                    seed, table_bounds, (self.workspace.minimum_planar_reach_m, outer_reach),
                    preferred_center, position_std,
                    tuple(LayoutPlacement(tuple(member.body_name for member in group.members), anchor.copy(), yaw, footprint.copy()) for group, anchor, yaw, footprint in placements),
                    minimum,
                )
        raise RuntimeError(
            f"Could not place {len(groups)} object groups in {self.scene_manager.current_name!r} "
            f"with {self.limits.minimum_clearance_m:.3f} m clearance"
        )
