"""Seed-variant-aware trajectories for removing and replacing a pot lid."""

from __future__ import annotations

import mujoco
import numpy as np

from ...simulation.robot import RobotHandles
from ...simulation.randomization.objects import (
    body_planar_footprint,
    polygon_distance,
)
from .pick_place import (
    _plan_top_pick,
    append_blended_motion,
    append_dwell,
    gripper_vertical_envelope,
)
from .types import MotionLimits, PlanningInfeasibleError, TaskFrame


_LID_HALF_HEIGHT_M = 0.0032
_SEATED_LID_Z_OFFSET_M = 0.072
_TRANSFER_CLEARANCE_M = 0.100
_TABLE_RELEASE_CLEARANCE_M = 0.002
_NON_PANDA_GRASP_BOTTOM_CLEARANCE_M = 0.002
# Surface-to-surface clearances, not distances between body origins. Reserve
# covers up to 10 mm/axis placement and 4 mm/axis grasp perturbations, plus
# a small tracking allowance. These settings are shared by UI and offline.
LID_TABLE_EDGE_CLEARANCE_M = 0.030
LID_OBSTACLE_CLEARANCE_M = 0.050
LID_PLACEMENT_RESERVE_M = 0.025
# Avoid the folded inner workspace where a Cartesian target can be nominally
# solvable but poorly tracked while carrying the large lid.  This radius is
# comfortably inside all three supported arms' tabletop workspaces.
_PREFERRED_RELEASE_RADIUS_M = 0.58


def active_pot_lid_variant(model: mujoco.MjModel) -> tuple[str, str, str]:
    """Return ``(kind, pot body, lid body)`` for the one visible variant."""
    variants = (
        ("cylindrical", "teleop_pot", "teleop_pot_lid"),
        ("handle", "teleop_pot_lift", "teleop_pot_lift_lid"),
    )
    active: list[tuple[str, str, str]] = []
    for variant in variants:
        lid_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, variant[2])
        if lid_id < 0:
            continue
        descendants = [
            body_id for body_id in range(model.nbody)
            if _is_descendant(model, body_id, int(lid_id))
        ]
        geom_ids = np.flatnonzero(np.isin(model.geom_bodyid, descendants))
        if np.any(model.geom_contype[geom_ids] != 0):
            active.append(variant)
    if len(active) != 1:
        raise RuntimeError(f"Expected one active pot/lid variant, found {active}")
    return active[0]


def _is_descendant(model: mujoco.MjModel, candidate: int, root: int) -> bool:
    while candidate > root:
        candidate = int(model.body_parentid[candidate])
    return candidate == root


def _id(model: mujoco.MjModel, object_type: mujoco.mjtObj, name: str) -> int:
    result = int(mujoco.mj_name2id(model, object_type, name))
    if result < 0:
        raise RuntimeError(f"Pot-lid task object is missing: {name}")
    return result


def _downward_rotation(current_rotation: np.ndarray, closing_axis: np.ndarray, sign_index=None) -> np.ndarray:
    axis = np.asarray(closing_axis, dtype=float).copy()
    axis[2] = 0.0
    axis /= max(float(np.linalg.norm(axis)), 1e-12)
    if (sign_index == 1 if sign_index is not None else axis @ current_rotation[:, 1] < 0.0):
        axis *= -1.0
    tool_z = np.array((0.0, 0.0, -1.0))
    tool_x = np.cross(axis, tool_z)
    tool_x /= np.linalg.norm(tool_x)
    return np.column_stack((tool_x, axis, tool_z))


def _table_bounds(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, float]:
    table = _id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    geom = int(model.body_geomadr[table])
    center = data.geom_xpos[geom]
    half = np.abs(data.geom_xmat[geom].reshape(3, 3)) @ model.geom_size[geom]
    return np.array((center[:2] - half[:2], center[:2] + half[:2])), float(
        center[2] + half[2]
    )


def _beside_pot_xy(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pot_id: int,
    pot_xy: np.ndarray,
    robot_base_xy: np.ndarray,
) -> np.ndarray:
    bounds, _ = _table_bounds(model, data)
    pot_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, pot_id)
    footprint = _id(model, mujoco.mjtObj.mjOBJ_SITE, f"{pot_name}_lid_footprint")
    lid_radius = float(model.site_size[footprint, 0])
    edge_margin = LID_TABLE_EDGE_CLEARANCE_M + LID_PLACEMENT_RESERVE_M
    obstacle_margin = LID_OBSTACLE_CLEARANCE_M + LID_PLACEMENT_RESERVE_M
    lower = bounds[0] + lid_radius + edge_margin
    upper = bounds[1] - lid_radius - edge_margin
    obstacles = [(pot_name, body_planar_footprint(
        model, data, pot_id, include_visual_geoms=True,
    ))]
    # The long task uses the exact same lid planner. Its pickup pear must
    # remain accessible after the lid is put down, including visible shape.
    pear = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fruit_task_pear"))
    if pear >= 0:
        geoms = np.flatnonzero(model.geom_bodyid == pear)
        if np.any((model.geom_contype[geoms] != 0) | (model.geom_conaffinity[geoms] != 0)):
            obstacles.append(("fruit_task_pear", body_planar_footprint(
                model, data, pear, include_visual_geoms=True,
            )))
    angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    unit_directions = np.column_stack((np.cos(angles), np.sin(angles)))
    lid_angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    # Circumscribed polygon: the clearance check must not under-approximate
    # the circular edge between adjacent vertices.
    lid_footprint_local = (lid_radius / np.cos(np.pi / 64)) * np.column_stack((
        np.cos(lid_angles), np.sin(lid_angles),
    ))
    feasible: list[tuple[float, np.ndarray]] = []
    # Search outward across the usable tabletop, rather than stopping at
    # 38 cm from the pot when the pear blocks the nearby release region.
    corners = np.array([(x, y) for x in (bounds[0, 0], bounds[1, 0])
                        for y in (bounds[0, 1], bounds[1, 1])])
    maximum_offset = float(np.max(np.linalg.norm(corners - pot_xy, axis=1)))
    for offset in np.arange(0.24, maximum_offset + 0.02, 0.02):
        for direction in unit_directions:
            point = pot_xy + float(offset) * direction
            if np.any(point < lower) or np.any(point > upper):
                continue
            lid_footprint = lid_footprint_local + point
            if any(polygon_distance(lid_footprint, outline) < obstacle_margin
                   for _, outline in obstacles):
                continue
            feasible.append((float(offset), point))
        if feasible:
            break
    if not feasible:
        raise PlanningInfeasibleError(
            "No safe tabletop lid destination: require full lid edge clearance "
            f"{edge_margin:.3f} m from the table and {obstacle_margin:.3f} m "
            f"from {', '.join(name for name, _ in obstacles)}",
        )
    # At equal pot clearance, prefer the arm's well-conditioned middle
    # workspace.  The former nearest-to-base rule selected folded-arm poses
    # that SQP could not track reliably while carrying the lid.
    return min(feasible, key=lambda item: (
        item[0],
        abs(float(np.linalg.norm(item[1] - robot_base_xy))
            - _PREFERRED_RELEASE_RADIUS_M),
        abs(float(item[1][1] - robot_base_xy[1])),
    ))[1].copy()


def lid_table_destination(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: RobotHandles,
    *,
    expected_kind: str | None = None,
) -> np.ndarray:
    """Return an upright lid pose clear of table edges, complete pot and pear."""
    kind, pot_name, _ = active_pot_lid_variant(model)
    if expected_kind is not None and kind != expected_kind:
        raise RuntimeError(
            f"Lid destination requires {expected_kind!r}, active variant is {kind!r}",
        )
    pot_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, pot_name)
    _, table_top = _table_bounds(model, data)
    robot_root = int(model.body_rootid[int(handles.link_body_ids[0])])
    return np.array((
        *_beside_pot_xy(
            model,
            data,
            pot_id,
            data.xpos[pot_id, :2],
            data.xpos[robot_root, :2],
        ),
        table_top + _LID_HALF_HEIGHT_M + _TABLE_RELEASE_CLEARANCE_M,
    ))


class ManipulatePotLid:
    """Top-grasp the active lid and either uncover or cover its pot."""

    def __init__(
        self,
        model: mujoco.MjModel,
        handles: RobotHandles,
        *,
        close_pot: bool,
        expected_kind: str | None = None,
    ) -> None:
        self.model = model
        self.handles = handles
        self.close_pot = bool(close_pot)
        self.expected_kind = expected_kind

    def plan(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
        *, candidate_index: int | None = None,
    ) -> tuple[TaskFrame, ...]:
        kind, pot_name, lid_name = active_pot_lid_variant(self.model)
        if self.expected_kind is not None and kind != self.expected_kind:
            raise RuntimeError(
                f"Pot-lid plan requires {self.expected_kind!r}, active variant is {kind!r}",
            )
        pot_id = _id(self.model, mujoco.mjtObj.mjOBJ_BODY, pot_name)
        lid_id = _id(self.model, mujoco.mjtObj.mjOBJ_BODY, lid_name)
        # Semantic contact dimensions remain meaningful for both a frustum
        # mesh knob and a rectangular bridge bar; mesh PCA bounds do not.
        grasp_site = _id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{lid_name}_grasp_site")
        grasp_center = data.site_xpos[grasp_site].copy()
        grasp_radius = float(max(self.model.site_size[grasp_site, :2]))
        grasp_vertical_half_extent = float(self.model.site_size[grasp_site, 2])
        closing_axis = (
            current_rotation[:, 1]
            if kind == "cylindrical"
            else data.site_xmat[grasp_site].reshape(3, 3)[:, 1]
        )
        rotation = _downward_rotation(current_rotation, closing_axis)
        if candidate_index is not None:
            if kind != "handle" or type(candidate_index) is not int or candidate_index not in (0, 1):
                raise ValueError("Explicit lid candidates require a handle lid and index 0/1")
            # Use a fixed object-axis sign, not a sign selected from live EE yaw.
            rotation = _downward_rotation(current_rotation, closing_axis, candidate_index)
        envelope = gripper_vertical_envelope(self.model, self.handles)
        # Panda's short pads use the shallowest legal U-handle alignment.  The
        # xArm and Robotiq fingers are much longer and their TCPs sit higher in
        # the gripper: that same formula lowers the EE until the fingers hit
        # the lid.  For those grippers, place the closed fingertip bottom just
        # inside the grasp entity's lower edge, independent of TCP geometry.
        if self.handles.spec.uid != "panda":
            grasp_offset = (
                envelope.closed_finger_bottom_z_offset_m
                - grasp_vertical_half_extent
                + _NON_PANDA_GRASP_BOTTOM_CLEARANCE_M
            )
        else:
            # Align the pad's upper edge with the wooden contact region's top.
            # On the flared knob this keeps the pads off its narrower neck.
            grasp_offset = envelope.object_center_offset_range(
                grasp_vertical_half_extent
            )[1]
        pick = _plan_top_pick(
            grasp_center,
            grasp_vertical_half_extent,
            grasp_radius,
            envelope,
            rotation,
            current_position,
            current_rotation,
            limits,
            0.100,
            _TRANSFER_CLEARANCE_M,
            "pot lid",
            lid_id,
            gripper_offset_z_m=grasp_offset,
        )

        lid_position = data.xpos[lid_id].copy()
        pot_position = data.xpos[pot_id].copy()
        handle_offset = grasp_center - lid_position
        ee_offset = pick.grasp_position - grasp_center
        if self.close_pot:
            interior = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, f"{pot_name}_interior_site",
            )
            seated_offset = (
                float(self.model.site_pos[interior, 2] + self.model.site_size[interior, 1]) + 0.004
                if interior >= 0 else _SEATED_LID_Z_OFFSET_M
            )
            destination_lid = np.array((
                pot_position[0],
                pot_position[1],
                pot_position[2] + seated_offset,
            ))
            final_phase = "Lower lid onto pot"
        else:
            destination_lid = lid_table_destination(
                self.model,
                data,
                self.handles,
                expected_kind=kind,
            )
            final_phase = "Lower lid onto table"
        place_position = destination_lid + handle_offset + ee_offset
        transfer = pick.lifted_position.copy()
        transfer[:2] = place_position[:2]
        transfer[2] = max(
            pick.lifted_position[2],
            place_position[2] + _TRANSFER_CLEARANCE_M,
            pot_position[2] + 0.152,
        )

        frames = list(pick.frames)
        append_blended_motion(
            frames, pick.lifted_position, pick.grasp_rotation,
            transfer, pick.grasp_rotation, True, "Move lid to destination", limits,
            start_speed_m_s=limits.linear_speed_m_s,
            end_speed_m_s=limits.linear_speed_m_s,
        )
        append_blended_motion(
            frames, transfer, pick.grasp_rotation,
            place_position, pick.grasp_rotation, True, final_phase, limits,
            start_speed_m_s=limits.linear_speed_m_s,
            end_speed_m_s=0.0,
        )
        append_dwell(
            frames, place_position, pick.grasp_rotation,
            False, "Release pot lid", 12,
        )
        return tuple(frames)


__all__ = (
    "ManipulatePotLid",
    "active_pot_lid_variant",
    "lid_table_destination",
)
