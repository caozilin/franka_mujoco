"""Pick a lying cylinder, align it with, and release it into a narrow box."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from ...simulation.robot import RobotHandles
from .paper_placement import PlaceBlockOnPaper
from .pick_place import append_blended_motion, append_dwell
from .types import MotionLimits, TaskFrame


_BOX_HEIGHT_M = 0.052
_DROP_CLEARANCE_ABOVE_RIM_M = 0.010


def _required_id(
    model: mujoco.MjModel,
    object_type: mujoco.mjtObj,
    name: str,
) -> int:
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise RuntimeError(f"Cylinder-to-box planner object is missing: {name}")
    return int(object_id)


def _active_pair(model: mujoco.MjModel) -> tuple[str, str, str]:
    active_cylinders: list[str] = []
    active_boxes: list[str] = []
    for body_id in range(model.nbody):
        name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, body_id,
        ) or ""
        geom_ids = np.flatnonzero(model.geom_bodyid == body_id)
        if not np.any(model.geom_contype[geom_ids] != 0):
            continue
        if name.startswith("narrow_box_cylinder_"):
            active_cylinders.append(name)
        elif name.startswith("narrow_box_"):
            active_boxes.append(name)
    if len(active_cylinders) != 1 or len(active_boxes) != 1:
        raise RuntimeError(
            "Expected one active cylinder and one matching narrow box, found "
            f"{active_cylinders=} and {active_boxes=}",
        )
    size = active_cylinders[0].removeprefix("narrow_box_cylinder_")
    expected_box = f"narrow_box_{size}"
    if active_boxes[0] != expected_box:
        raise RuntimeError(
            f"Cylinder {active_cylinders[0]!r} requires {expected_box!r}, "
            f"not {active_boxes[0]!r}",
        )
    return active_cylinders[0], active_boxes[0], size


def _limited(limits: MotionLimits, linear_speed_m_s: float) -> MotionLimits:
    return MotionLimits(
        linear_speed_m_s=min(limits.linear_speed_m_s, linear_speed_m_s),
        angular_speed_rad_s=limits.angular_speed_rad_s,
        command_rate_hz=limits.command_rate_hz,
    )


def _horizontal_alignment_delta(
    source_axis: np.ndarray,
    target_axis: np.ndarray,
) -> float:
    """Return the nearest yaw aligning two unoriented horizontal axes."""
    source = float(np.arctan2(source_axis[1], source_axis[0]))
    target = float(np.arctan2(target_axis[1], target_axis[0]))
    return float((target - source + 0.5 * np.pi) % np.pi - 0.5 * np.pi)


class PlaceCylinderInNarrowBox:
    """Plan the task from live cylinder and box poses."""

    def __init__(self, model: mujoco.MjModel, handles: RobotHandles) -> None:
        self.model = model
        self.handles = handles

    def _placement_frames(
        self,
        data: mujoco.MjData,
        pick,
        cylinder_name: str,
        box_name: str,
        limits: MotionLimits,
    ) -> tuple[TaskFrame, ...]:
        cylinder_body = _required_id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, cylinder_name,
        )
        cylinder_geom = _required_id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM,
            f"{cylinder_name}_geom",
        )
        box_body = _required_id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, box_name,
        )
        interior_site = _required_id(
            self.model, mujoco.mjtObj.mjOBJ_SITE,
            f"{box_name}_interior_site",
        )

        object_rotation = data.xmat[cylinder_body].reshape(3, 3).copy()
        box_rotation = data.xmat[box_body].reshape(3, 3).copy()
        yaw = _horizontal_alignment_delta(
            object_rotation[:, 2], box_rotation[:, 0],
        )
        cosine, sine = math.cos(yaw), math.sin(yaw)
        yaw_rotation = np.array((
            (cosine, -sine, 0.0),
            (sine, cosine, 0.0),
            (0.0, 0.0, 1.0),
        ))
        placement_rotation = yaw_rotation @ pick.grasp_rotation

        object_center = data.geom_xpos[cylinder_geom].copy()
        object_in_gripper = pick.grasp_rotation.T @ (
            object_center - pick.grasp_position
        )
        radius = float(self.model.geom_size[cylinder_geom, 0])
        desired_center = data.site_xpos[interior_site].copy()
        # Use the near half of the long-axis clearance.  The 15 mm offset is
        # shared by all matched sizes (each has 25 mm clearance per end) and
        # avoids a folded Panda wrist at the far-centre release pose.
        desired_center -= 0.015 * box_rotation[:, 0]
        desired_center[2] = (
            float(data.xpos[box_body, 2])
            + _BOX_HEIGHT_M
            + radius
            + _DROP_CLEARANCE_ABOVE_RIM_M
        )
        release_position = (
            desired_center - placement_rotation @ object_in_gripper
        )

        transfer_height = max(
            float(pick.lifted_position[2]),
            float(release_position[2] + 0.100),
            float(data.xpos[box_body, 2] + _BOX_HEIGHT_M + 0.160),
            0.510,
        )
        raised = pick.lifted_position.copy()
        raised[2] = transfer_height
        above = release_position.copy()
        above[2] = transfer_height
        lift_limits = _limited(limits, 0.100)
        transfer_limits = MotionLimits(
            linear_speed_m_s=min(limits.linear_speed_m_s, 0.080),
            angular_speed_rad_s=min(
                limits.angular_speed_rad_s, math.radians(30.0),
            ),
            command_rate_hz=limits.command_rate_hz,
        )
        lower_limits = _limited(limits, 0.045)

        frames: list[TaskFrame] = []
        if transfer_height > pick.lifted_position[2] + 1e-9:
            append_blended_motion(
                frames,
                pick.lifted_position,
                pick.grasp_rotation,
                raised,
                pick.grasp_rotation,
                True,
                "Raise cylinder to transfer height",
                lift_limits,
                start_speed_m_s=lift_limits.linear_speed_m_s,
                end_speed_m_s=lift_limits.linear_speed_m_s,
            )
        append_blended_motion(
            frames,
            raised,
            pick.grasp_rotation,
            above,
            placement_rotation,
            True,
            "Align cylinder above narrow box",
            transfer_limits,
            start_speed_m_s=lift_limits.linear_speed_m_s,
            end_speed_m_s=lower_limits.linear_speed_m_s,
        )
        append_blended_motion(
            frames,
            above,
            placement_rotation,
            release_position,
            placement_rotation,
            True,
            "Lower cylinder over narrow box",
            lower_limits,
            start_speed_m_s=lower_limits.linear_speed_m_s,
            end_speed_m_s=0.0,
        )
        append_dwell(
            frames,
            release_position,
            placement_rotation,
            True,
            "Hold cylinder aligned over narrow box",
            8,
        )
        release_phase = "Release cylinder into narrow box"
        append_dwell(
            frames,
            release_position,
            placement_rotation,
            False,
            release_phase,
            20,
        )
        retreat = release_position.copy()
        retreat[2] += 0.100
        append_blended_motion(
            frames,
            release_position,
            placement_rotation,
            retreat,
            placement_rotation,
            False,
            release_phase,
            lift_limits,
            start_speed_m_s=0.0,
            end_speed_m_s=lift_limits.linear_speed_m_s,
        )
        # Keep the release phase name through settling so the shared training
        # runtime includes the retreat and the final wait before terminating.
        append_dwell(
            frames,
            retreat,
            placement_rotation,
            False,
            release_phase,
            15,
        )
        return tuple(frames)

    def plan(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
    ) -> tuple[TaskFrame, ...]:
        cylinder_name, box_name, _ = _active_pair(self.model)
        cylinder_geom_name = f"{cylinder_name}_geom"
        selector = PlaceBlockOnPaper(
            self.model, self.handles, object_label="cylinder",
        )
        picks = selector._lying_pick_candidates(
            data,
            cylinder_name,
            cylinder_geom_name,
            "cylinder",
            current_position,
            current_rotation,
            limits,
        )
        pick, placement = selector.select_lying_pick_for_suffix(
            data,
            picks,
            lambda candidate: self._placement_frames(
                data, candidate, cylinder_name, box_name, limits,
            ),
        )
        return (*pick.frames, *placement)


__all__ = ("PlaceCylinderInNarrowBox",)
