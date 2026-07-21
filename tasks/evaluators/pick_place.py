"""Privileged-state evaluators for pick-and-place tasks."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from tasks.predicates import (
    PickPlaceContactMonitor,
    body_free_joint_speeds,
    box_world_corners,
    contained_by_circle,
    speeds_within_limits,
)


def _required_id(
    model: mujoco.MjModel,
    object_type: mujoco.mjtObj,
    name: str,
) -> int:
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise RuntimeError(f"Task evaluator object is missing: {name}")
    return int(object_id)


class BlockToPlateEvaluator:
    """Evaluate blue-block placement independently of the executing policy.

    The same evaluator is consumed by demonstration collection and benchmark
    runners, ensuring that train-data filtering and policy scoring use exactly
    the same task semantics.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        stable_frames: int = 5,
        linear_speed_limit_m_s: float = 0.03,
        angular_speed_limit_rad_s: float = 0.30,
        plate_edge_margin_m: float = 0.003,
    ) -> None:
        if stable_frames <= 0:
            raise ValueError("stable_frames must be positive")
        self.model = model
        self.stable_frames = int(stable_frames)
        self.linear_speed_limit_m_s = float(linear_speed_limit_m_s)
        self.angular_speed_limit_rad_s = float(angular_speed_limit_rad_s)
        self.plate_edge_margin_m = float(plate_edge_margin_m)
        self.target_body = _required_id(
            model, mujoco.mjtObj.mjOBJ_BODY, "teleop_tall_block",
        )
        self.target_geom = _required_id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "teleop_tall_block_geom",
        )
        self.plate_geom = _required_id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "teleop_plate_top",
        )
        self.table_body = _required_id(
            model, mujoco.mjtObj.mjOBJ_BODY, "work_surface",
        )
        self.contacts = PickPlaceContactMonitor(
            model,
            target_body_name="teleop_tall_block",
            receptacle_body_name="teleop_plate",
            distractor_body_names=("teleop_cube", "teleop_ball", "teleop_cylinder"),
        )
        self._stable_count = 0
        self._success = False
        self._subgoals = {
            "grasped": False,
            "lifted": False,
            "over_target": False,
            "released": False,
            "placed": False,
            "stable": False,
        }
        self._last_conditions: dict[str, Any] = {}

    @property
    def collision(self):
        return self.contacts.collision

    def observe_contacts(self, data: mujoco.MjData, frame_index: int) -> None:
        """Inspect contacts after every physics step so brief impacts are kept."""
        self.contacts.observe(data, frame_index)

    def observe_frame(self, data: mujoco.MjData, gripper_closed: bool) -> None:
        corners = box_world_corners(self.model, data, self.target_geom)
        plate_center = data.geom_xpos[self.plate_geom]
        plate_radius = float(self.model.geom_size[self.plate_geom, 0])
        inside_xy, maximum_corner_radius = contained_by_circle(
            corners[:, :2], plate_center[:2], plate_radius, self.plate_edge_margin_m,
        )

        target_bottom = float(np.min(corners[:, 2]))
        plate_surface = float(
            plate_center[2] + self.model.geom_size[self.plate_geom, 1]
        )
        valid_height = plate_surface - 0.006 <= target_bottom <= plate_surface + 0.020

        linear_speed, angular_speed = body_free_joint_speeds(
            self.model, data, self.target_body,
        )
        stable = speeds_within_limits(
            linear_speed, angular_speed,
            self.linear_speed_limit_m_s, self.angular_speed_limit_rad_s,
        )
        finger_contacts = self.contacts.finger_target_contacts(data)
        grasped = bool(
            gripper_closed and finger_contacts == self.contacts.finger_bodies
        )
        released = bool(not gripper_closed and not finger_contacts)

        table_geom = int(self.model.body_geomadr[self.table_body])
        table_surface = float(
            data.geom_xpos[table_geom, 2] + self.model.geom_size[table_geom, 2]
        )
        lifted = target_bottom > table_surface + 0.010
        placed = inside_xy and valid_height
        for name, value in {
            "grasped": grasped,
            "lifted": lifted,
            "over_target": inside_xy,
            "released": released,
            "placed": placed,
        }.items():
            self._subgoals[name] = self._subgoals[name] or bool(value)

        valid_final = placed and released and stable and self.collision is None
        self._stable_count = self._stable_count + 1 if valid_final else 0
        if self._stable_count >= self.stable_frames:
            self._success = True
            self._subgoals["stable"] = True
        self._last_conditions = {
            "inside_plate": inside_xy,
            "valid_height": bool(valid_height),
            "released": released,
            "stable_now": stable,
            "stable_frames": self._stable_count,
            "maximum_corner_radius_m": maximum_corner_radius,
            "plate_usable_radius_m": plate_radius - self.plate_edge_margin_m,
            "target_bottom_z_m": target_bottom,
            "plate_surface_z_m": plate_surface,
            "linear_speed_m_s": linear_speed,
            "angular_speed_rad_s": angular_speed,
        }

    @property
    def success(self) -> bool:
        return self._success and self.collision is None

    @property
    def should_abort(self) -> bool:
        return self.collision is not None

    def result(self, executor_finished: bool, timed_out: bool = False) -> dict[str, Any]:
        task_success = self.success and executor_finished
        if self.collision is not None:
            reason = self.collision.category
        elif task_success:
            reason = "success"
        elif timed_out:
            reason = "timeout"
        elif not executor_finished:
            reason = "planner_incomplete"
        elif not self._subgoals["grasped"]:
            reason = "grasp_failed"
        elif not self._subgoals["released"]:
            reason = "release_failed"
        elif not self._subgoals["placed"]:
            reason = "placement_failed"
        else:
            reason = "unstable_placement"
        return {
            "success": task_success,
            "termination_reason": reason,
            "subgoals": dict(self._subgoals),
            "final_conditions": dict(self._last_conditions),
            "collision": None if self.collision is None else self.collision.as_dict(),
        }

