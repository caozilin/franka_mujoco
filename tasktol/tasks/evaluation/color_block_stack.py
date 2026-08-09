"""Privileged evaluation for ordered three-cube stacking."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from .predicates import body_free_joint_speeds, speeds_within_limits
from .types import CollisionEvent


_COLORS = ("red", "green", "purple")
_EDGE_M = 0.040
_MAXIMUM_BASE_CENTER_OFFSET_M = 0.020
_MAXIMUM_LAYER_CENTER_OFFSET_M = 0.029


def _required_id(
    model: mujoco.MjModel,
    object_type: mujoco.mjtObj,
    name: str,
) -> int:
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise RuntimeError(f"Color-stack evaluator object is missing: {name}")
    return int(object_id)


def _subtree(model: mujoco.MjModel, root: int) -> set[int]:
    result: set[int] = set()
    for candidate in range(model.nbody):
        current = candidate
        while current > root:
            current = int(model.body_parentid[current])
        if current == root:
            result.add(candidate)
    return result


class ColorBlockStackEvaluator:
    """Require red-green-purple order, alignment, contact and stability."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData | None,
        *,
        stable_frames: int = 5,
    ) -> None:
        self.model = model
        self.block_bodies = {
            color: _required_id(
                model, mujoco.mjtObj.mjOBJ_BODY, f"stack_cube_{color}",
            )
            for color in _COLORS
        }
        self.block_geoms = {
            color: _required_id(
                model, mujoco.mjtObj.mjOBJ_GEOM,
                f"stack_cube_{color}_geom",
            )
            for color in _COLORS
        }
        self.paper_geom = _required_id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "stack_paper_target_geom",
        )
        table_body = _required_id(
            model, mujoco.mjtObj.mjOBJ_BODY, "work_surface",
        )
        self.table_bodies = _subtree(model, table_body)
        self.table_geom = int(model.body_geomadr[table_body])
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link0") >= 0:
            robot_root, fingers = "link0", ("left_finger", "right_finger")
        elif mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link_base") >= 0:
            robot_root, fingers = "link_base", ("left_finger", "right_finger")
        else:
            robot_root, fingers = "base", ("rb_left_pad", "rb_right_pad")
        self.robot_bodies = _subtree(
            model, _required_id(model, mujoco.mjtObj.mjOBJ_BODY, robot_root),
        )
        self.finger_body_groups = tuple(
            _subtree(
                model, _required_id(model, mujoco.mjtObj.mjOBJ_BODY, name),
            )
            for name in fingers
        )
        self.finger_bodies = set().union(*self.finger_body_groups)
        self.require_yaw_alignment = robot_root != "link_base"
        self.block_body_set = set(self.block_bodies.values())
        self.stable_frames = int(stable_frames)
        self._stable_count = 0
        self._success = False
        self._collision: CollisionEvent | None = None
        self._grasped: set[str] = set()
        self._lifted: set[str] = set()
        self._initial_z = {
            color: (
                float(data.xpos[body_id, 2])
                if data is not None else 0.0
            )
            for color, body_id in self.block_bodies.items()
        }
        self._last_conditions: dict[str, Any] = {}

    @property
    def collision(self) -> CollisionEvent | None:
        return self._collision

    @property
    def success(self) -> bool:
        return self._success and self._collision is None

    @property
    def should_abort(self) -> bool:
        return self._collision is not None

    def _name(self, object_type: mujoco.mjtObj, object_id: int) -> str:
        return (
            mujoco.mj_id2name(self.model, object_type, object_id)
            or f"id_{object_id}"
        )

    def observe_contacts(
        self,
        data: mujoco.MjData,
        frame_index: int,
        time_s: float,
    ) -> None:
        if self._collision is not None:
            return
        for index in range(data.ncon):
            contact = data.contact[index]
            if float(contact.dist) > 1e-6:
                continue
            geom_a, geom_b = int(contact.geom1), int(contact.geom2)
            body_a = int(self.model.geom_bodyid[geom_a])
            body_b = int(self.model.geom_bodyid[geom_b])
            pair = {body_a, body_b}
            robot = next((body for body in pair if body in self.robot_bodies), None)
            other = next((body for body in pair if body != robot), None) if robot is not None else None
            category = None
            if robot is not None and other is not None:
                if other in self.table_bodies:
                    category = "robot_table_collision"
                elif other in self.block_body_set and robot not in self.finger_bodies:
                    category = "robot_block_collision"
            if category is not None:
                self._collision = CollisionEvent(
                    int(frame_index), float(time_s),
                    self._name(mujoco.mjtObj.mjOBJ_BODY, body_a),
                    self._name(mujoco.mjtObj.mjOBJ_BODY, body_b),
                    self._name(mujoco.mjtObj.mjOBJ_GEOM, geom_a),
                    self._name(mujoco.mjtObj.mjOBJ_GEOM, geom_b),
                    category,
                )
                return

    def _finger_contacts(self, data: mujoco.MjData, body: int) -> set[int]:
        contacts: set[int] = set()
        for index in range(data.ncon):
            contact = data.contact[index]
            if float(contact.dist) > 1e-6:
                continue
            bodies = {
                int(self.model.geom_bodyid[int(contact.geom1)]),
                int(self.model.geom_bodyid[int(contact.geom2)]),
            }
            if body in bodies:
                contacts.update(bodies & self.finger_bodies)
        return contacts

    def _body_contact(self, data: mujoco.MjData, first: int, second: int) -> bool:
        for index in range(data.ncon):
            contact = data.contact[index]
            if float(contact.dist) <= 1e-6 and {
                int(self.model.geom_bodyid[int(contact.geom1)]),
                int(self.model.geom_bodyid[int(contact.geom2)]),
            } == {first, second}:
                return True
        return False

    def observe_frame(
        self,
        data: mujoco.MjData,
        gripper_closed: bool,
        frame_index: int = 0,
        time_s: float = 0.0,
    ) -> None:
        del frame_index, time_s
        centers = {
            color: data.geom_xpos[geom].copy()
            for color, geom in self.block_geoms.items()
        }
        paper_center = data.geom_xpos[self.paper_geom]
        paper_rotation = data.geom_xmat[self.paper_geom].reshape(3, 3)
        local_xy = {
            color: ((center - paper_center) @ paper_rotation)[:2]
            for color, center in centers.items()
        }
        inside_paper = bool(np.all(
            np.abs(local_xy["red"])
            <= self.model.geom_size[self.paper_geom, :2] + 0.0005
        ))
        xy_aligned = bool(
            np.linalg.norm(centers["red"][:2] - paper_center[:2])
            <= _MAXIMUM_BASE_CENTER_OFFSET_M
            and np.linalg.norm(
                centers["green"][:2] - centers["red"][:2]
            ) <= _MAXIMUM_LAYER_CENTER_OFFSET_M
            and np.linalg.norm(
                centers["purple"][:2] - centers["green"][:2]
            ) <= _MAXIMUM_LAYER_CENTER_OFFSET_M
        )
        xy_errors = {
            color: float(np.linalg.norm(center[:2] - paper_center[:2]))
            for color, center in centers.items()
        }
        table_top = float(
            data.geom_xpos[self.table_geom, 2]
            + self.model.geom_size[self.table_geom, 2]
        )
        expected_z = {
            color: table_top + (level + 0.5) * _EDGE_M
            for level, color in enumerate(_COLORS)
        }
        height_errors = {
            color: abs(float(centers[color][2] - expected_z[color]))
            for color in _COLORS
        }
        correct_heights = all(error <= 0.008 for error in height_errors.values())
        upright_angles = {
            color: float(np.arccos(np.clip(
                data.geom_xmat[self.block_geoms[color]].reshape(3, 3)[:, 2]
                @ np.array((0.0, 0.0, 1.0)),
                -1.0, 1.0,
            )))
            for color in _COLORS
        }
        upright = all(angle <= np.deg2rad(12.0) for angle in upright_angles.values())
        yaw_alignment_errors_deg = {}
        for color in _COLORS:
            cube_rotation = data.geom_xmat[
                self.block_geoms[color]
            ].reshape(3, 3)
            relative = paper_rotation.T @ cube_rotation
            yaw_deg = float(np.degrees(
                np.arctan2(relative[1, 0], relative[0, 0])
            ))
            # A square has four equivalent directions; zero error means every
            # cube edge is parallel to one paper edge.
            yaw_alignment_errors_deg[color] = abs(
                (yaw_deg + 45.0) % 90.0 - 45.0
            )
        yaw_aligned = all(
            error <= 5.0 for error in yaw_alignment_errors_deg.values()
        )
        contacts = {
            "red_table": self._body_contact(
                data, self.block_bodies["red"],
                int(self.model.geom_bodyid[self.table_geom]),
            ),
            "red_green": self._body_contact(
                data, self.block_bodies["red"], self.block_bodies["green"],
            ),
            "green_purple": self._body_contact(
                data, self.block_bodies["green"], self.block_bodies["purple"],
            ),
        }
        stable = True
        released = not gripper_closed
        speeds: dict[str, tuple[float, float]] = {}
        for color, body in self.block_bodies.items():
            finger_contacts = self._finger_contacts(data, body)
            if gripper_closed and all(
                finger_contacts & group
                for group in self.finger_body_groups
            ):
                self._grasped.add(color)
            released = released and not finger_contacts
            if float(data.xpos[body, 2]) > self._initial_z[color] + 0.020:
                self._lifted.add(color)
            linear, angular = body_free_joint_speeds(self.model, data, body)
            speeds[color] = (linear, angular)
            stable = stable and speeds_within_limits(linear, angular, 0.025, 0.35)

        valid = (
            inside_paper
            and xy_aligned
            and correct_heights
            and upright
            and (yaw_aligned or not self.require_yaw_alignment)
            and all(contacts.values())
            and released
            and stable
        )
        self._stable_count = self._stable_count + 1 if valid else 0
        self._success = self._stable_count >= self.stable_frames
        self._last_conditions = {
            "inside_paper_region": inside_paper,
            "xy_aligned": xy_aligned,
            "xy_errors_m": xy_errors,
            "xy_offsets_m": {
                color: tuple(
                    float(value)
                    for value in centers[color][:2] - paper_center[:2]
                )
                for color in _COLORS
            },
            "correct_color_order": bool(
                centers["red"][2] < centers["green"][2] < centers["purple"][2]
            ),
            "correct_heights": correct_heights,
            "height_errors_m": height_errors,
            "upright": upright,
            "upright_angles_rad": upright_angles,
            "yaw_aligned_to_paper": yaw_aligned,
            "yaw_alignment_errors_deg": yaw_alignment_errors_deg,
            "support_contacts": contacts,
            "released": released,
            "stable": stable,
            "stable_frames": self._stable_count,
            "speeds": speeds,
        }

    def result(
        self,
        executor_finished: bool,
        timed_out: bool = False,
    ) -> dict[str, Any]:
        task_success = self.success and executor_finished
        if self._collision is not None:
            reason = self._collision.category
        elif task_success:
            reason = "success"
        elif timed_out:
            reason = "timeout"
        elif not executor_finished:
            reason = "planner_incomplete"
        elif self._grasped != set(_COLORS):
            reason = "grasp_failed"
        elif self._lifted != set(_COLORS):
            reason = "lift_failed"
        else:
            reason = "invalid_or_unstable_stack"
        return {
            "success": task_success,
            "termination_reason": reason,
            "subgoals": {
                "grasped_colors": sorted(self._grasped),
                "lifted_colors": sorted(self._lifted),
                "stacked": self._success,
            },
            "final_conditions": dict(self._last_conditions),
            "collision": (
                None if self._collision is None else self._collision.as_dict()
            ),
            "knocked_over": None,
        }


__all__ = ("ColorBlockStackEvaluator",)
