"""Privileged evaluation for ordered three-cube stacking."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from .predicates import RobotSafetyMonitor, is_blocking_collision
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
        self.adhesion_equalities = {
            "red": _required_id(
                model, mujoco.mjtObj.mjOBJ_EQUALITY,
                "stack_red_table_adhesion",
            ),
            "green": _required_id(
                model, mujoco.mjtObj.mjOBJ_EQUALITY,
                "stack_green_red_adhesion",
            ),
            "purple": _required_id(
                model, mujoco.mjtObj.mjOBJ_EQUALITY,
                "stack_purple_green_adhesion",
            ),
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
        self._previous_gripper_closed = False
        self._next_release_index = 0
        self._pending_adhesion: str | None = None
        self.safety = RobotSafetyMonitor(model)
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
        return self.safety.collision

    @property
    def success(self) -> bool:
        return self._success and not is_blocking_collision(self.collision)

    @property
    def should_abort(self) -> bool:
        return is_blocking_collision(self.collision)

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
        self.safety.observe(data, frame_index, time_s)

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

    def _touches_support(self, data: mujoco.MjData, color: str) -> bool:
        body = self.block_bodies[color]
        if color == "red":
            for index in range(data.ncon):
                contact = data.contact[index]
                if float(contact.dist) > 1e-6:
                    continue
                bodies = {
                    int(self.model.geom_bodyid[int(contact.geom1)]),
                    int(self.model.geom_bodyid[int(contact.geom2)]),
                }
                if body in bodies and bool(bodies & self.table_bodies):
                    return True
            return False
        support = "red" if color == "green" else "green"
        return self._body_contact(
            data, body, self.block_bodies[support],
        )

    def _update_adhesion(
        self,
        data: mujoco.MjData,
        gripper_closed: bool,
    ) -> None:
        released = self._previous_gripper_closed and not gripper_closed
        self._previous_gripper_closed = bool(gripper_closed)
        if released and self._pending_adhesion is None:
            if self._next_release_index < len(_COLORS):
                self._pending_adhesion = _COLORS[self._next_release_index]
                self._next_release_index += 1
        color = self._pending_adhesion
        if color is None or not self._touches_support(data, color):
            return
        data.eq_active[self.adhesion_equalities[color]] = 1
        self._pending_adhesion = None

    def observe_frame(
        self,
        data: mujoco.MjData,
        gripper_closed: bool,
        frame_index: int = 0,
        time_s: float = 0.0,
    ) -> None:
        del frame_index, time_s
        self._update_adhesion(data, gripper_closed)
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
        valid = (
            inside_paper
            and xy_aligned
            and correct_heights
            and upright
            and all(contacts.values())
            and not is_blocking_collision(self.collision)
        )
        self._success = bool(valid)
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
            "adhesion_active": {
                color: bool(data.eq_active[equality])
                for color, equality in self.adhesion_equalities.items()
            },
        }

    def result(
        self,
        executor_finished: bool,
        timed_out: bool = False,
    ) -> dict[str, Any]:
        task_success = self.success and executor_finished
        if is_blocking_collision(self.collision):
            reason = self.collision.category
        elif task_success:
            reason = "success"
        elif timed_out:
            reason = "timeout"
        elif not executor_finished:
            reason = "planner_incomplete"
        else:
            reason = "invalid_stack"
        return {
            "success": task_success,
            "termination_reason": reason,
            "subgoals": {"stacked": self._success},
            "final_conditions": dict(self._last_conditions),
            "collision": (
                None if self.collision is None else self.collision.as_dict()
            ),
            "knocked_over": None,
        }


__all__ = ("ColorBlockStackEvaluator",)
