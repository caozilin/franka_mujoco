"""Privileged evaluation for a clockwise quarter-turn knob task."""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from ...simulation.robots import ROBOT_SPECS, RobotSpec
from .types import CollisionEvent


def _subtree(model: mujoco.MjModel, root: int) -> set[int]:
    result: set[int] = set()
    for candidate in range(model.nbody):
        current = candidate
        while current > root:
            current = int(model.body_parentid[current])
        if current == root:
            result.add(candidate)
    return result


def _required_id(
    model: mujoco.MjModel,
    object_type: mujoco.mjtObj,
    name: str,
) -> int:
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise RuntimeError(f"Rotate Knob evaluator is missing {name!r}")
    return int(object_id)


def _active_root(model: mujoco.MjModel) -> tuple[str, int]:
    active: list[tuple[str, int]] = []
    for body_id in range(model.nbody):
        name = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
            or ""
        )
        if not name.startswith("rotate_knob_") or name.endswith("_knob"):
            continue
        geom_ids = np.flatnonzero(model.geom_bodyid == body_id)
        if np.any(model.geom_contype[geom_ids] != 0):
            active.append((name, body_id))
    if len(active) != 1:
        raise RuntimeError(
            f"Expected one active rotate knob, found {[x[0] for x in active]}",
        )
    return active[0]


_FINGER_CONTACT_ROOTS = {
    "panda": ("left_finger", "right_finger"),
    "xarm7": ("left_finger", "right_finger"),
    "ur5e": ("rb_left_pad", "rb_right_pad"),
}


def _active_robot_spec(model: mujoco.MjModel) -> RobotSpec:
    matches = [
        spec
        for spec in ROBOT_SPECS.values()
        if mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, spec.ee_site,
        ) >= 0
        and all(
            mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, joint_name,
            ) >= 0
            for joint_name in spec.finger_joint_names
        )
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Cannot identify robot for Rotate Knob: "
            f"{[spec.uid for spec in matches]}",
        )
    return matches[0]


def _robot_parts(
    model: mujoco.MjModel,
    spec: RobotSpec,
) -> tuple[set[int], set[int]]:
    root = _required_id(
        model, mujoco.mjtObj.mjOBJ_BODY, spec.base_body,
    )
    fingers = set().union(*(
        _subtree(
            model,
            _required_id(
                model, mujoco.mjtObj.mjOBJ_BODY, finger_name,
            ),
        )
        for finger_name in _FINGER_CONTACT_ROOTS[spec.uid]
    ))
    return _subtree(model, root), fingers


class RotateKnobEvaluator:
    """Require a stable clockwise rotation between 70 and 110 degrees."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData | None,
        *,
        target_angle_deg: float = 90.0,
        tolerance_deg: float = 20.0,
        stable_frames: int = 5,
    ) -> None:
        self.model = model
        self.robot_spec = _active_robot_spec(model)
        self.root_name, self.root_body = _active_root(model)
        self.knob_body = _required_id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            f"{self.root_name}_knob",
        )
        self.knob_geom = _required_id(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            f"{self.root_name}_geom",
        )
        self.ee_site = _required_id(
            model,
            mujoco.mjtObj.mjOBJ_SITE,
            self.robot_spec.ee_site,
        )
        self.finger_joints = tuple(
            _required_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in self.robot_spec.finger_joint_names
        )
        self.finger_qpos = tuple(
            int(model.jnt_qposadr[joint]) for joint in self.finger_joints
        )
        self.joint = _required_id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            f"{self.root_name}_joint",
        )
        self.qpos_id = int(model.jnt_qposadr[self.joint])
        self.dof_id = int(model.jnt_dofadr[self.joint])
        self.initial_angle = (
            float(data.qpos[self.qpos_id])
            if data is not None else float(model.qpos0[self.qpos_id])
        )
        self.target_angle = math.radians(target_angle_deg)
        self.tolerance = math.radians(tolerance_deg)
        self.stable_frames = int(stable_frames)
        self.robot_bodies, self.finger_bodies = _robot_parts(
            model, self.robot_spec,
        )
        table = _required_id(
            model, mujoco.mjtObj.mjOBJ_BODY, "work_surface",
        )
        self.table_bodies = _subtree(model, table)
        self.device_bodies = _subtree(model, self.root_body)
        self._collision: CollisionEvent | None = None
        self._maximum_clockwise = 0.0
        self._stable_count = 0
        self._success = False
        self._dual_contact_seen = False
        self._grip_loss_streak = 0
        self._maximum_grip_loss_streak = 0
        self._single_contact_offset_sum = np.zeros(2)
        self._single_contact_samples = 0
        self._maximum_finger_asymmetry = 0.0
        self._subgoals = {
            "grasped": False,
            "secure_grip": False,
            "rotated_clockwise": False,
            "released": False,
            "stable": False,
        }
        self._last_conditions: dict[str, Any] = {}

    def _finger_knob_contacts(
        self, data: mujoco.MjData,
    ) -> set[int]:
        result: set[int] = set()
        contact_margin = float(self.model.geom_margin[self.knob_geom])
        for index in range(data.ncon):
            contact = data.contact[index]
            if float(contact.dist) > contact_margin + 1e-6:
                continue
            geom_a, geom_b = int(contact.geom1), int(contact.geom2)
            if self.knob_geom not in (geom_a, geom_b):
                continue
            bodies = {
                int(self.model.geom_bodyid[geom_a]),
                int(self.model.geom_bodyid[geom_b]),
            }
            result.update(bodies & self.finger_bodies)
        return result

    def _name(
        self,
        object_type: mujoco.mjtObj,
        object_id: int,
    ) -> str:
        return (
            mujoco.mj_id2name(self.model, object_type, object_id)
            or f"id_{object_id}"
        )

    @property
    def collision(self) -> CollisionEvent | None:
        return self._collision

    @property
    def success(self) -> bool:
        return self._success and self._collision is None

    @property
    def should_abort(self) -> bool:
        return self._collision is not None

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
            bodies = {body_a, body_b}
            robot = bodies & self.robot_bodies
            category: str | None = None
            if len(robot) == 2 and not bodies <= self.finger_bodies:
                category = "robot_self_collision"
            elif robot and bool(bodies & self.table_bodies):
                category = "robot_table_collision"
            elif robot and bool(bodies & self.device_bodies):
                robot_body = (
                    body_a if body_a in self.robot_bodies else body_b
                )
                device_body = (
                    body_a if body_a in self.device_bodies else body_b
                )
                valid_grasp = (
                    robot_body in self.finger_bodies
                    and device_body == self.knob_body
                    and self.knob_geom in (geom_a, geom_b)
                )
                if not valid_grasp:
                    category = "robot_device_collision"
            if category is None:
                continue
            self._collision = CollisionEvent(
                frame_index=int(frame_index),
                time_s=float(time_s),
                body_a=self._name(
                    mujoco.mjtObj.mjOBJ_BODY, body_a,
                ),
                body_b=self._name(
                    mujoco.mjtObj.mjOBJ_BODY, body_b,
                ),
                geom_a=self._name(
                    mujoco.mjtObj.mjOBJ_GEOM, geom_a,
                ),
                geom_b=self._name(
                    mujoco.mjtObj.mjOBJ_GEOM, geom_b,
                ),
                category=category,
            )
            return

    def observe_frame(
        self,
        data: mujoco.MjData,
        gripper_closed: bool,
        frame_index: int = 0,
        time_s: float = 0.0,
    ) -> None:
        del frame_index, time_s
        clockwise = self.initial_angle - float(data.qpos[self.qpos_id])
        self._maximum_clockwise = max(
            self._maximum_clockwise, clockwise,
        )
        finger_contacts = self._finger_knob_contacts(data)
        self._maximum_finger_asymmetry = max(
            self._maximum_finger_asymmetry,
            abs(float(
                data.qpos[self.finger_qpos[0]]
                - data.qpos[self.finger_qpos[1]]
            )),
        )
        dual_contact = finger_contacts == self.finger_bodies
        grasped = bool(gripper_closed and dual_contact)
        self._dual_contact_seen |= grasped
        if (
            gripper_closed
            and self._dual_contact_seen
            and clockwise >= math.radians(5.0)
        ):
            self._grip_loss_streak = (
                0 if dual_contact else self._grip_loss_streak + 1
            )
            self._maximum_grip_loss_streak = max(
                self._maximum_grip_loss_streak,
                self._grip_loss_streak,
            )
            if not dual_contact:
                knob_rotation = data.xmat[self.knob_body].reshape(3, 3)
                local_offset = knob_rotation.T @ (
                    data.site_xpos[self.ee_site]
                    - data.geom_xpos[self.knob_geom]
                )
                self._single_contact_offset_sum += local_offset[:2]
                self._single_contact_samples += 1
        secure_grip = bool(
            self._dual_contact_seen
            and self._maximum_finger_asymmetry <= 0.00025
        )
        released = bool(not gripper_closed and not finger_contacts)
        within_target = (
            abs(clockwise - self.target_angle) <= self.tolerance
        )
        stable_now = abs(float(data.qvel[self.dof_id])) < 0.12
        self._subgoals["grasped"] |= grasped
        self._subgoals["secure_grip"] = secure_grip
        self._subgoals["rotated_clockwise"] |= (
            self._maximum_clockwise
            >= self.target_angle - self.tolerance
        )
        self._subgoals["released"] |= released
        # Contact sensing remains useful diagnostics, but task success is
        # determined by the achieved knob state.  A knob can be turned by a
        # valid pinch or push without producing a frame where both modeled
        # finger bodies touch the narrow collision geom simultaneously.
        valid_final = within_target and stable_now
        self._stable_count = (
            self._stable_count + 1 if valid_final else 0
        )
        if self._stable_count >= self.stable_frames:
            self._success = True
            self._subgoals["stable"] = True
        self._last_conditions = {
            "active_knob": self.root_name,
            "initial_angle_deg": math.degrees(self.initial_angle),
            "clockwise_rotation_deg": math.degrees(clockwise),
            "maximum_clockwise_rotation_deg": math.degrees(
                self._maximum_clockwise,
            ),
            "target_rotation_deg": math.degrees(self.target_angle),
            "tolerance_deg": math.degrees(self.tolerance),
            "within_target": within_target,
            "released": released,
            "maximum_single_contact_frames": (
                self._maximum_grip_loss_streak
            ),
            "mean_single_contact_offset_local_mm": tuple(
                (
                    1000.0 * self._single_contact_offset_sum
                    / max(self._single_contact_samples, 1)
                ).tolist()
            ),
            "maximum_finger_asymmetry_mm": (
                1000.0 * self._maximum_finger_asymmetry
            ),
            "joint_speed_rad_s": float(data.qvel[self.dof_id]),
            "stable_frames": self._stable_count,
        }

    def result(
        self,
        executor_finished: bool,
        timed_out: bool = False,
    ) -> dict[str, Any]:
        success = self.success and executor_finished
        if self._collision is not None:
            reason = self._collision.category
        elif success:
            reason = "success"
        elif timed_out:
            reason = "timeout"
        elif not executor_finished:
            reason = "planner_incomplete"
        elif not self._subgoals["rotated_clockwise"]:
            reason = "clockwise_rotation_incomplete"
        else:
            reason = "final_angle_out_of_tolerance"
        return {
            "success": success,
            "termination_reason": reason,
            "subgoals": dict(self._subgoals),
            "final_conditions": dict(self._last_conditions),
            "collision": (
                None
                if self._collision is None
                else self._collision.as_dict()
            ),
            "knocked_over": None,
        }


__all__ = ("RotateKnobEvaluator",)
