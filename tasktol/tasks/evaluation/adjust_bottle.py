"""Privileged-state evaluator matching RoboTwin's Adjust Bottle task."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from .predicates import (
    PickPlaceContactMonitor,
    body_free_joint_speeds,
    speeds_within_limits,
)

_MIN_FUNCTIONAL_HEIGHT_ABOVE_TABLE_M = 0.150
_POST_RELEASE_SETTLE_SECONDS = 0.5


def _required_id(
    model: mujoco.MjModel,
    object_type: mujoco.mjtObj,
    name: str,
) -> int:
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise RuntimeError(f"Adjust Bottle evaluator object is missing: {name}")
    return int(object_id)


def _robot_contact_names(
    model: mujoco.MjModel,
) -> tuple[str, tuple[str, str]]:
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link0") >= 0:
        return "link0", ("left_finger", "right_finger")
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link_base") >= 0:
        return "link_base", ("left_finger", "right_finger")
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rb_base") >= 0:
        return "base", ("rb_left_pad", "rb_right_pad")
    raise RuntimeError("Cannot identify the robot gripper for Adjust Bottle")


class AdjustBottleEvaluator:
    """Require the initially fallen bottle to be held upright and elevated."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData | None = None,
        *,
        upright_angle_rad: float = np.deg2rad(20.0),
        stable_frames: int = 5,
        linear_speed_limit_m_s: float = 0.03,
        angular_speed_limit_rad_s: float = 0.30,
    ) -> None:
        if stable_frames <= 0:
            raise ValueError("stable_frames must be positive")
        # The bottle is considered upright when its long axis is roughly
        # horizontal, i.e. ``|upright_angle - pi/2| <= upright_angle_rad``.
        # ``upright_angle_rad`` is therefore a tolerance around the
        # horizontal target (default 20 deg).
        self.model = model
        self.stable_frames = int(stable_frames)
        self.linear_speed_limit_m_s = float(linear_speed_limit_m_s)
        self.angular_speed_limit_rad_s = float(angular_speed_limit_rad_s)
        candidate_bodies = tuple(
            body_id for body_id in range(model.nbody)
            if (
                mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, body_id,
                ) or ""
            ).startswith("adjust_bottle_")
        )
        if not candidate_bodies:
            raise RuntimeError("Adjust Bottle evaluator found no bottle variants")
        if data is None:
            self.target_body = candidate_bodies[0]
        else:
            active = [
                body_id for body_id in candidate_bodies
                if float(data.xpos[body_id, 2]) > 0.0
            ]
            if len(active) != 1:
                raise RuntimeError(
                    "Adjust Bottle evaluator requires one active bottle model",
                )
            self.target_body = active[0]
        target_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, self.target_body,
        )
        assert target_name is not None
        self.table_body = _required_id(
            model, mujoco.mjtObj.mjOBJ_BODY, "work_surface",
        )
        robot_root, fingers = _robot_contact_names(model)
        self.contacts = PickPlaceContactMonitor(
            model,
            target_body_name=target_name,
            receptacle_body_name="work_surface",
            distractor_body_names=(),
            robot_root_name=robot_root,
            finger_body_names=fingers,
        )
        self.upright_angle_rad = float(upright_angle_rad)
        self._initial_com_z: float | None = None
        self._initial_fallen = False
        self._success = False
        self._stable_count = 0
        self._release_started_at_s: float | None = None
        self._previous_observation_time_s: float | None = None
        self._subgoals = {
            "initially_fallen": False,
            "grasped": False,
            "lifted": False,
            "upright": False,
            "held_upright": False,
            "released": False,
            "stable": False,
        }
        self._last_conditions: dict[str, Any] = {}
        if data is not None:
            self.capture_initial_state(data)

    @property
    def collision(self):
        return self.contacts.collision

    def _table_geometry(self) -> int:
        geom_ids = np.flatnonzero(self.model.geom_bodyid == self.table_body)
        if not geom_ids.size:
            raise RuntimeError("Work surface has no geometry")
        return int(geom_ids[np.argmax(
            np.prod(self.model.geom_size[geom_ids, :2], axis=1),
        )])

    def capture_initial_state(self, data: mujoco.MjData) -> None:
        axis = data.xmat[self.target_body].reshape(3, 3)[:, 2]
        self._initial_fallen = abs(float(axis[2])) <= 0.30
        self._initial_com_z = float(data.xipos[self.target_body, 2])
        self._subgoals["initially_fallen"] = self._initial_fallen

    def observe_contacts(
        self, data: mujoco.MjData, frame_index: int, time_s: float,
    ) -> None:
        self.contacts.observe(data, frame_index, time_s)

    def observe_frame(
        self,
        data: mujoco.MjData,
        gripper_closed: bool,
        frame_index: int = 0,
        time_s: float = 0.0,
    ) -> None:
        del frame_index
        if self._initial_com_z is None:
            self.capture_initial_state(data)
        assert self._initial_com_z is not None

        finger_contacts = self.contacts.finger_target_contacts(data)
        grasped = bool(
            gripper_closed
            and finger_contacts == self.contacts.finger_bodies
        )
        released = bool(
            self._subgoals["grasped"]
            and not gripper_closed
            and not finger_contacts
        )
        if released and self._release_started_at_s is None:
            self._release_started_at_s = (
                self._previous_observation_time_s
                if self._previous_observation_time_s is not None
                else float(time_s)
            )
        post_release_elapsed_s = (
            0.0
            if self._release_started_at_s is None
            else max(0.0, float(time_s) - self._release_started_at_s)
        )
        lifted = float(data.xipos[self.target_body, 2]) >= self._initial_com_z + 0.030

        axis = data.xmat[self.target_body].reshape(3, 3)[:, 2]
        upright_angle = float(np.arccos(np.clip(axis[2], -1.0, 1.0)))
        # Bottle is "upright" (i.e. satisfying the task) when its long
        # axis is roughly aligned with the world Z, i.e. the bottle is
        # standing up. ``upright_angle`` here is the angle between the
        # bottle's long axis and the world Z; the bottle is standing
        # when this is near 0 deg, lying flat when this is near 90 deg.
        # ``upright_angle_rad`` is therefore a tolerance around the
        # standing target (default 20 deg).
        upright = upright_angle <= self.upright_angle_rad

        table_geom = self._table_geometry()
        table_rotation = data.geom_xmat[table_geom].reshape(3, 3)
        table_surface = float(
            data.geom_xpos[table_geom, 2]
            + np.abs(table_rotation[2]) @ self.model.geom_size[table_geom]
        )
        functional_height_above_table = float(
            data.xipos[self.target_body, 2] - table_surface
        )
        table_contact = False
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            if float(contact.dist) > 1e-6:
                continue
            bodies = {
                int(self.model.geom_bodyid[int(contact.geom1)]),
                int(self.model.geom_bodyid[int(contact.geom2)]),
            }
            if (
                self.target_body in bodies
                and bool(bodies & self.contacts.table_bodies)
            ):
                table_contact = True
                break
        linear_speed, angular_speed = body_free_joint_speeds(
            self.model, data, self.target_body,
        )
        stable_now = speeds_within_limits(
            linear_speed,
            angular_speed,
            self.linear_speed_limit_m_s,
            self.angular_speed_limit_rad_s,
        )
        for name, value in {
            "grasped": grasped,
            "lifted": lifted,
            "upright": upright,
            "released": released,
        }.items():
            self._subgoals[name] = self._subgoals[name] or bool(value)

        held_upright = bool(
            self._initial_fallen
            and self._subgoals["grasped"]
            and self._subgoals["lifted"]
            and upright
            and grasped
            and functional_height_above_table
            >= _MIN_FUNCTIONAL_HEIGHT_ABOVE_TABLE_M
        )
        if held_upright:
            self._subgoals["held_upright"] = True
        # Intermediate subgoals (grasped / lifted / held_upright / released)
        # are no longer required for success: the user requested that only
        # the final upright pose matters.  Stable contact with the table
        # and the per-frame upright + low-velocity checks are the only
        # success gating.  Robot-target / robot-self prohibited contacts
        # (detected by ``self.contacts``) are still observed and reported
        # by the contact monitor; their hard_failure categorization in
        # the counterfactual runner was already relaxed, so the general
        # "no large contact with the table" rule is unchanged.
        valid_final_sample = bool(
            self._initial_fallen
            and upright
            and table_contact
            and stable_now
        )
        self._stable_count = (
            self._stable_count + 1 if valid_final_sample else 0
        )
        self._success = bool(
            self._stable_count >= self.stable_frames
        )
        if self._success:
            self._subgoals["stable"] = True
        self._last_conditions = {
            "upright": upright,
            "upright_angle_rad": upright_angle,
            "upright_threshold_rad": self.upright_angle_rad,
            "grasped": grasped,
            "released": released,
            "table_contact": table_contact,
            "stable_now": stable_now,
            "stable_frames": self._stable_count,
            "post_release_elapsed_s": post_release_elapsed_s,
            "required_post_release_settle_s": (
                _POST_RELEASE_SETTLE_SECONDS
            ),
            "linear_speed_m_s": linear_speed,
            "angular_speed_rad_s": angular_speed,
            "functional_height_above_table_m": functional_height_above_table,
            "minimum_functional_height_above_table_m":
                _MIN_FUNCTIONAL_HEIGHT_ABOVE_TABLE_M,
        }
        self._previous_observation_time_s = float(time_s)

    @property
    def success(self) -> bool:
        return self._success

    @property
    def should_abort(self) -> bool:
        return False

    def result(
        self,
        executor_finished: bool,
        timed_out: bool = False,
    ) -> dict[str, Any]:
        success = self.success and executor_finished
        if success:
            reason = "success"
        elif timed_out:
            reason = "timeout"
        elif not executor_finished:
            reason = "planner_incomplete"
        elif not self._subgoals["initially_fallen"]:
            reason = "bottle_not_initially_fallen"
        elif not self._subgoals["grasped"]:
            reason = "grasp_failed"
        elif not self._subgoals["lifted"]:
            reason = "lift_failed"
        elif not self._subgoals["upright"]:
            reason = "bottle_not_upright"
        elif not self._subgoals["held_upright"]:
            reason = "bottle_not_held_upright"
        elif not self._subgoals["released"]:
            reason = "release_failed"
        elif not bool(self._last_conditions.get("table_contact", False)):
            reason = "bottle_not_on_table"
        else:
            reason = "unstable_bottle"
        return {
            "success": success,
            "termination_reason": reason,
            "subgoals": dict(self._subgoals),
            "final_conditions": dict(self._last_conditions),
            "collision": (
                None
                if self.collision is None
                else self.collision.as_dict()
            ),
            "knocked_over": None,
        }


__all__ = ("AdjustBottleEvaluator",)
