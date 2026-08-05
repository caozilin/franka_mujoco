"""Privileged evaluation for fruit-to-plate and fruit-to-bowl tasks."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from .predicates import (
    PickPlaceContactMonitor,
    body_free_joint_speeds,
    speeds_within_limits,
)


def _active_name(model: mujoco.MjModel, prefix: str) -> str:
    names: list[str] = []
    for body_id in range(model.nbody):
        name = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
            or ""
        )
        if not name.startswith(prefix):
            continue
        geom_ids = np.flatnonzero(model.geom_bodyid == body_id)
        if np.any(model.geom_contype[geom_ids] != 0):
            names.append(name)
    if len(names) != 1:
        raise RuntimeError(
            f"Expected one active body with prefix {prefix!r}, found {names}",
        )
    return names[0]


def _required_body(model: mujoco.MjModel, name: str) -> int:
    body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, name,
    )
    if body_id < 0:
        raise RuntimeError(f"Fruit evaluator body is missing: {name}")
    return int(body_id)


class FruitReceptacleEvaluator:
    """Require the selected fruit to be released and stable in its target."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData | None,
        *,
        fruit: str,
        receptacle: str,
        stable_frames: int = 5,
    ) -> None:
        self.model = model
        self.fruit_name = f"fruit_task_{fruit}"
        self.fruit_body = _required_body(model, self.fruit_name)
        self.receptacle_kind = receptacle
        self.receptacle_name = _active_name(
            model, f"fruit_task_{receptacle}_",
        )
        self.receptacle_body = _required_body(
            model, self.receptacle_name,
        )
        other_fruits = tuple(
            f"fruit_task_{name}"
            for name in ("banana", "strawberry", "pear")
            if name != fruit
        )
        other_receptacle = _active_name(
            model,
            "fruit_task_bowl_" if receptacle == "plate"
            else "fruit_task_plate_",
        )
        if mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "link0",
        ) >= 0:
            robot_root = "link0"
            fingers = ("left_finger", "right_finger")
        elif mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "link_base",
        ) >= 0:
            robot_root = "link_base"
            fingers = ("left_finger", "right_finger")
        else:
            robot_root = "base"
            fingers = ("rb_left_pad", "rb_right_pad")
        self.contacts = PickPlaceContactMonitor(
            model,
            target_body_name=self.fruit_name,
            receptacle_body_name=self.receptacle_name,
            distractor_body_names=(*other_fruits, other_receptacle),
            robot_root_name=robot_root,
            finger_body_names=fingers,
        )
        self.stable_frames = int(stable_frames)
        self.initial_z = (
            float(data.xpos[self.fruit_body, 2])
            if data is not None else 0.0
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

    @property
    def success(self) -> bool:
        return self._success and self.collision is None

    @property
    def should_abort(self) -> bool:
        return self.collision is not None

    def observe_contacts(
        self,
        data: mujoco.MjData,
        frame_index: int,
        time_s: float,
    ) -> None:
        self.contacts.observe(data, frame_index, time_s)
        collision = self.contacts.collision
        if (
            collision is not None
            and collision.category == "robot_target_collision"
            and "hand" in (collision.body_a, collision.body_b)
        ):
            # A curved banana or pear may rest against the Panda palm while
            # being pinched by both fingers.  This is valid grasp contact, not
            # an arm collision with the manipulated fruit.
            self.contacts.collision = None

    def observe_frame(
        self,
        data: mujoco.MjData,
        gripper_closed: bool,
        frame_index: int = 0,
        time_s: float = 0.0,
    ) -> None:
        del frame_index, time_s
        fruit_position = data.xpos[self.fruit_body]
        target_position = data.xpos[self.receptacle_body]
        radial_error = float(np.linalg.norm(
            fruit_position[:2] - target_position[:2],
        ))
        radius_limit = 0.105 if self.receptacle_kind == "plate" else 0.070
        over_target = radial_error <= radius_limit

        bottom_geom = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            f"{self.receptacle_name}_bottom",
        )
        base_top = float(
            data.geom_xpos[bottom_geom, 2]
            + self.model.geom_size[bottom_geom, 1]
        )
        if self.receptacle_kind == "bowl":
            geom_ids = np.flatnonzero(
                self.model.geom_bodyid == self.receptacle_body,
            )
            collision_ids = geom_ids[
                self.model.geom_contype[geom_ids] != 0
            ]
            rim_top = max(
                float(
                    data.geom_xpos[geom_id, 2]
                    + np.abs(
                        data.geom_xmat[geom_id].reshape(3, 3)[2]
                    ) @ self.model.geom_size[geom_id, :3]
                )
                for geom_id in collision_ids
            )
            valid_height = (
                base_top - 0.010
                <= float(fruit_position[2])
                <= rim_top + 0.045
            )
        else:
            rim_top = base_top
            valid_height = (
                base_top - 0.010
                <= float(fruit_position[2])
                <= base_top + 0.090
            )

        finger_contacts = self.contacts.finger_target_contacts(data)
        grasped = bool(
            gripper_closed
            and finger_contacts == self.contacts.finger_bodies
        )
        released = bool(not gripper_closed and not finger_contacts)
        lifted = float(fruit_position[2]) > self.initial_z + 0.025
        linear_speed, angular_speed = body_free_joint_speeds(
            self.model, data, self.fruit_body,
        )
        stable = speeds_within_limits(
            linear_speed,
            angular_speed,
            0.04,
            2.0 if self.fruit_name.endswith("strawberry") else 0.45,
        )
        placed = over_target and valid_height
        for name, value in {
            "grasped": grasped,
            "lifted": lifted,
            "over_target": over_target,
            "released": released,
            "placed": placed,
        }.items():
            self._subgoals[name] = self._subgoals[name] or bool(value)

        valid_final = placed and released and stable
        self._stable_count = self._stable_count + 1 if valid_final else 0
        if self._stable_count >= self.stable_frames:
            self._success = True
            self._subgoals["stable"] = True
        self._last_conditions = {
            "radial_error_m": radial_error,
            "radial_limit_m": radius_limit,
            "valid_height": bool(valid_height),
            "base_top_z_m": base_top,
            "rim_top_z_m": rim_top,
            "fruit_center_z_m": float(fruit_position[2]),
            "released": released,
            "linear_speed_m_s": linear_speed,
            "angular_speed_rad_s": angular_speed,
            "stable_frames": self._stable_count,
        }

    def result(
        self,
        executor_finished: bool,
        timed_out: bool = False,
    ) -> dict[str, Any]:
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
            "collision": (
                None if self.collision is None else self.collision.as_dict()
            ),
            "knocked_over": None,
        }


class FruitSequenceEvaluator:
    """Evaluate banana-to-plate and pear-to-bowl as ordered subtasks."""

    _LABELS = ("banana_to_plate", "pear_to_bowl")

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData | None,
    ) -> None:
        self.evaluators = (
            FruitReceptacleEvaluator(
                model, data, fruit="banana", receptacle="plate",
            ),
            FruitReceptacleEvaluator(
                model, data, fruit="pear", receptacle="bowl",
            ),
        )
        self.active_subtask = 0
        self.completed = [False, False]

    @property
    def collision(self):
        return next(
            (evaluator.collision for evaluator in self.evaluators
             if evaluator.collision is not None),
            None,
        )

    @property
    def success(self) -> bool:
        return all(evaluator.success for evaluator in self.evaluators)

    @property
    def should_abort(self) -> bool:
        return self.collision is not None

    def observe_contacts(
        self,
        data: mujoco.MjData,
        frame_index: int,
        time_s: float,
    ) -> None:
        self.evaluators[self.active_subtask].observe_contacts(
            data, frame_index, time_s,
        )

    def observe_frame(
        self,
        data: mujoco.MjData,
        gripper_closed: bool,
        frame_index: int = 0,
        time_s: float = 0.0,
    ) -> None:
        evaluator = self.evaluators[self.active_subtask]
        evaluator.observe_frame(
            data, gripper_closed, frame_index, time_s,
        )
        if evaluator.success and not gripper_closed:
            self.completed[self.active_subtask] = True
            if self.active_subtask + 1 < len(self.evaluators):
                self.active_subtask += 1

    def result(
        self,
        executor_finished: bool,
        timed_out: bool = False,
    ) -> dict[str, Any]:
        task_success = self.success and executor_finished
        collision = self.collision
        if collision is not None:
            reason = collision.category
        elif task_success:
            reason = "success"
        elif timed_out:
            reason = "timeout"
        elif not executor_finished:
            reason = "planner_incomplete"
        else:
            reason = "subtask_failed"
        subtask_results = {
            label: evaluator.result(
                self.completed[index] or executor_finished,
                timed_out,
            )
            for index, (label, evaluator) in enumerate(zip(
                self._LABELS, self.evaluators, strict=True,
            ))
        }
        return {
            "success": task_success,
            "termination_reason": reason,
            "subgoals": {
                "completed_subtasks": list(self.completed),
                "active_subtask": self.active_subtask,
                "subtasks": {
                    label: result["subgoals"]
                    for label, result in subtask_results.items()
                },
            },
            "final_conditions": {
                label: result["final_conditions"]
                for label, result in subtask_results.items()
            },
            "collision": None if collision is None else collision.as_dict(),
            "knocked_over": None,
        }


__all__ = ("FruitReceptacleEvaluator", "FruitSequenceEvaluator")
