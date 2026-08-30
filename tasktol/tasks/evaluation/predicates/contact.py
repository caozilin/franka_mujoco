"""Contact predicates and prohibited-contact monitoring."""

from __future__ import annotations

import mujoco

from ..types import CollisionEvent


ROBOT_COLLISION_PENETRATION_TOLERANCE_M = 0.001
TABLE_COLLISION_CATEGORY = "robot_table_collision"


def is_blocking_collision(collision: CollisionEvent | None) -> bool:
    """Return whether a recorded collision should terminate a task.

    Table contact remains observable and is still serialized in rollout
    results, but it is no longer a task-failure condition. Robot self-collision
    and any future prohibited collision categories remain blocking.
    """
    return collision is not None and collision.category != TABLE_COLLISION_CATEGORY


def _required_id(
    model: mujoco.MjModel,
    object_type: mujoco.mjtObj,
    name: str,
) -> int:
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise RuntimeError(f"Task evaluation object is missing: {name}")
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


class RobotSafetyMonitor:
    """Record robot-table contact and block only prohibited self-collision."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        robot_root_name: str | None = None,
        finger_body_names: tuple[str, str] | None = None,
        table_body_name: str = "work_surface",
        penetration_tolerance_m: float = ROBOT_COLLISION_PENETRATION_TOLERANCE_M,
    ) -> None:
        self.model = model
        choices = (
            ("link0", ("left_finger", "right_finger")),
            ("link_base", ("left_finger", "right_finger")),
            ("base", ("rb_left_pad", "rb_right_pad")),
        )
        if robot_root_name is None or finger_body_names is None:
            match = next(
                (
                    (root, fingers)
                    for root, fingers in choices
                    if mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_BODY, root,
                    ) >= 0
                ),
                None,
            )
            if match is None:
                raise RuntimeError("Cannot identify robot bodies for safety evaluation")
            robot_root_name, finger_body_names = match
        self.robot_bodies = _subtree(
            model, _required_id(model, mujoco.mjtObj.mjOBJ_BODY, robot_root_name),
        )
        self.finger_bodies = set().union(*(
            _subtree(
                model, _required_id(model, mujoco.mjtObj.mjOBJ_BODY, name),
            )
            for name in finger_body_names
        ))
        self.table_bodies = _subtree(
            model, _required_id(model, mujoco.mjtObj.mjOBJ_BODY, table_body_name),
        )
        self.penetration_tolerance_m = float(penetration_tolerance_m)
        self.collision: CollisionEvent | None = None

    def collision_category(self, body_a: int, body_b: int) -> str | None:
        pair = {int(body_a), int(body_b)}
        if (
            len(pair) == 2
            and pair <= self.robot_bodies
            and not pair <= self.finger_bodies
        ):
            return "robot_self_collision"
        if pair & self.robot_bodies and pair & self.table_bodies:
            return TABLE_COLLISION_CATEGORY
        return None

    def _name(self, object_type: mujoco.mjtObj, object_id: int) -> str:
        return mujoco.mj_id2name(self.model, object_type, object_id) or f"id_{object_id}"

    def observe(self, data: mujoco.MjData, frame_index: int, time_s: float) -> None:
        if is_blocking_collision(self.collision):
            return
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            if float(contact.dist) >= -self.penetration_tolerance_m:
                continue
            geom_a, geom_b = int(contact.geom1), int(contact.geom2)
            body_a = int(self.model.geom_bodyid[geom_a])
            body_b = int(self.model.geom_bodyid[geom_b])
            category = self.collision_category(body_a, body_b)
            if category is None:
                continue
            self.collision = CollisionEvent(
                frame_index=int(frame_index),
                time_s=float(time_s),
                body_a=self._name(mujoco.mjtObj.mjOBJ_BODY, body_a),
                body_b=self._name(mujoco.mjtObj.mjOBJ_BODY, body_b),
                geom_a=self._name(mujoco.mjtObj.mjOBJ_GEOM, geom_a),
                geom_b=self._name(mujoco.mjtObj.mjOBJ_GEOM, geom_b),
                category=category,
            )
            return


class PickPlaceContactMonitor(RobotSafetyMonitor):
    """Robot safety plus target/finger contact queries for pick-and-place."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        target_body_name: str,
        receptacle_body_name: str,
        distractor_body_names: tuple[str, ...],
        robot_root_name: str = "link0",
        finger_body_names: tuple[str, str] = ("left_finger", "right_finger"),
        table_body_name: str = "work_surface",
    ) -> None:
        super().__init__(
            model,
            robot_root_name=robot_root_name,
            finger_body_names=finger_body_names,
            table_body_name=table_body_name,
        )
        self.target_body = _required_id(
            model, mujoco.mjtObj.mjOBJ_BODY, target_body_name,
        )
        self.receptacle_body = _required_id(
            model, mujoco.mjtObj.mjOBJ_BODY, receptacle_body_name,
        )
        self.distractor_bodies = {
            _required_id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in distractor_body_names
        }
    def finger_target_contacts(self, data: mujoco.MjData) -> set[int]:
        contacting: set[int] = set()
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            if float(contact.dist) > 1e-6:
                continue
            bodies = {
                int(self.model.geom_bodyid[int(contact.geom1)]),
                int(self.model.geom_bodyid[int(contact.geom2)]),
            }
            if self.target_body in bodies:
                contacting.update(bodies & self.finger_bodies)
        return contacting
