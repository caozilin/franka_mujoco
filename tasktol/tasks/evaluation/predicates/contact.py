"""Contact predicates and prohibited-contact monitoring."""

from __future__ import annotations

import mujoco

from ..types import CollisionEvent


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


class PickPlaceContactMonitor:
    """Classify prohibited contacts for a conventional finger pick-and-place."""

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
        self.model = model
        self.target_body = _required_id(
            model, mujoco.mjtObj.mjOBJ_BODY, target_body_name,
        )
        self.receptacle_body = _required_id(
            model, mujoco.mjtObj.mjOBJ_BODY, receptacle_body_name,
        )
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
        self.distractor_bodies = {
            _required_id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in distractor_body_names
        }
        self.collision: CollisionEvent | None = None
        self._seen_body_pairs: set[tuple[int, int]] = set()

    def collision_category(self, body_a: int, body_b: int) -> str | None:
        pair = {int(body_a), int(body_b)}
        robot = next((body for body in pair if body in self.robot_bodies), None)
        other = next((body for body in pair if body != robot), None) if robot is not None else None

        if robot is not None and other is not None:
            if other == self.target_body:
                return None if robot in self.finger_bodies else "robot_target_collision"
            if other == self.receptacle_body:
                return "robot_receptacle_collision"
            if other in self.distractor_bodies:
                return "robot_distractor_collision"
            if other in self.table_bodies:
                return "robot_table_collision"

        if self.target_body in pair and any(body in self.distractor_bodies for body in pair):
            return "target_distractor_collision"
        return None

    def _name(self, object_type: mujoco.mjtObj, object_id: int) -> str:
        return mujoco.mj_id2name(self.model, object_type, object_id) or f"id_{object_id}"

    def observe(self, data: mujoco.MjData, frame_index: int, time_s: float) -> None:
        """Inspect contacts after a physics step, preserving the first error."""
        if self.collision is not None:
            return
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            if float(contact.dist) > 1e-6:
                continue
            geom_a, geom_b = int(contact.geom1), int(contact.geom2)
            body_a = int(self.model.geom_bodyid[geom_a])
            body_b = int(self.model.geom_bodyid[geom_b])
            pair_key = tuple(sorted((body_a, body_b)))
            if pair_key in self._seen_body_pairs:
                continue
            self._seen_body_pairs.add(pair_key)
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
