"""CPU candidate search and RRTConnect planning for Adjust Bottle."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from ...config import GRIPPER_TRAVEL_TIME
from ...geometry import axis_angle_matrix, rotation_vector
from ...simulation.robot import RobotHandles
from .pick_place import (
    GripperVerticalEnvelope,
    append_blended_motion,
    append_dwell,
    gripper_close_dwell_ticks,
    gripper_vertical_envelope,
)
from .types import MotionLimits, TaskFrame


_BOTTLE_BODY_PREFIX = "adjust_bottle_"
_GRASP_AXIAL_FRACTIONS = (0.42, 0.56)
_PLACEMENT_OFFSETS_M = (
    (0.0, 0.0),
    (-0.050, 0.0),
    (0.050, 0.0),
    (0.0, -0.060),
    (0.0, 0.060),
)
_PLACEMENT_YAW_STEP_DEG = 15.0
_PLACEMENT_YAWS_RAD = tuple(
    math.radians(index * _PLACEMENT_YAW_STEP_DEG)
    for index in range(int(180.0 / _PLACEMENT_YAW_STEP_DEG))
)
_PREGRASP_CLEARANCE_M = 0.095
_LIFT_CLEARANCE_M = 0.115
_PREPLACE_CLEARANCE_M = 0.115
_TABLE_EDGE_MARGIN_M = 0.035
_IK_MAX_ITERATIONS = 100
_IK_POSITION_TOLERANCE_M = 0.004
_IK_ROTATION_TOLERANCE_RAD = math.radians(3.0)
_IK_MIN_JOINT_MARGIN_RAD = math.radians(3.0)
_RRT_TOP_K = 24
_RRT_STEP_RAD = 0.12
_RRT_EDGE_RESOLUTION_RAD = 0.045
_RRT_MAX_ITERATIONS = 320
_TRAJECTORY_MAX_JOINT_STEP_RAD = 0.035
_RELEASE_SETTLE_SECONDS = 0.5


@dataclass(frozen=True)
class _IKSolution:
    q: np.ndarray
    manipulability: float
    joint_margin: float


@dataclass(frozen=True)
class _GraspBranch:
    index: int
    grasp_position: np.ndarray
    grasp_rotation: np.ndarray
    pregrasp_position: np.ndarray
    lifted_position: np.ndarray
    body_rotation_in_gripper: np.ndarray
    body_offset_in_gripper: np.ndarray
    pregrasp_ik: _IKSolution
    grasp_ik: _IKSolution
    lifted_ik: _IKSolution


@dataclass(frozen=True)
class _PlacementCandidate:
    branch: _GraspBranch
    placement_xy: np.ndarray
    placement_yaw: float
    body_position: np.ndarray
    body_rotation: np.ndarray
    place_position: np.ndarray
    place_rotation: np.ndarray
    preplace_position: np.ndarray
    preplace_ik: _IKSolution
    place_ik: _IKSolution
    retreat_ik: _IKSolution
    prescore: float
    serial: int


@dataclass(frozen=True)
class _PlannedCandidate:
    candidate: _PlacementCandidate
    transfer_path: tuple[np.ndarray, ...]
    approach_path: tuple[np.ndarray, ...]
    cost: float


def _required_body(model: mujoco.MjModel, name: str) -> int:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id < 0:
        raise RuntimeError(f"Bottle task body is missing: {name}")
    return int(body_id)


def _mesh_vertices_in_body(
    model: mujoco.MjModel,
    geom_id: int,
) -> np.ndarray:
    mesh_id = int(model.geom_dataid[geom_id])
    if mesh_id < 0:
        raise RuntimeError("Bottle collision geometry must be a mesh")
    first = int(model.mesh_vertadr[mesh_id])
    count = int(model.mesh_vertnum[mesh_id])
    vertices = model.mesh_vert[first:first + count]
    rotation_flat = np.empty(9)
    mujoco.mju_quat2Mat(rotation_flat, model.geom_quat[geom_id])
    return (
        vertices @ rotation_flat.reshape(3, 3).T
        + model.geom_pos[geom_id]
    )


def _bottle_local_geometry(
    model: mujoco.MjModel,
    body_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the active bottle's physical local bounds and vertices."""
    geom_ids = np.flatnonzero(
        (model.geom_bodyid == body_id)
        & (model.geom_contype != 0)
    )
    vertices: list[np.ndarray] = []
    for raw_geom_id in geom_ids:
        geom_id = int(raw_geom_id)
        geom_type = int(model.geom_type[geom_id])
        if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
            vertices.append(_mesh_vertices_in_body(model, geom_id))
            continue
        rotation_flat = np.empty(9)
        mujoco.mju_quat2Mat(rotation_flat, model.geom_quat[geom_id])
        rotation = rotation_flat.reshape(3, 3)
        size = model.geom_size[geom_id]
        if geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            axis = rotation[:, 2]
            extent = (
                np.abs(axis) * size[1]
                + size[0] * np.sqrt(np.maximum(0.0, 1.0 - axis * axis))
            )
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            axis = rotation[:, 2]
            extent = np.abs(axis) * size[1] + size[0]
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            extent = np.full(3, size[0])
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
            extent = np.abs(rotation) @ size
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            extent = np.sqrt((rotation * rotation) @ (size * size))
        else:
            continue
        center = model.geom_pos[geom_id]
        vertices.append(np.vstack((center - extent, center + extent)))
    if not vertices:
        raise RuntimeError("Bottle has no supported collision geometry")
    combined = np.vstack(vertices)
    return np.min(combined, axis=0), np.max(combined, axis=0), combined


def _table_geometry(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> tuple[int, float, np.ndarray]:
    table_id = _required_body(model, "work_surface")
    geom_ids = np.flatnonzero(model.geom_bodyid == table_id)
    if not geom_ids.size:
        raise RuntimeError("Work surface has no geometry")
    geom_id = int(geom_ids[np.argmax(
        np.prod(model.geom_size[geom_ids, :2], axis=1),
    )])
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    center = data.geom_xpos[geom_id]
    extent = np.abs(rotation) @ model.geom_size[geom_id]
    top = float(center[2] + extent[2])
    bounds = np.column_stack((center[:2] - extent[:2], center[:2] + extent[:2]))
    return geom_id, top, bounds


class _CpuMotionPlanner:
    """Side-effect-free IK, collision checks, and bidirectional RRTConnect."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        handles: RobotHandles,
        bottle_body: int,
        table_geom: int,
        table_top: float,
    ) -> None:
        self.model = model
        self.handles = handles
        self.bottle_body = int(bottle_body)
        self.table_body = int(model.geom_bodyid[int(table_geom)])
        self.table_top = float(table_top)
        self.data = mujoco.MjData(model)
        self.data.qpos[:] = data.qpos
        self.robot_root = int(
            model.body_rootid[int(handles.link_body_ids[0])]
        )
        self.robot_bodies = {
            body_id for body_id in range(model.nbody)
            if int(model.body_rootid[body_id]) == self.robot_root
        }
        self.finger_bodies = set()
        for name in handles.spec.finger_joint_names:
            joint_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, name,
            )
            if joint_id >= 0:
                self.finger_bodies.add(int(model.jnt_bodyid[joint_id]))
        bottle_joint = int(model.body_jntadr[self.bottle_body])
        if (
            bottle_joint < 0
            or int(model.jnt_type[bottle_joint])
            != int(mujoco.mjtJoint.mjJNT_FREE)
        ):
            raise RuntimeError("Adjust Bottle body must use a free joint")
        bottle_qpos = int(model.jnt_qposadr[bottle_joint])
        self.bottle_qpos_slice = slice(bottle_qpos, bottle_qpos + 7)
        self.initial_bottle_qpos = data.qpos[
            self.bottle_qpos_slice
        ].copy()
        self.carried_body_rotation_in_gripper: np.ndarray | None = None
        self.carried_body_offset_in_gripper: np.ndarray | None = None

    def set_carried_transform(
        self,
        body_rotation_in_gripper: np.ndarray,
        body_offset_in_gripper: np.ndarray,
    ) -> None:
        self.carried_body_rotation_in_gripper = np.asarray(
            body_rotation_in_gripper,
            dtype=float,
        ).copy()
        self.carried_body_offset_in_gripper = np.asarray(
            body_offset_in_gripper,
            dtype=float,
        ).copy()

    def _set_q(self, q: np.ndarray, *, carried: bool = False) -> None:
        self.data.qpos[self.bottle_qpos_slice] = self.initial_bottle_qpos
        self.data.qpos[self.handles.qpos_ids] = q
        mujoco.mj_forward(self.model, self.data)
        if carried:
            if (
                self.carried_body_rotation_in_gripper is None
                or self.carried_body_offset_in_gripper is None
            ):
                return
            ee_position = self.data.site_xpos[
                self.handles.ee_site_id
            ].copy()
            ee_rotation = self.data.site_xmat[
                self.handles.ee_site_id
            ].reshape(3, 3).copy()
            body_position = (
                ee_position
                + ee_rotation @ self.carried_body_offset_in_gripper
            )
            body_rotation = (
                ee_rotation @ self.carried_body_rotation_in_gripper
            )
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, body_rotation.reshape(9))
            self.data.qpos[self.bottle_qpos_slice.start:
                           self.bottle_qpos_slice.start + 3] = body_position
            self.data.qpos[self.bottle_qpos_slice.start + 3:
                           self.bottle_qpos_slice.stop] = quaternion
            mujoco.mj_forward(self.model, self.data)

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._set_q(q)
        return (
            self.data.site_xpos[self.handles.ee_site_id].copy(),
            self.data.site_xmat[self.handles.ee_site_id]
            .reshape(3, 3).copy(),
        )

    def _jacobian(self) -> np.ndarray:
        jac_pos = np.zeros((3, self.model.nv))
        jac_rot = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(
            self.model,
            self.data,
            jac_pos,
            jac_rot,
            self.handles.ee_site_id,
        )
        return np.vstack((
            jac_pos[:, self.handles.dof_ids],
            jac_rot[:, self.handles.dof_ids],
        ))

    def configuration_valid(
        self,
        q: np.ndarray,
        *,
        ignore_bottle: bool = False,
        carried: bool = False,
        allow_bottle_support: bool = False,
        allow_low_carried_pose: bool = False,
    ) -> bool:
        attached = bool(
            carried
            and self.carried_body_rotation_in_gripper is not None
            and self.carried_body_offset_in_gripper is not None
        )
        if np.any(q <= self.handles.joint_lower + math.radians(1.0)):
            return False
        if np.any(q >= self.handles.joint_upper - math.radians(1.0)):
            return False
        self._set_q(q, carried=attached)
        if carried and not allow_low_carried_pose and float(
            self.data.site_xpos[self.handles.ee_site_id, 2]
        ) < self.table_top + 0.105:
            return False
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if float(contact.dist) > 1e-6:
                continue
            body_a = int(self.model.geom_bodyid[int(contact.geom1)])
            body_b = int(self.model.geom_bodyid[int(contact.geom2)])
            if body_a == body_b:
                continue
            robot_a = body_a in self.robot_bodies
            robot_b = body_b in self.robot_bodies
            if robot_a and robot_b:
                if {body_a, body_b} <= self.finger_bodies:
                    continue
                return False
            if not (robot_a or robot_b):
                if attached and self.bottle_body in (body_a, body_b):
                    other_body = (
                        body_b if body_a == self.bottle_body else body_a
                    )
                    if (
                        allow_bottle_support
                        and other_body == self.table_body
                    ):
                        continue
                    return False
                continue
            other = body_b if robot_a else body_a
            robot_body = body_a if robot_a else body_b
            if other == self.bottle_body and ignore_bottle:
                if attached and robot_body not in self.finger_bodies:
                    return False
                continue
            if (
                other == self.bottle_body
                and robot_body in self.finger_bodies
            ):
                continue
            return False
        return True

    def solve_ik(
        self,
        position: np.ndarray,
        rotation: np.ndarray,
        seeds: tuple[np.ndarray, ...],
        *,
        ignore_bottle: bool = False,
        carried: bool = False,
        allow_bottle_support: bool = False,
        allow_low_carried_pose: bool = False,
    ) -> _IKSolution | None:
        best: _IKSolution | None = None
        for seed in seeds:
            q = np.clip(
                np.asarray(seed, dtype=float),
                self.handles.joint_lower,
                self.handles.joint_upper,
            ).copy()
            converged = False
            for _ in range(_IK_MAX_ITERATIONS):
                self._set_q(q)
                actual_position = self.data.site_xpos[
                    self.handles.ee_site_id
                ]
                actual_rotation = self.data.site_xmat[
                    self.handles.ee_site_id
                ].reshape(3, 3)
                position_error = position - actual_position
                rotation_error = rotation_vector(
                    rotation @ actual_rotation.T
                )
                if (
                    np.linalg.norm(position_error)
                    <= _IK_POSITION_TOLERANCE_M
                    and np.linalg.norm(rotation_error)
                    <= _IK_ROTATION_TOLERANCE_RAD
                ):
                    converged = True
                    break
                jacobian = self._jacobian()
                error = np.concatenate((position_error, rotation_error))
                damping = 0.025 + 0.075 * min(1.0, np.linalg.norm(error))
                delta = jacobian.T @ np.linalg.solve(
                    jacobian @ jacobian.T
                    + damping * damping * np.eye(6),
                    error,
                )
                largest = float(np.max(np.abs(delta)))
                if largest > 0.10:
                    delta *= 0.10 / largest
                q = np.clip(
                    q + delta,
                    self.handles.joint_lower,
                    self.handles.joint_upper,
                )
            if not converged or not self.configuration_valid(
                q,
                ignore_bottle=ignore_bottle,
                carried=carried,
                allow_bottle_support=allow_bottle_support,
                allow_low_carried_pose=allow_low_carried_pose,
            ):
                continue
            self._set_q(q)
            jacobian = self._jacobian()
            determinant = float(np.linalg.det(jacobian @ jacobian.T))
            manipulability = float(np.sqrt(max(0.0, determinant)))
            joint_margin = float(np.min(np.minimum(
                q - self.handles.joint_lower,
                self.handles.joint_upper - q,
            )))
            if joint_margin < _IK_MIN_JOINT_MARGIN_RAD:
                continue
            solution = _IKSolution(q.copy(), manipulability, joint_margin)
            if best is None or (
                solution.manipulability + 0.2 * solution.joint_margin
                > best.manipulability + 0.2 * best.joint_margin
            ):
                best = solution
        return best

    def edge_valid(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        *,
        ignore_bottle: bool,
        carried: bool,
        allow_bottle_support: bool = False,
        allow_bottle_support_at_goal: bool = False,
        allow_low_carried_pose: bool = False,
    ) -> bool:
        count = max(1, int(math.ceil(
            float(np.max(np.abs(goal - start)))
            / _RRT_EDGE_RESOLUTION_RAD
        )))
        return all(
            self.configuration_valid(
                start + (goal - start) * (index / count),
                ignore_bottle=ignore_bottle,
                carried=carried,
                allow_bottle_support=(
                    allow_bottle_support
                    or (allow_bottle_support_at_goal and index == count)
                ),
                allow_low_carried_pose=allow_low_carried_pose,
            )
            for index in range(1, count + 1)
        )

    @staticmethod
    def _trace(
        nodes: list[np.ndarray],
        parents: list[int],
        index: int,
    ) -> list[np.ndarray]:
        path: list[np.ndarray] = []
        while index >= 0:
            path.append(nodes[index])
            index = parents[index]
        path.reverse()
        return path

    def rrt_connect(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        rng: np.random.Generator,
        *,
        ignore_bottle: bool,
        carried: bool,
    ) -> tuple[np.ndarray, ...] | None:
        if self.edge_valid(
            start,
            goal,
            ignore_bottle=ignore_bottle,
            carried=carried,
        ):
            return tuple(self._resample_path((start, goal)))

        nodes_a = [start.copy()]
        parents_a = [-1]
        nodes_b = [goal.copy()]
        parents_b = [-1]
        a_from_start = True

        def extend(
            nodes: list[np.ndarray],
            parents: list[int],
            target: np.ndarray,
        ) -> tuple[int | None, bool]:
            distances = [float(np.linalg.norm(node - target)) for node in nodes]
            nearest_index = int(np.argmin(distances))
            nearest = nodes[nearest_index]
            distance = distances[nearest_index]
            if distance <= 1e-12:
                return nearest_index, True
            candidate = nearest + (target - nearest) * min(
                1.0, _RRT_STEP_RAD / distance,
            )
            if not self.edge_valid(
                nearest,
                candidate,
                ignore_bottle=ignore_bottle,
                carried=carried,
            ):
                return None, False
            nodes.append(candidate)
            parents.append(nearest_index)
            return len(nodes) - 1, distance <= _RRT_STEP_RAD

        for iteration in range(_RRT_MAX_ITERATIONS):
            if iteration % 5 == 0:
                sample = nodes_b[0]
            else:
                sample = rng.uniform(
                    self.handles.joint_lower,
                    self.handles.joint_upper,
                )
            index_a, _ = extend(nodes_a, parents_a, sample)
            if index_a is not None:
                target = nodes_a[index_a]
                index_b: int | None = None
                reached = False
                while True:
                    index_b, reached = extend(nodes_b, parents_b, target)
                    if index_b is None or reached:
                        break
                if reached and index_b is not None:
                    path_a = self._trace(nodes_a, parents_a, index_a)
                    path_b = self._trace(nodes_b, parents_b, index_b)
                    if a_from_start:
                        joined = path_a + list(reversed(path_b[:-1]))
                    else:
                        joined = path_b + list(reversed(path_a[:-1]))
                    return tuple(self._shortcut_and_resample(
                        joined,
                        rng,
                        ignore_bottle=ignore_bottle,
                        carried=carried,
                    ))
            nodes_a, nodes_b = nodes_b, nodes_a
            parents_a, parents_b = parents_b, parents_a
            a_from_start = not a_from_start
        return None

    @staticmethod
    def _resample_path(path: tuple[np.ndarray, ...] | list[np.ndarray]) -> list[np.ndarray]:
        result = [np.asarray(path[0], dtype=float).copy()]
        for raw_goal in path[1:]:
            start = result[-1]
            goal = np.asarray(raw_goal, dtype=float)
            count = max(1, int(math.ceil(
                float(np.max(np.abs(goal - start)))
                / _TRAJECTORY_MAX_JOINT_STEP_RAD
            )))
            result.extend(
                start + (goal - start) * (index / count)
                for index in range(1, count + 1)
            )
        return result

    def _shortcut_and_resample(
        self,
        path: list[np.ndarray],
        rng: np.random.Generator,
        *,
        ignore_bottle: bool,
        carried: bool,
    ) -> list[np.ndarray]:
        shortened = [node.copy() for node in path]
        for _ in range(40):
            if len(shortened) <= 2:
                break
            first, second = sorted(rng.integers(0, len(shortened), 2))
            if second <= first + 1:
                continue
            if self.edge_valid(
                shortened[first],
                shortened[second],
                ignore_bottle=ignore_bottle,
                carried=carried,
            ):
                shortened[first + 1:second] = []
        return self._resample_path(shortened)


class StandFallenBottle:
    """Select a fixed top-down side grasp and a lowest-cost CPU path."""

    def __init__(
        self,
        model: mujoco.MjModel,
        handles: RobotHandles,
    ) -> None:
        self.model = model
        self.handles = handles
        self.body_ids = tuple(
            body_id for body_id in range(model.nbody)
            if (
                mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, body_id,
                ) or ""
            ).startswith(_BOTTLE_BODY_PREFIX)
        )
        if not self.body_ids:
            raise RuntimeError("Adjust Bottle scene contains no bottle variants")
        self.gripper_envelope: GripperVerticalEnvelope = (
            gripper_vertical_envelope(model, handles)
        )
        self.last_planning_stats: dict[str, int | float] = {}

    def _active_body(self, data: mujoco.MjData) -> int:
        active = [
            body_id for body_id in self.body_ids
            if float(data.xpos[body_id, 2]) > 0.0
        ]
        if len(active) != 1:
            raise RuntimeError(
                f"Adjust Bottle requires exactly one active model, got {len(active)}",
            )
        return active[0]

    @staticmethod
    def _path_cost(path: tuple[np.ndarray, ...]) -> float:
        if len(path) < 2:
            return 0.0
        deltas = np.diff(np.asarray(path), axis=0)
        length = float(np.sum(np.linalg.norm(deltas, axis=1)))
        smoothness = (
            float(np.sum(np.linalg.norm(np.diff(deltas, axis=0), axis=1)))
            if len(deltas) > 1 else 0.0
        )
        return length + 0.25 * smoothness

    def _fixed_grasp_branches(
        self,
        data: mujoco.MjData,
        planner: _CpuMotionPlanner,
        body_id: int,
        local_min: np.ndarray,
        local_max: np.ndarray,
        current_q: np.ndarray,
    ) -> list[_GraspBranch]:
        body_position = data.xpos[body_id].copy()
        body_rotation = data.xmat[body_id].reshape(3, 3).copy()
        bottle_axis = body_rotation[:, 2].copy()
        bottle_axis[2] = 0.0
        bottle_axis /= max(float(np.linalg.norm(bottle_axis)), 1e-12)
        world_up = np.array((0.0, 0.0, 1.0))
        base_closing = np.cross(world_up, bottle_axis)
        base_closing /= np.linalg.norm(base_closing)
        radius = 0.5 * float(np.max(local_max[:2] - local_min[:2]))
        deepest, shallowest = self.gripper_envelope.object_center_offset_range(
            radius,
        )
        gripper_offset_z = 0.5 * (deepest + shallowest)
        if self.handles.spec.uid in ("xarm7", "ur5e"):
            gripper_offset_z += 0.010
        center_xy_local = 0.5 * (local_min[:2] + local_max[:2])
        branches: list[_GraspBranch] = []
        serial = 0
        for fraction in _GRASP_AXIAL_FRACTIONS:
            local_point = np.array((
                center_xy_local[0],
                center_xy_local[1],
                local_min[2] + fraction * (local_max[2] - local_min[2]),
            ))
            point = body_position + body_rotation @ local_point
            for sign in (1.0, -1.0):
                closing = sign * base_closing
                tool_z = -world_up
                tool_x = np.cross(closing, tool_z)
                tool_x /= np.linalg.norm(tool_x)
                grasp_rotation = np.column_stack((tool_x, closing, tool_z))
                grasp_position = point.copy()
                grasp_position[2] += gripper_offset_z
                pregrasp_position = grasp_position.copy()
                pregrasp_position[2] += _PREGRASP_CLEARANCE_M
                lifted_position = grasp_position.copy()
                lifted_position[2] += _LIFT_CLEARANCE_M
                wrist_seed = current_q.copy()
                wrist_seed[-1] = np.clip(
                    wrist_seed[-1] + sign * 0.5 * math.pi,
                    self.handles.joint_lower[-1],
                    self.handles.joint_upper[-1],
                )
                seeds = (current_q, wrist_seed)
                pregrasp_ik = planner.solve_ik(
                    pregrasp_position,
                    grasp_rotation,
                    seeds,
                )
                if pregrasp_ik is None:
                    serial += 1
                    continue
                grasp_ik = planner.solve_ik(
                    grasp_position,
                    grasp_rotation,
                    (pregrasp_ik.q, current_q),
                    ignore_bottle=True,
                )
                if grasp_ik is None:
                    serial += 1
                    continue
                body_rotation_in_gripper = grasp_rotation.T @ body_rotation
                body_offset_in_gripper = grasp_rotation.T @ (
                    body_position - grasp_position
                )
                planner.set_carried_transform(
                    body_rotation_in_gripper,
                    body_offset_in_gripper,
                )
                lifted_ik = planner.solve_ik(
                    lifted_position,
                    grasp_rotation,
                    (grasp_ik.q, pregrasp_ik.q),
                    ignore_bottle=True,
                    carried=True,
                )
                if lifted_ik is None:
                    serial += 1
                    continue
                if not planner.edge_valid(
                    grasp_ik.q,
                    lifted_ik.q,
                    ignore_bottle=True,
                    carried=True,
                    allow_bottle_support=True,
                    allow_low_carried_pose=True,
                ):
                    serial += 1
                    continue
                branches.append(_GraspBranch(
                    serial,
                    grasp_position,
                    grasp_rotation,
                    pregrasp_position,
                    lifted_position,
                    body_rotation_in_gripper,
                    body_offset_in_gripper,
                    pregrasp_ik,
                    grasp_ik,
                    lifted_ik,
                ))
                serial += 1
        return branches

    def _placement_candidates(
        self,
        data: mujoco.MjData,
        planner: _CpuMotionPlanner,
        branches: list[_GraspBranch],
        local_min: np.ndarray,
        local_max: np.ndarray,
        table_top: float,
        table_bounds: np.ndarray,
    ) -> tuple[list[_PlacementCandidate], int]:
        body_id = planner.bottle_body
        nominal_xy = data.xpos[body_id, :2] + np.array((-0.10, 0.0))
        radius = 0.5 * float(np.max(local_max[:2] - local_min[:2]))
        edge_margin = radius + _TABLE_EDGE_MARGIN_M
        candidates: list[_PlacementCandidate] = []
        sampled = 0
        serial = 0
        world_up = np.array((0.0, 0.0, 1.0))
        for offset in _PLACEMENT_OFFSETS_M:
            placement_xy = nominal_xy + np.asarray(offset)
            if np.any(placement_xy < table_bounds[:, 0] + edge_margin):
                continue
            if np.any(placement_xy > table_bounds[:, 1] - edge_margin):
                continue
            for yaw in _PLACEMENT_YAWS_RAD:
                sampled += len(branches)
                body_rotation = axis_angle_matrix(world_up, yaw)
                body_position = np.array((
                    placement_xy[0],
                    placement_xy[1],
                    table_top - local_min[2],
                ))
                for branch in branches:
                    planner.set_carried_transform(
                        branch.body_rotation_in_gripper,
                        branch.body_offset_in_gripper,
                    )
                    place_rotation = (
                        body_rotation
                        @ branch.body_rotation_in_gripper.T
                    )
                    place_position = (
                        body_position
                        - place_rotation @ branch.body_offset_in_gripper
                    )
                    preplace_position = place_position.copy()
                    preplace_position[2] += _PREPLACE_CLEARANCE_M
                    preplace_ik = planner.solve_ik(
                        preplace_position,
                        place_rotation,
                        (branch.lifted_ik.q, branch.pregrasp_ik.q),
                        ignore_bottle=True,
                        carried=True,
                    )
                    if preplace_ik is None:
                        serial += 1
                        continue
                    place_ik = planner.solve_ik(
                        place_position,
                        place_rotation,
                        (preplace_ik.q, branch.lifted_ik.q),
                        ignore_bottle=True,
                        carried=True,
                        allow_bottle_support=True,
                        allow_low_carried_pose=True,
                    )
                    if place_ik is None:
                        serial += 1
                        continue
                    if not planner.edge_valid(
                        preplace_ik.q,
                        place_ik.q,
                        ignore_bottle=True,
                        carried=True,
                        allow_bottle_support=True,
                        allow_low_carried_pose=True,
                    ):
                        serial += 1
                        continue
                    retreat_position = place_position.copy()
                    retreat_position[2] += _PREPLACE_CLEARANCE_M
                    retreat_ik = planner.solve_ik(
                        retreat_position,
                        place_rotation,
                        (place_ik.q, preplace_ik.q),
                        ignore_bottle=True,
                        carried=True,
                    )
                    if retreat_ik is None:
                        serial += 1
                        continue
                    manipulability = min(
                        preplace_ik.manipulability,
                        place_ik.manipulability,
                        retreat_ik.manipulability,
                    )
                    joint_margin = min(
                        preplace_ik.joint_margin,
                        place_ik.joint_margin,
                        retreat_ik.joint_margin,
                    )
                    retreat_motion = float(np.linalg.norm(
                        retreat_ik.q - place_ik.q,
                    ))
                    placement_motion = float(np.linalg.norm(
                        preplace_ik.q - branch.lifted_ik.q,
                    ))
                    ee_rotation_motion = float(np.linalg.norm(
                        rotation_vector(
                            branch.grasp_rotation.T @ place_rotation,
                        ),
                    ))
                    prescore = (
                        1.5 * placement_motion
                        + 0.35 * retreat_motion
                        + 0.45 * ee_rotation_motion
                        + 0.10 / max(manipulability, 1e-4)
                        + 0.08 / max(joint_margin, math.radians(1.0))
                    )
                    candidates.append(_PlacementCandidate(
                        branch,
                        placement_xy.copy(),
                        yaw,
                        body_position,
                        body_rotation,
                        place_position,
                        place_rotation,
                        preplace_position,
                        preplace_ik,
                        place_ik,
                        retreat_ik,
                        prescore,
                        serial,
                    ))
                    serial += 1
        candidates.sort(key=lambda item: (item.prescore, item.serial))
        return candidates, sampled

    def _select_rrt_candidate(
        self,
        planner: _CpuMotionPlanner,
        current_q: np.ndarray,
        candidates: list[_PlacementCandidate],
    ) -> tuple[_PlannedCandidate, int]:
        solved: list[_PlannedCandidate] = []
        attempted = min(_RRT_TOP_K, len(candidates))
        for candidate in candidates[:_RRT_TOP_K]:
            planner.set_carried_transform(
                candidate.branch.body_rotation_in_gripper,
                candidate.branch.body_offset_in_gripper,
            )
            rng = np.random.Generator(np.random.PCG64(
                0xAD0B071E + candidate.serial,
            ))
            transfer = planner.rrt_connect(
                candidate.branch.lifted_ik.q,
                candidate.preplace_ik.q,
                rng,
                ignore_bottle=True,
                carried=True,
            )
            if transfer is None:
                continue
            approach = planner.rrt_connect(
                current_q,
                candidate.branch.pregrasp_ik.q,
                rng,
                ignore_bottle=False,
                carried=False,
            )
            if approach is None:
                continue
            cost = (
                self._path_cost(approach)
                + self._path_cost(transfer)
                + 0.65 * float(np.linalg.norm(rotation_vector(
                    candidate.branch.grasp_rotation.T
                    @ candidate.place_rotation,
                )))
                + 0.20 * float(np.linalg.norm(
                    candidate.place_ik.q - candidate.preplace_ik.q,
                ))
                + 0.08 * candidate.prescore
            )
            solved.append(_PlannedCandidate(
                candidate,
                transfer,
                approach,
                cost,
            ))
        if not solved:
            raise RuntimeError(
                "CPU RRTConnect found no collision-free Adjust Bottle path",
            )
        solved.sort(key=lambda item: (item.cost, item.candidate.serial))
        return solved[0], attempted

    @staticmethod
    def _append_joint_path(
        frames: list[TaskFrame],
        planner: _CpuMotionPlanner,
        path: tuple[np.ndarray, ...],
        gripper_closed: bool,
        phase: str,
    ) -> None:
        for q in path[1:]:
            position, rotation = planner.fk(q)
            frames.append(TaskFrame(
                position,
                rotation,
                gripper_closed,
                phase,
            ))

    def plan(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
    ) -> tuple[TaskFrame, ...]:
        mujoco.mj_forward(self.model, data)
        body_id = self._active_body(data)
        local_min, local_max, _ = _bottle_local_geometry(
            self.model,
            body_id,
        )
        bottle_axis = data.xmat[body_id].reshape(3, 3)[:, 2]
        if abs(float(bottle_axis[2])) > 0.30:
            raise RuntimeError("Bottle must start fallen with a near-horizontal axis")
        table_geom, table_top, table_bounds = _table_geometry(
            self.model,
            data,
        )
        planner = _CpuMotionPlanner(
            self.model,
            data,
            self.handles,
            body_id,
            table_geom,
            table_top,
        )
        current_q = data.qpos[self.handles.qpos_ids].copy()
        branches = self._fixed_grasp_branches(
            data,
            planner,
            body_id,
            local_min,
            local_max,
            current_q,
        )
        if not branches:
            raise RuntimeError("No fixed top-down bottle grasp passed CPU IK")
        candidates, sampled = self._placement_candidates(
            data,
            planner,
            branches,
            local_min,
            local_max,
            table_top,
            table_bounds,
        )
        if not candidates:
            raise RuntimeError("No placement candidate passed CPU filters")
        selected, rrt_attempted = self._select_rrt_candidate(
            planner,
            current_q,
            candidates,
        )
        candidate = selected.candidate
        self.last_planning_stats = {
            "fixed_grasp_templates": 4,
            "reachable_grasp_branches": len(branches),
            "sampled_candidates": sampled,
            "filtered_candidates": len(candidates),
            "rrt_candidates_attempted": rrt_attempted,
            "selected_cost": selected.cost,
            "selected_placement_x": float(candidate.placement_xy[0]),
            "selected_placement_y": float(candidate.placement_xy[1]),
            "selected_placement_yaw_deg": math.degrees(
                candidate.placement_yaw,
            ),
            "selected_ee_rotation_deg": math.degrees(float(np.linalg.norm(
                rotation_vector(
                    candidate.branch.grasp_rotation.T
                    @ candidate.place_rotation,
                ),
            ))),
        }

        frames: list[TaskFrame] = []
        append_dwell(
            frames,
            np.asarray(current_position, dtype=float),
            np.asarray(current_rotation, dtype=float),
            False,
            "Open gripper",
            8,
        )
        self._append_joint_path(
            frames,
            planner,
            selected.approach_path,
            False,
            "CPU RRTConnect approach",
        )
        precision_limits = MotionLimits(
            linear_speed_m_s=min(limits.linear_speed_m_s, 0.045),
            angular_speed_rad_s=min(
                limits.angular_speed_rad_s,
                math.radians(18.0),
            ),
            command_rate_hz=limits.command_rate_hz,
        )
        append_blended_motion(
            frames,
            candidate.branch.pregrasp_position,
            candidate.branch.grasp_rotation,
            candidate.branch.grasp_position,
            candidate.branch.grasp_rotation,
            False,
            "Descend to fixed bottle grasp",
            precision_limits,
            start_speed_m_s=0.0,
            end_speed_m_s=0.0,
        )
        append_dwell(
            frames,
            candidate.branch.grasp_position,
            candidate.branch.grasp_rotation,
            True,
            "Close gripper on bottle",
            gripper_close_dwell_ticks(limits),
        )
        self._append_joint_path(
            frames,
            planner,
            tuple(planner._resample_path((
                candidate.branch.grasp_ik.q,
                candidate.branch.lifted_ik.q,
            ))),
            True,
            "Lift bottle",
        )
        self._append_joint_path(
            frames,
            planner,
            selected.transfer_path,
            True,
            "CPU RRTConnect transfer",
        )
        self._append_joint_path(
            frames,
            planner,
            tuple(planner._resample_path((
                candidate.preplace_ik.q,
                candidate.place_ik.q,
            ))),
            True,
            "Place bottle upright",
        )
        append_dwell(
            frames,
            candidate.place_position,
            candidate.place_rotation,
            True,
            "Hold bottle upright",
            10,
        )
        gripper_release_frames = max(
            1,
            int(math.ceil(
                GRIPPER_TRAVEL_TIME * limits.command_rate_hz,
            )),
        )
        append_dwell(
            frames,
            candidate.place_position,
            candidate.place_rotation,
            False,
            "Release bottle",
            gripper_release_frames,
        )
        settle_frames = max(
            1,
            int(math.ceil(
                _RELEASE_SETTLE_SECONDS * limits.command_rate_hz,
            )),
        )
        append_dwell(
            frames,
            candidate.place_position,
            candidate.place_rotation,
            False,
            "Post-release stability check",
            settle_frames,
        )
        return tuple(frames)


__all__ = ("StandFallenBottle", "_bottle_local_geometry")
