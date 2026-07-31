from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from ...geometry import rotation_vector
from ...simulation.robot import RobotHandles


@dataclass(frozen=True)
class KinematicState:
    position: np.ndarray
    rotation: np.ndarray
    jacobian: np.ndarray
    manipulability: float | None
    link_points: np.ndarray | None


class RobotKinematics:
    """Side-effect-free MuJoCo FK queries used by the optimizer."""

    def __init__(self, model: mujoco.MjModel, handles: RobotHandles) -> None:
        self.model = model
        self.handles = handles
        self._data = mujoco.MjData(model)
        # The author implementation represents a serial arm as joint-frame
        # points and measures distances between non-adjacent frame segments.
        self._link_body_ids = handles.link_body_ids.copy()

    def evaluate(self, q: np.ndarray, *, include_manipulability: bool = True, include_link_points: bool = True) -> KinematicState:
        self._data.qpos[self.handles.qpos_ids] = q
        mujoco.mj_forward(self.model, self._data)
        position = self._data.site_xpos[self.handles.ee_site_id].copy()
        rotation = self._data.site_xmat[self.handles.ee_site_id].reshape(3, 3).copy()
        jac_pos = np.zeros((3, self.model.nv))
        jac_rot = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self._data, jac_pos, jac_rot, self.handles.ee_site_id)
        # The paper evaluates pose errors in the goal/tool frame.  Tool-frame
        # angular rows also preserve the existing teleoperator convention.
        jacobian = np.vstack((jac_pos[:, self.handles.dof_ids], rotation.T @ jac_rot[:, self.handles.dof_ids]))
        manipulability = None
        if include_manipulability:
            # Match RelaxedIK Core's ``get_manipulability_immutable``:
            # sqrt(clamp(det(J J^T), 0, 1)), using the unscaled base-frame
            # 6-D geometric Jacobian.  The pose Jacobian above remains in
            # the goal frame because that is a separate pose-error convention.
            base_jacobian = np.vstack((jac_pos[:, self.handles.dof_ids], jac_rot[:, self.handles.dof_ids]))
            determinant = float(np.linalg.det(base_jacobian @ base_jacobian.T))
            manipulability = float(np.sqrt(np.clip(determinant, 0.0, 1.0)))
        link_points = self._data.xpos[self._link_body_ids].copy() if include_link_points else None
        return KinematicState(position, rotation, jacobian, manipulability, link_points)

    @staticmethod
    def pose_error(
        state: KinematicState,
        goal_position: np.ndarray,
        goal_rotation: np.ndarray,
        tolerance_rotation: np.ndarray | None = None,
    ) -> np.ndarray:
        # Translation tasks are always the base/world X, Y and Z axes.
        position_error = state.position - goal_position
        rotation_error = rotation_vector(goal_rotation.T @ state.rotation)
        if tolerance_rotation is not None:
            # Convert the actual-minus-goal rotation vector from the goal frame
            # through world into the fixed rotational tolerance frame.
            rotation_error = tolerance_rotation.T @ goal_rotation @ rotation_error
        return np.concatenate((position_error, rotation_error))

    @staticmethod
    def pose_error_jacobian(
        state: KinematicState,
        goal_rotation: np.ndarray,
        tolerance_rotation: np.ndarray | None = None,
    ) -> np.ndarray:
        """Analytic Jacobian of :meth:`pose_error`.

        MuJoCo supplies world-frame geometric angular velocity. The SO(3)
        left-Jacobian inverse maps that velocity through the logarithm used by
        ``pose_error``; this remains exact away from the log map's pi branch.
        """
        goal_rotation = np.asarray(goal_rotation, dtype=float)
        error_goal = rotation_vector(goal_rotation.T @ state.rotation)
        angle = float(np.linalg.norm(error_goal))
        skew = np.array((
            (0.0, -error_goal[2], error_goal[1]),
            (error_goal[2], 0.0, -error_goal[0]),
            (-error_goal[1], error_goal[0], 0.0),
        ))
        if angle < 1e-5:
            coefficient = 1.0 / 12.0 + angle * angle / 720.0
        else:
            coefficient = (
                1.0 - 0.5 * angle / np.tan(0.5 * angle)
            ) / (angle * angle)
        log_left_inverse = (
            np.eye(3)
            - 0.5 * skew
            + coefficient * (skew @ skew)
        )
        # ``state.jacobian`` stores tool-frame angular rows.
        angular_world = state.rotation @ state.jacobian[3:]
        output_frame = (
            goal_rotation.T
            if tolerance_rotation is None
            else np.asarray(tolerance_rotation, dtype=float).T
        )
        rotation_jacobian = (
            output_frame @ angular_world
        )
        # The log derivative acts before the final fixed-frame transform.
        if tolerance_rotation is None:
            rotation_jacobian = (
                log_left_inverse @ rotation_jacobian
            )
        else:
            rotation_jacobian = (
                tolerance_rotation.T
                @ goal_rotation
                @ log_left_inverse
                @ goal_rotation.T
                @ angular_world
            )
        return np.vstack((state.jacobian[:3], rotation_jacobian))


# Backwards-compatible public name used by existing tests and imports.
PandaKinematics = RobotKinematics
