from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from teleop.math3d import rotation_vector
from teleop.model import RobotHandles


@dataclass(frozen=True)
class KinematicState:
    position: np.ndarray
    rotation: np.ndarray
    jacobian: np.ndarray
    manipulability: float | None
    link_points: np.ndarray | None


class PandaKinematics:
    """Side-effect-free MuJoCo FK queries used by the optimizer."""

    _ROW_SCALE = np.array([1.0, 1.0, 1.0, 0.25, 0.25, 0.25])

    def __init__(self, model: mujoco.MjModel, handles: RobotHandles) -> None:
        self.model = model
        self.handles = handles
        self._data = mujoco.MjData(model)
        # The author implementation represents a serial arm as joint-frame
        # points and measures distances between non-adjacent frame segments.
        self._link_body_ids = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"link{i}") for i in range(8)], dtype=int
        )
        if np.any(self._link_body_ids < 0):
            raise RuntimeError("The Panda model is missing link0 through link7 bodies required for self-collision IK.")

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
            singular_values = np.linalg.svd(jacobian * self._ROW_SCALE[:, None], compute_uv=False)
            manipulability = float(np.prod(singular_values))
        link_points = self._data.xpos[self._link_body_ids].copy() if include_link_points else None
        return KinematicState(position, rotation, jacobian, manipulability, link_points)

    @staticmethod
    def pose_error(state: KinematicState, goal_position: np.ndarray, goal_rotation: np.ndarray) -> np.ndarray:
        position_error = goal_rotation.T @ (state.position - goal_position)
        rotation_error = rotation_vector(goal_rotation.T @ state.rotation)
        return np.concatenate((position_error, rotation_error))
