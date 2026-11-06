"""Three-stage round-handle pot task: open, add pear, and close."""

from __future__ import annotations

import mujoco
import numpy as np

from ...simulation.robot import RobotHandles, ee_pose, set_gripper_fully_open
from ...simulation.randomization.objects import (
    _geom_world_points, body_planar_footprint, polygon_distance,
)
from .fruit_receptacles import PlaceFruit
from .pick_place import append_blended_motion
from .pot_lid import ManipulatePotLid, _is_descendant, lid_table_destination
from .types import PREGRASP_CLEARANCE_M, MotionLimits, TaskFrame


# Geometric margin after accounting for the complete open hand/finger shape.
# Also absorbs the existing grasp/pregrasp perturbations and tracking error.
PEAR_POT_TRANSIT_CLEARANCE_M = 0.020
PEAR_POT_TRANSIT_POLICY_REVISION = 1


class RoundHandlePotPearSequence:
    """Compose the existing lid and fruit skills around one live pot scene."""

    def __init__(
        self,
        model: mujoco.MjModel,
        handles: RobotHandles,
    ) -> None:
        self.model = model
        self.handles = handles

    def plan_first_subtask(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
    ) -> tuple[TaskFrame, ...]:
        return ManipulatePotLid(
            self.model,
            self.handles,
            close_pot=False,
            expected_kind="cylindrical",
        ).plan(data, current_position, current_rotation, limits)

    def plan_pear_subtask(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
        *, candidate_index: int | None = None,
    ) -> tuple[TaskFrame, ...]:
        planner = PlaceFruit(
            self.model,
            self.handles,
            fruit="pear",
            receptacle="pot",
            receptacle_body_name="teleop_pot",
        )
        options = dict(retract_after_release=True, dwell_after_retract=False,
                       candidate_index=candidate_index)
        frames = planner.plan(
            data,
            current_position,
            current_rotation,
            limits,
            **options,
        )
        approach = tuple(frame for frame in frames[:next(
            i for i, frame in enumerate(frames) if frame.gripper_closed
        )])
        safe_z = self._pot_departure_height(data, current_position, current_rotation, approach)
        if safe_z is None:
            return frames
        grasp = approach[-1]
        safe_z = max(safe_z, float(current_position[2]),
                     float(grasp.position[2] + PREGRASP_CLEARANCE_M))
        raised = np.asarray(current_position, dtype=float).copy()
        raised[2] = safe_z
        overhead = grasp.position.copy()
        overhead[2] = safe_z
        prefix: list[TaskFrame] = []
        # Finish the vertical retreat before any lateral motion or turn.
        append_blended_motion(prefix, current_position, current_rotation,
            raised, current_rotation, False, "Raise before approaching pear", limits, 0., 0.)
        append_blended_motion(prefix, raised, current_rotation,
            overhead, grasp.rotation, False, "Move above pear", limits, 0., 0.)
        # The ordinary fruit skill now descends only over the pear, after the
        # hand has crossed the complete pot/handle footprint at safe height.
        return (*prefix, *planner.plan(data, overhead, grasp.rotation, limits, **options))

    def _pot_departure_height(
        self, data: mujoco.MjData, current_position: np.ndarray,
        current_rotation: np.ndarray, approach: tuple[TaskFrame, ...],
    ) -> float | None:
        """Raise only when the open-gripper approach sweeps through the pot."""
        model = self.model
        pot = int(model.body("teleop_pot").id)
        pot_geoms = [g for g in range(model.ngeom)
                     if _is_descendant(model, int(model.geom_bodyid[g]), pot)
                     and (model.geom_contype[g] or model.geom_conaffinity[g])]
        pot_top = max(float(_geom_world_points(model, data, g)[:, 2].max()) for g in pot_geoms)
        footprint = body_planar_footprint(model, data, pot, include_visual_geoms=True)
        # Measure the open collision envelope in the TCP frame without
        # changing the live state; include palm and both finger meshes/pads.
        snapshot = mujoco.MjData(model)
        mujoco.mj_copyData(snapshot, model, data)
        set_gripper_fully_open(model, snapshot, self.handles)
        mujoco.mj_forward(model, snapshot)
        hand = int(model.site_bodyid[self.handles.ee_site_id])
        hand_geoms = [g for g in range(model.ngeom)
                      if _is_descendant(model, int(model.geom_bodyid[g]), hand)
                      and (model.geom_contype[g] or model.geom_conaffinity[g])]
        tcp, rotation = ee_pose(snapshot, self.handles)
        local = (np.vstack([_geom_world_points(model, snapshot, g) for g in hand_geoms]) - tcp) @ rotation
        rotations = [current_rotation, *(f.rotation for f in approach)]
        unique = dict.fromkeys(tuple(np.asarray(r).ravel()) for r in rotations)
        offsets = [local @ np.asarray(r).reshape(3, 3).T for r in unique]
        radius = max(float(np.linalg.norm(points[:, :2], axis=1).max()) for points in offsets)
        drop = max(0., max(-float(points[:, 2].min()) for points in offsets))
        safe_z = pot_top + drop + PEAR_POT_TRANSIT_CLEARANCE_M
        previous = np.asarray(current_position)
        for frame in approach:
            segment = np.array((previous[:2], frame.position[:2]))
            if (min(float(previous[2]), float(frame.position[2])) < safe_z
                    and polygon_distance(segment, footprint) < radius + PEAR_POT_TRANSIT_CLEARANCE_M):
                return safe_z
            previous = frame.position
        return None

    def plan_close_subtask(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
    ) -> tuple[TaskFrame, ...]:
        close_frames = ManipulatePotLid(
            self.model,
            self.handles,
            close_pot=True,
            expected_kind="cylindrical",
        ).plan(
            data,
            current_position,
            current_rotation,
            limits,
        )
        return tuple(close_frames)

    def plan_remaining_subtasks(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
    ) -> tuple[TaskFrame, ...]:
        """Compatibility helper for callers that explicitly request a preview."""
        pear_frames = self.plan_pear_subtask(
            data, current_position, current_rotation, limits,
        )
        close_frames = self.plan_close_subtask(
            data, pear_frames[-1].position, pear_frames[-1].rotation, limits,
        )
        return (*pear_frames, *close_frames)

    def preview_data_after_lid_release(
        self,
        data: mujoco.MjData,
    ) -> mujoco.MjData:
        """Clone the scene and place the lid at the open skill's destination."""
        preview = mujoco.MjData(self.model)
        mujoco.mj_copyData(preview, self.model, data)
        lid_body = int(mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "teleop_pot_lid",
        ))
        if lid_body < 0:
            raise RuntimeError("Round-handle pot scene is missing its lid")
        joint = int(self.model.body_jntadr[lid_body])
        qpos_address = int(self.model.jnt_qposadr[joint])
        dof_address = int(self.model.jnt_dofadr[joint])
        preview.qpos[qpos_address:qpos_address + 3] = lid_table_destination(
            self.model,
            data,
            self.handles,
            expected_kind="cylindrical",
        )
        preview.qpos[qpos_address + 3:qpos_address + 7] = data.xquat[lid_body]
        preview.qvel[dof_address:dof_address + 6] = 0.0
        mujoco.mj_forward(self.model, preview)
        return preview


__all__ = ("RoundHandlePotPearSequence",)
