"""Top-pick one object and align it with its matching paper outline."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .pick_place import (
    _NARROW_FINGERTIP_CONTACT_HEIGHT_THRESHOLD_M,
    PickBox,
    _nearest_downward_rotation,
    _plan_top_pick,
    append_blended_motion,
    append_dwell,
    gripper_vertical_envelope,
)
from .types import MotionLimits, TaskFrame
from ...simulation.robot import RobotHandles


_SMALLEST_CUBE_GRASP_Z_ADJUSTMENT_M = -0.010


def _required_id(
    model: mujoco.MjModel,
    object_type: mujoco.mjtObj,
    name: str,
) -> int:
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise RuntimeError(f"Paper placement object is missing: {name}")
    return int(object_id)


def _limited(limits: MotionLimits, speed: float) -> MotionLimits:
    return MotionLimits(
        linear_speed_m_s=min(limits.linear_speed_m_s, speed),
        angular_speed_rad_s=limits.angular_speed_rad_s,
        command_rate_hz=limits.command_rate_hz,
    )


class PlaceBlockOnPaper:
    """Use one direct, axis-aligned pick-transfer-place trajectory."""

    def __init__(
        self,
        model: mujoco.MjModel,
        handles: RobotHandles,
        *,
        object_label: str = "block",
    ) -> None:
        self.model = model
        self.handles = handles
        self.object_label = str(object_label)

    def _active_object(self) -> str:
        active: list[str] = []
        for body_id in range(self.model.nbody):
            name = (
                mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_BODY, body_id,
                )
                or ""
            )
            if not name.startswith("paper_object_"):
                continue
            geom_ids = np.flatnonzero(self.model.geom_bodyid == body_id)
            if np.any(self.model.geom_contype[geom_ids] != 0):
                active.append(name)
        if len(active) != 1:
            raise RuntimeError(
                f"Expected one active paper-placement object, found {active}",
            )
        return active[0]

    def _pick_cylinder(
        self,
        data: mujoco.MjData,
        body_name: str,
        geom_name: str,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
        *,
        upright: bool,
    ):
        body_id = _required_id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, body_name,
        )
        geom_id = _required_id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name,
        )
        object_rotation = data.xmat[body_id].reshape(3, 3)
        if upright:
            grasp_rotation = _nearest_downward_rotation(current_rotation)
        else:
            closing_axis = object_rotation[:, 1].copy()
            closing_axis[2] = 0.0
            closing_axis /= max(float(np.linalg.norm(closing_axis)), 1e-12)
            if closing_axis @ current_rotation[:, 1] < 0.0:
                closing_axis *= -1.0
            tool_z = np.array((0.0, 0.0, -1.0))
            tool_x = np.cross(closing_axis, tool_z)
            tool_x /= max(float(np.linalg.norm(tool_x)), 1e-12)
            grasp_rotation = np.column_stack((tool_x, closing_axis, tool_z))
        radius = float(self.model.geom_size[geom_id, 0])
        half_length = float(self.model.geom_size[geom_id, 1])
        envelope = gripper_vertical_envelope(self.model, self.handles)
        grasp_height_bias = (
            0.0 if upright else 0.006 if radius <= 0.0151 else 0.0
        )
        # The xArm7 and UR5e finger envelopes extend substantially farther
        # below the EE site than Panda's.  A midpoint grasp on a lying
        # cylinder can therefore put the open/closing pad through the table.
        # Solve the supported-object clearance/contact constraints explicitly
        # while retaining Panda's existing tuned midpoint.
        if (
            not upright
            and self.handles.spec.uid in ("xarm7", "ur5e")
        ):
            gripper_offset_z = envelope.safe_tabletop_center_offset(
                radius,
                height_bias_m=grasp_height_bias,
            )
        else:
            gripper_offset_z = None
        return _plan_top_pick(
            data.geom_xpos[geom_id].copy(),
            half_length if upright else radius,
            radius if upright else float(np.hypot(radius, half_length)),
            envelope,
            grasp_rotation,
            current_position,
            current_rotation,
            limits,
            0.085,
            0.095,
            "cylinder",
            body_id,
            grasp_height_bias_m=grasp_height_bias,
            gripper_offset_z_m=(
                envelope.upper_box_center_offset(
                    half_length,
                    height_bias_m=(
                        0.006
                        if (
                            upright
                            and envelope.finger_contact_height_m
                            >= _NARROW_FINGERTIP_CONTACT_HEIGHT_THRESHOLD_M
                        )
                        else 0.0
                    ),
                )
                if upright else gripper_offset_z
            ),
        )

    @staticmethod
    def _alignment_delta(
        object_axis: np.ndarray,
        decal_axis: np.ndarray,
        symmetry_rad: float,
    ) -> float:
        source = float(np.arctan2(object_axis[1], object_axis[0]))
        target = float(np.arctan2(decal_axis[1], decal_axis[0]))
        delta = target - source
        return float(
            (delta + 0.5 * symmetry_rad) % symmetry_rad
            - 0.5 * symmetry_rad
        )

    def plan(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
    ) -> tuple[TaskFrame, ...]:
        block_name = self._active_object()
        variant_name = block_name.removeprefix("paper_object_")
        object_kind, size_name, *pose_parts = variant_name.split("_")
        upright = pose_parts == ["upright"]
        if pose_parts not in ([], ["upright"]):
            raise RuntimeError(f"Unknown paper-placement pose: {variant_name}")
        block_geom_name = f"{block_name}_geom"
        region_name = f"paper_decal_{variant_name}"
        block_body = _required_id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, block_name,
        )
        block_geom = _required_id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, block_geom_name,
        )
        region_body = _required_id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, region_name,
        )

        if object_kind == "cylinder":
            pick = self._pick_cylinder(
                data,
                block_name,
                block_geom_name,
                current_position,
                current_rotation,
                limits,
                upright=upright,
            )
        else:
            pick = PickBox(
                self.model,
                body_name=block_name,
                geom_name=block_geom_name,
                gripper_envelope=gripper_vertical_envelope(
                    self.model, self.handles,
                ),
                approach_clearance_m=0.085,
                lift_clearance_m=0.095,
                gripper_offset_z_adjustment_m=(
                    _SMALLEST_CUBE_GRASP_Z_ADJUSTMENT_M
                    if (
                        object_kind == "cube"
                        and size_name == "2"
                        and self.handles.spec.uid == "panda"
                    )
                    else 0.0
                ),
                object_label=self.object_label,
            ).plan(
                data,
                current_position,
                current_rotation,
                limits,
            )

        block_center = data.geom_xpos[block_geom].copy()
        object_in_gripper = (
            pick.grasp_rotation.T @ (block_center - pick.grasp_position)
        )
        object_rotation = data.xmat[block_body].reshape(3, 3)
        decal_rotation = data.xmat[region_body].reshape(3, 3)
        reference_axis = (
            object_rotation[:, 0]
            if object_kind == "cube" or upright
            else object_rotation[:, 2]
        )
        symmetry = (
            0.5 * np.pi
            if object_kind == "cube" or (upright and object_kind == "box")
            else np.pi
        )
        yaw_delta = (
            0.0
            if upright and object_kind == "cylinder"
            else self._alignment_delta(
                reference_axis,
                decal_rotation[:, 0],
                symmetry,
            )
        )
        cosine = np.cos(yaw_delta)
        sine = np.sin(yaw_delta)
        yaw_rotation = np.array((
            (cosine, -sine, 0.0),
            (sine, cosine, 0.0),
            (0.0, 0.0, 1.0),
        ))
        placement_rotation = yaw_rotation @ pick.grasp_rotation
        table_body = _required_id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "work_surface",
        )
        table_geom = int(self.model.body_geomadr[table_body])
        table_top = float(
            data.geom_xpos[table_geom, 2]
            + self.model.geom_size[table_geom, 2]
        )
        desired_center = data.xpos[region_body].copy()
        if (
            upright
            and object_kind == "box"
            and self.handles.spec.uid == "xarm7"
            and float(self.model.geom_size[block_geom, 0]) <= 0.0151
        ):
            # The narrow upright box settles consistently away from the xArm
            # tool axis after closure. Compensate the measured world-frame
            # residual; wider variants do not exhibit this slip.
            desired_center[:2] += (-0.004, -0.005)
        object_height = 2.0 * pick.object_vertical_half_extent
        release_clearance = (
            0.012
            if object_height <= 0.0201
            else 0.009
            if object_height <= 0.0301
            else 0.001
        )
        desired_center[2] = (
            table_top
            + pick.object_vertical_half_extent
            + release_clearance
        )
        place_position = (
            desired_center - placement_rotation @ object_in_gripper
        )
        transfer_height = max(
            float(pick.lifted_position[2]),
            float(place_position[2] + 0.100),
            0.510,
        )
        raised = pick.lifted_position.copy()
        raised[2] = transfer_height
        above = place_position.copy()
        above[2] = transfer_height

        lift_limits = _limited(limits, 0.105)
        transfer_limits = MotionLimits(
            linear_speed_m_s=min(
                limits.linear_speed_m_s,
                0.080 if object_kind != "cube" else 0.110,
            ),
            angular_speed_rad_s=min(
                limits.angular_speed_rad_s,
                math.radians(
                    15.0 if object_kind != "cube" else 30.0,
                ),
            ),
            command_rate_hz=limits.command_rate_hz,
        )
        lower_limits = _limited(limits, 0.070)
        frames = list(pick.frames)
        if transfer_height > pick.lifted_position[2] + 1e-9:
            append_blended_motion(
                frames,
                pick.lifted_position,
                pick.grasp_rotation,
                raised,
                pick.grasp_rotation,
                True,
                "Raise block to transfer height",
                lift_limits,
                start_speed_m_s=lift_limits.linear_speed_m_s,
                end_speed_m_s=lift_limits.linear_speed_m_s,
            )
        append_blended_motion(
            frames,
            raised,
            pick.grasp_rotation,
            above,
            placement_rotation,
            True,
            f"Move {self.object_label} above matching paper",
            transfer_limits,
            start_speed_m_s=lift_limits.linear_speed_m_s,
            end_speed_m_s=lower_limits.linear_speed_m_s,
        )
        append_blended_motion(
            frames,
            above,
            placement_rotation,
            place_position,
            placement_rotation,
            True,
            f"Lower {self.object_label} onto matching paper",
            lower_limits,
            start_speed_m_s=lower_limits.linear_speed_m_s,
            end_speed_m_s=0.0,
        )
        append_dwell(
            frames,
            place_position,
            placement_rotation,
            True,
            "Hold aligned above matching paper",
            12,
        )
        append_dwell(
            frames,
            place_position,
            placement_rotation,
            False,
            f"Release {self.object_label}",
            20,
        )
        retreat = place_position.copy()
        retreat[2] += 0.100
        append_blended_motion(
            frames,
            place_position,
            placement_rotation,
            retreat,
            placement_rotation,
            False,
            "Retract after placement",
            lift_limits,
            start_speed_m_s=0.0,
            end_speed_m_s=0.0,
        )
        append_dwell(
            frames,
            retreat,
            placement_rotation,
            False,
            f"{self.object_label.capitalize()} placed on paper",
            20,
        )
        return tuple(frames)
