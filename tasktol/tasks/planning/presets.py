"""Scene task registry and feedback-paced execution of generated skill plans."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from ...geometry import project_rotation_target, rotation_error_in_frame, rotation_vector
from ...simulation.scenes import SceneManager
from ..catalog import BALL_TO_PLATE_TASK, BLOCK_TO_PLATE_TASK, CYLINDER_TO_PLATE_TASK
from .pick_place import (
    PickBox,
    PickCylinder,
    PickSphere,
    PlaceOnPlate,
    sample_approach_offset,
    sample_height_variation,
    sample_motion_speed_scale,
)
from .types import MotionLimits, TaskCommand, TaskFrame


class PresetTaskExecutor:
    """Build the selected skill sequence and stream its 10 Hz commands."""

    _PICK_SPECS = {
        BLOCK_TO_PLATE_TASK: (PickBox, "teleop_tall_block", "teleop_tall_block_geom"),
        BALL_TO_PLATE_TASK: (PickSphere, "teleop_ball", "teleop_ball_geom"),
        CYLINDER_TO_PLATE_TASK: (PickCylinder, "teleop_cylinder", "teleop_cylinder_geom"),
    }
    TASKS_BY_SCENE = {"Blocks": tuple(_PICK_SPECS)}
    _LIMITS = MotionLimits(linear_speed_m_s=0.150, angular_speed_rad_s=math.radians(45.0))
    _POSITION_GATE = 0.018
    _ROTATION_GATE = math.radians(12.0)
    _MAX_GATE_TICKS = 6
    _PLATE_TRANSFER_CLEARANCE_M = 0.030

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.frames: list[TaskFrame] = []
        self.index = 0
        self._gate_ticks = 0
        self.active = False
        self.status = "Preset task: idle"

    @classmethod
    def task_names(cls, scene_name: str) -> tuple[str, ...]:
        return cls.TASKS_BY_SCENE.get(scene_name, ())

    def cancel(self, reason: str = "cancelled") -> None:
        self.frames.clear()
        self.index = 0
        self._gate_ticks = 0
        self.active = False
        self.status = f"Preset task: {reason}"

    def start(
        self,
        task_name: str,
        scene_name: str,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        domain_seed: int = -1,
    ) -> None:
        if scene_name != "Blocks" or task_name not in self._PICK_SPECS:
            raise ValueError("The selected preset task is not available in this scene.")
        mujoco.mj_forward(self.model, data)

        # The first standardized task is deliberately only a composition of
        # the two skills that are currently needed.  Additional object rules
        # are added only when a later task requires them.
        (
            grasp_height_sample,
            release_height_fraction,
            transfer_height_margin,
        ) = sample_height_variation(domain_seed)
        speed_scale = sample_motion_speed_scale(domain_seed)
        motion_limits = MotionLimits(
            linear_speed_m_s=self._LIMITS.linear_speed_m_s * speed_scale,
            angular_speed_rad_s=self._LIMITS.angular_speed_rad_s * speed_scale,
            command_rate_hz=self._LIMITS.command_rate_hz,
        )
        transfer_clearance = self._PLATE_TRANSFER_CLEARANCE_M + transfer_height_margin
        pick_type, object_body, object_geom = self._PICK_SPECS[task_name]
        pick = pick_type(
            self.model,
            body_name=object_body,
            geom_name=object_geom,
            lift_clearance_m=transfer_clearance,
        ).plan(
            data, current_position, current_rotation, motion_limits,
            grasp_height_sample=grasp_height_sample,
            approach_offset=sample_approach_offset(domain_seed),
        )
        place = PlaceOnPlate(
            self.model,
            body_name="teleop_plate",
            bottom_geom_name="teleop_plate_bottom",
            top_geom_name="teleop_plate_top",
            obstacle_body_names=SceneManager.body_names(scene_name),
            approach_clearance_m=transfer_clearance,
            obstacle_vertical_margin_m=transfer_height_margin,
        ).plan(
            data, pick, motion_limits,
            release_height_fraction=release_height_fraction,
        )
        self.frames = [*pick.frames, *place]
        self.index = 0
        self._gate_ticks = 0
        self.active = True
        self.status = f"Preset task: running 1/{len(self.frames)} - {self.frames[0].phase}"

    def command(
        self,
        actual_position: np.ndarray,
        actual_rotation: np.ndarray,
        active_dofs: np.ndarray | None = None,
        tolerance_rotation: np.ndarray | None = None,
    ) -> TaskCommand | None:
        if not self.active or not self.frames:
            return None
        constrained = np.ones(6, dtype=bool) if active_dofs is None else np.asarray(active_dofs, dtype=bool)
        if constrained.shape != (6,):
            raise ValueError("active_dofs must contain six Cartesian-axis flags")
        frame = self.frames[self.index]
        frame_rotation = frame.rotation if tolerance_rotation is None else project_rotation_target(frame.rotation, tolerance_rotation, constrained[3:])
        position_error = float(np.linalg.norm((frame.position - actual_position)[constrained[:3]]))
        if tolerance_rotation is None:
            rotation_components = rotation_vector(frame_rotation.T @ actual_rotation)
        else:
            rotation_components = rotation_error_in_frame(actual_rotation, frame_rotation, tolerance_rotation)
        rotation_error = float(np.linalg.norm(rotation_components[constrained[3:]]))
        reached = position_error <= self._POSITION_GATE and rotation_error <= self._ROTATION_GATE
        self._gate_ticks += 1
        if reached or self._gate_ticks >= self._MAX_GATE_TICKS:
            self.index += 1
            self._gate_ticks = 0
            if self.index >= len(self.frames):
                self.active = False
                self.status = "Preset task: completed"
                return TaskCommand(frame.position.copy(), frame_rotation.copy(), frame.gripper_closed, self.status)
            frame = self.frames[self.index]
            frame_rotation = frame.rotation if tolerance_rotation is None else project_rotation_target(frame.rotation, tolerance_rotation, constrained[3:])
        self.status = f"Preset task: running {self.index + 1}/{len(self.frames)} - {frame.phase}"
        return TaskCommand(frame.position.copy(), frame_rotation.copy(), frame.gripper_closed, self.status)

    def trajectory_command(self) -> TaskCommand | None:
        """Return exactly one precomputed 10 Hz trajectory frame.

        Unlike :meth:`command`, this path is deliberately independent of the
        measured robot state.  Dataset actions therefore describe the scripted
        expert trajectory rather than feedback-paced controller holds.
        """
        if not self.active or not self.frames:
            return None

        frame = self.frames[self.index]
        self.index += 1
        if self.index >= len(self.frames):
            self.active = False
            self.status = "Preset task: completed"
        else:
            next_frame = self.frames[self.index]
            self.status = (
                f"Preset task: running {self.index + 1}/{len(self.frames)}"
                f" - {next_frame.phase}"
            )
        return TaskCommand(
            frame.position.copy(), frame.rotation.copy(),
            frame.gripper_closed, self.status,
        )

    def first_moving_trajectory_command(
        self,
        reference_position: np.ndarray,
        reference_rotation: np.ndarray,
        atol: float = 1e-12,
    ) -> TaskCommand | None:
        """Skip leading pose holds and return the first Cartesian motion."""
        while self.active:
            command = self.trajectory_command()
            assert command is not None
            translation = command.position - reference_position
            rotation = rotation_vector(reference_rotation.T @ command.rotation)
            if np.linalg.norm(translation) > atol or np.linalg.norm(rotation) > atol:
                return command
        return None


__all__ = (
    "PresetTaskExecutor", "TaskCommand", "TaskFrame",
)
