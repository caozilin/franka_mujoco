"""Scene-aware Cartesian task generation for one-click demonstrations."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from .math3d import axis_angle_matrix, project_rotation_target, rotation_error_in_frame, rotation_vector


BLOCK_TO_PLATE_TASK = "Blue block -> plate"


@dataclass(frozen=True)
class TaskFrame:
    position: np.ndarray
    rotation: np.ndarray
    gripper_closed: bool
    phase: str


@dataclass(frozen=True)
class TaskCommand:
    position: np.ndarray
    rotation: np.ndarray
    gripper_closed: bool
    status: str


class PresetTaskExecutor:
    """Generate and advance feedback-paced 10 Hz Cartesian task frames."""

    TASKS_BY_SCENE = {
        "Blocks": (BLOCK_TO_PLATE_TASK,),
        "Pen + holder": (),
        "Pot + lid": (),
    }
    _LINEAR_SPEED = 0.200  # m/s
    _ANGULAR_SPEED = math.radians(45.0)  # rad/s
    _POSITION_GATE = 0.018  # m
    _ROTATION_GATE = math.radians(12.0)
    _MAX_GATE_TICKS = 6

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
    ) -> None:
        if scene_name != "Blocks" or task_name != BLOCK_TO_PLATE_TASK:
            raise ValueError("The selected preset task is only available in the Blocks scene.")
        mujoco.mj_forward(self.model, data)
        self.frames = self._build_block_to_plate(data, current_position, current_rotation)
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

    def _body_id(self, name: str) -> int:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise RuntimeError(f"Preset-task body not found: {name}")
        return body_id

    def _geom_id(self, name: str) -> int:
        geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom_id < 0:
            raise RuntimeError(f"Preset-task geometry not found: {name}")
        return geom_id

    def _build_block_to_plate(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
    ) -> list[TaskFrame]:
        block_body = self._body_id("teleop_tall_block")
        block_geom = self._geom_id("teleop_tall_block_geom")
        plate_body = self._body_id("teleop_plate")
        plate_bottom = self._geom_id("teleop_plate_bottom")
        plate_top_geom = self._geom_id("teleop_plate_top")

        block_center = data.xpos[block_body].copy()
        block_rotation = data.xmat[block_body].reshape(3, 3).copy()
        block_half_size = self.model.geom_size[block_geom, :3].copy()
        vertical_half_extent = float(np.sum(np.abs(block_rotation[2]) * block_half_size))
        horizontal_radius = float(np.linalg.norm(block_half_size[:2]))
        plate_center = data.xpos[plate_body].copy()
        plate_radius = float(self.model.geom_size[plate_bottom, 0])
        plate_top = float(
            data.geom_xpos[plate_top_geom, 2]
            + abs(data.geom_xmat[plate_top_geom].reshape(3, 3)[2, 2]) * self.model.geom_size[plate_top_geom, 1]
        )
        if horizontal_radius + 0.010 >= plate_radius:
            raise RuntimeError("The blue block does not fit inside the plate with a safe margin.")

        grasp_rotation = self._downward_grasp_rotation(block_rotation, block_half_size, current_rotation)
        grasp_offset = min(0.020, 0.50 * vertical_half_extent)
        grasp_position = block_center.copy()
        grasp_position[2] += grasp_offset
        destination_center = np.array((plate_center[0], plate_center[1], plate_top + vertical_half_extent + 0.002))
        place_position = destination_center.copy()
        place_position[2] += grasp_offset
        safe_z = max(
            float(current_position[2]),
            float(block_center[2] + vertical_half_extent + 0.125),
            float(destination_center[2] + vertical_half_extent + 0.125),
        )
        preplace = np.array((plate_center[0], plate_center[1], safe_z))

        frames: list[TaskFrame] = []
        self._append_dwell(frames, current_position, current_rotation, False, "Open gripper", 10)
        self._append_motion(frames, current_position, current_rotation, grasp_position, grasp_rotation, False, "Approach and descend")
        self._append_dwell(frames, grasp_position, grasp_rotation, True, "Close gripper", 12)
        self._append_motion(frames, grasp_position, grasp_rotation, preplace, grasp_rotation, True, "Lift and transfer")
        self._append_motion(frames, preplace, grasp_rotation, place_position, grasp_rotation, True, "Lower into plate")
        self._append_dwell(frames, place_position, grasp_rotation, False, "Release block", 12)
        self._append_motion(frames, place_position, grasp_rotation, preplace, grasp_rotation, False, "Retreat")
        return frames

    @staticmethod
    def _downward_grasp_rotation(
        block_rotation: np.ndarray,
        block_half_size: np.ndarray,
        current_rotation: np.ndarray,
    ) -> np.ndarray:
        # The Panda fingers close along local Y.  Choose the narrower horizontal
        # block axis; for the square blue block, choose the axis requiring the
        # least wrist rotation from the current orientation.
        candidates = (block_rotation[:, 0].copy(), block_rotation[:, 1].copy())
        if abs(block_half_size[0] - block_half_size[1]) < 1e-6:
            axis_index = int(abs(candidates[1] @ current_rotation[:, 1]) > abs(candidates[0] @ current_rotation[:, 1]))
        else:
            axis_index = int(block_half_size[1] < block_half_size[0])
        closing_axis = candidates[axis_index]
        closing_axis[2] = 0.0
        closing_axis /= max(np.linalg.norm(closing_axis), 1e-12)
        if closing_axis @ current_rotation[:, 1] < 0.0:
            closing_axis *= -1.0
        tool_z = np.array((0.0, 0.0, -1.0))
        tool_x = np.cross(closing_axis, tool_z)
        tool_x /= max(np.linalg.norm(tool_x), 1e-12)
        return np.column_stack((tool_x, closing_axis, tool_z))

    def _append_motion(
        self,
        frames: list[TaskFrame],
        start_position: np.ndarray,
        start_rotation: np.ndarray,
        goal_position: np.ndarray,
        goal_rotation: np.ndarray,
        gripper_closed: bool,
        phase: str,
    ) -> None:
        distance = float(np.linalg.norm(goal_position - start_position))
        relative_vector = rotation_vector(start_rotation.T @ goal_rotation)
        angle = float(np.linalg.norm(relative_vector))
        duration = max(distance / self._LINEAR_SPEED, angle / self._ANGULAR_SPEED, 0.1)
        steps = max(1, int(math.ceil(duration * 10.0)))
        for step in range(1, steps + 1):
            fraction = step / steps
            position = (1.0 - fraction) * start_position + fraction * goal_position
            if angle > 1e-9:
                rotation = start_rotation @ axis_angle_matrix(relative_vector / angle, fraction * angle)
            else:
                rotation = start_rotation.copy()
            frames.append(TaskFrame(position.copy(), rotation.copy(), gripper_closed, phase))

    @staticmethod
    def _append_dwell(
        frames: list[TaskFrame],
        position: np.ndarray,
        rotation: np.ndarray,
        gripper_closed: bool,
        phase: str,
        ticks: int,
    ) -> None:
        frames.extend(TaskFrame(position.copy(), rotation.copy(), gripper_closed, phase) for _ in range(ticks))
