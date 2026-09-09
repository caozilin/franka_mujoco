"""Shared low-level preset physics execution primitives."""

from __future__ import annotations

import numpy as np
import mujoco

from ..config import TELEOP_DT
from ..simulation.robot import RobotHandles
from ..control.joint_tracker import JointReferenceTracker
from ..control.constrained_sqp import ConstrainedSQPIK
from ..control.dls import TargetPose
from ..tasks.evaluation.types import TaskEvaluator


def advance_preset_physics_step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: RobotHandles,
    tracker: JointReferenceTracker,
    joint_command: np.ndarray,
    interpolation_start: np.ndarray,
    joint_target: np.ndarray,
    interpolation_elapsed: float,
    gripper_ctrl: float,
    gripper_closed: bool,
    gripper_speed: float,
    physics_dt: float,
    teleop_speed_scale: float,
) -> tuple[np.ndarray, float, float]:
    """Apply one UI-equivalent interpolation/control/physics step."""
    interpolation_elapsed = min(TELEOP_DT, interpolation_elapsed + physics_dt)
    alpha = interpolation_elapsed / TELEOP_DT
    joint_command = (
        (1.0 - alpha) * interpolation_start + alpha * joint_target
    )
    actuator_command, _ = tracker.update(
        joint_command,
        data.qpos[handles.qpos_ids],
        physics_dt,
        data.qvel[handles.dof_ids],
    )
    data.ctrl[handles.actuator_ids] = actuator_command
    data.qfrc_applied[handles.dof_ids] = 0.0
    gripper_goal = (
        handles.spec.gripper_closed_ctrl
        if gripper_closed else handles.spec.gripper_open_ctrl
    )
    max_step = gripper_speed * physics_dt * teleop_speed_scale
    gripper_ctrl += float(np.clip(
        gripper_goal - gripper_ctrl, -max_step, max_step,
    ))
    data.ctrl[handles.gripper_id] = gripper_ctrl
    mujoco.mj_step(model, data)
    return joint_command, gripper_ctrl, interpolation_elapsed


def solve_preset_target(
    controller: ConstrainedSQPIK,
    data: mujoco.MjData,
    target: TargetPose,
    active_dofs: np.ndarray,
    tolerance_frame: np.ndarray | None = None,
    rotation_release_step=None,
):
    """Single target solve entry shared by UI and offline preset execution."""
    return controller.solve(
        data, target, active_dofs, tolerance_frame,
        rotation_release_step=rotation_release_step,
    )


def observe_preset_physics(
    evaluator: TaskEvaluator | None,
    data: mujoco.MjData,
    frame_index: int,
) -> bool:
    """Run the shared per-physics-step evaluator hook."""
    if evaluator is None:
        return False
    evaluator.observe_contacts(data, frame_index, float(data.time))
    return bool(evaluator.should_abort)


def observe_preset_frame(
    evaluator: TaskEvaluator | None,
    data: mujoco.MjData,
    gripper_closed: bool,
    frame_index: int,
) -> bool:
    """Run the shared controller-frame evaluator hook."""
    if evaluator is None:
        return False
    evaluator.observe_frame(
        data, gripper_closed, frame_index, float(data.time),
    )
    return bool(evaluator.should_abort)
