from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from teleop.ik import TargetPose
from teleop.model import RobotHandles

from .kinematics import PandaKinematics
from .objective import MotionState, ObjectiveSettings, RangedObjective
from .solver import PANOCSolver
from .types import AxisTask, OptimizerSettings, TaskKind


@dataclass(frozen=True)
class RangedIKDiagnostics:
    # The first three fields deliberately match teleop.ui's old IK diagnostic.
    sigma_min: float | None
    manipulability: float | None
    nullspace_speed: float
    cost: float
    iterations: int
    gradient_norm: float
    elapsed_ms: float
    task_costs: dict[str, float]
    task_penalties: dict[str, float]


class RangedIK:
    """Per-instant RangedIK controller with hard position and rate bounds."""

    def __init__(self, model: mujoco.MjModel, handles: RobotHandles, settings: OptimizerSettings = OptimizerSettings(), objective_settings: ObjectiveSettings | None = None) -> None:
        self.handles = handles
        self.kinematics = PandaKinematics(model, handles)
        self.solver = PANOCSolver(settings)
        self._base_objective_settings = objective_settings or ObjectiveSettings()
        self.objective_settings = self._base_objective_settings
        self._xopt: np.ndarray | None = None
        self._previous_state: np.ndarray | None = None
        self._previous_state2: np.ndarray | None = None
        self._axis_tasks: list[AxisTask | None] = [None] * 6

    def set_group_weight_scales(self, scales: np.ndarray) -> None:
        """Apply UI group multipliers while preserving source weight ratios."""
        scales = np.clip(np.asarray(scales, dtype=float), 0.0, 1000.0)
        if scales.shape != (5,):
            raise ValueError("Expected five objective group scales.")
        base = self._base_objective_settings
        self.objective_settings = replace(
            base,
            position_weight=base.position_weight * scales[0],
            rotation_weight=base.rotation_weight * scales[0],
            velocity_weight=base.velocity_weight * scales[1],
            acceleration_weight=base.acceleration_weight * scales[1],
            jerk_weight=base.jerk_weight * scales[1],
            joint_limit_weight=base.joint_limit_weight * scales[2],
            manipulability_weight=base.manipulability_weight * scales[3],
            self_collision_weight=base.self_collision_weight * scales[4],
        )

    def reset(self) -> None:
        self._xopt = None
        self._previous_state = None
        self._previous_state2 = None

    def set_axis_task(self, axis: int, task: AxisTask | None) -> None:
        """Override one Cartesian axis task; ``None`` restores UI semantics.

        For example, ``AxisTask(TaskKind.RANGE, lower=-0.02, upper=0.02)``
        allows a 2 cm error tolerance, while a preferred range additionally
        attracts the error towards its ``goal``.
        """
        if not 0 <= axis < 6:
            raise IndexError("Cartesian axis must be in [0, 5].")
        if task is not None and task.kind not in (TaskKind.FREE, TaskKind.SPECIFIC) and task.lower >= task.upper:
            raise ValueError("Range task requires lower < upper.")
        self._axis_tasks[axis] = task

    def _resolve_axis_tasks(self, active_dofs: np.ndarray) -> tuple[AxisTask, ...]:
        return tuple(task if task is not None else AxisTask(TaskKind.SPECIFIC if active else TaskKind.FREE) for task, active in zip(self._axis_tasks, active_dofs, strict=True))

    def solve(self, data: mujoco.MjData, target: TargetPose, active_dofs: np.ndarray) -> tuple[np.ndarray, RangedIKDiagnostics]:
        q = data.qpos[self.handles.qpos_ids].copy()
        xopt = q.copy() if self._xopt is None else self._xopt
        previous_state = xopt.copy() if self._previous_state is None else self._previous_state
        previous_state2 = previous_state.copy() if self._previous_state2 is None else self._previous_state2
        motion = MotionState(xopt, previous_state, previous_state2)
        # Equation (4): the reference PANOC backend projects only to the
        # robot's hard joint rectangle.
        lower = self.handles.joint_lower
        upper = self.handles.joint_upper
        axis_tasks = self._resolve_axis_tasks(active_dofs)
        objective = RangedObjective(self.kinematics, target, active_dofs, motion, self.objective_settings, axis_tasks)
        # The reference RangedIK pipeline warm-starts each per-instant solve
        # from the previous optimisation result; it does not inject DLS.
        seed = np.clip(xopt, lower, upper)
        result = self.solver.solve(objective, seed, lower, upper)
        self._previous_state2 = previous_state.copy()
        self._previous_state = xopt.copy()
        self._xopt = result.q.copy()
        state = self.kinematics.evaluate(result.q)
        singular_values = np.linalg.svd(state.jacobian, compute_uv=False)
        diagnostics = RangedIKDiagnostics(float(singular_values[-1]), state.manipulability, 0.0, result.cost, result.iterations, result.gradient_norm, result.elapsed_ms, result.task_costs, objective.penalty_breakdown(result.task_costs))
        return result.q, diagnostics
