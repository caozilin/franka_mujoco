from __future__ import annotations

from dataclasses import dataclass, replace
import time

import mujoco
import numpy as np

from ..dls import TargetPose
from ...simulation.robot import RobotHandles

from .kinematics import PandaKinematics
from .objective import (
    MotionState,
    ObjectiveSettings,
    make_controller_objective,
)
from .solver import PANOCSolver
from .types import (
    AxisTask,
    OptimizerSettings,
    TaskKind,
    resolve_axis_tasks,
    validate_axis_task,
)


@dataclass(frozen=True)
class RangedIKDiagnostics:
    # The first three fields deliberately match the live teleop diagnostic.
    sigma_min: float | None
    manipulability: float | None
    nullspace_speed: float
    cost: float
    iterations: int
    gradient_norm: float
    elapsed_ms: float
    task_costs: dict[str, float]
    task_penalties: dict[str, float]
    # ``dls`` means the objective was sampled for visualisation, not minimized.
    controller_mode: str = "ranged"
    converged: bool | None = None
    release_loss_multiplier: float = 0.05


class RangedIK:
    """PANOC backend for the shared objective with hard joint bounds."""

    def __init__(
        self,
        model: mujoco.MjModel,
        handles: RobotHandles,
        settings: OptimizerSettings = OptimizerSettings(),
        objective_settings: ObjectiveSettings | None = None,
        *,
        use_measured_history: bool = False,
    ) -> None:
        self.handles = handles
        self.kinematics = PandaKinematics(model, handles)
        self.solver = PANOCSolver(settings)
        self.objective_settings = objective_settings or ObjectiveSettings()
        self.use_measured_history = use_measured_history
        self._xopt: np.ndarray | None = None
        self._previous_state: np.ndarray | None = None
        self._previous_state2: np.ndarray | None = None
        self._axis_tasks: list[AxisTask | None] = [None] * 6

    def set_objective_weights(self, weights: np.ndarray) -> None:
        """Set the shared objective weights from the UI."""
        weights = np.clip(np.asarray(weights, dtype=float), 0.0, 1000.0)
        if weights.shape not in ((8,), (9,)):
            raise ValueError("Expected eight or nine objective weights.")
        release_loss_weight = (
            self.objective_settings.release_loss_weight
            if weights.size == 8 else weights[8]
        )
        self.objective_settings = replace(
            self.objective_settings,
            position_weight=weights[0], rotation_weight=weights[1],
            velocity_weight=weights[2], acceleration_weight=weights[3], jerk_weight=weights[4],
            joint_limit_weight=weights[5], manipulability_weight=weights[6], self_collision_weight=weights[7],
            release_loss_weight=release_loss_weight,
        )

    def set_release_loss_schedule(
        self, offset: float, gain: float, power: float,
    ) -> None:
        """Set the intent/activity release multiplier schedule."""
        values = np.asarray((offset, gain, power), dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError("Release-loss parameters must be finite and non-negative.")
        if power <= 0.0:
            raise ValueError("Release-loss power must be positive.")
        self.objective_settings = replace(
            self.objective_settings,
            release_loss_offset=float(offset),
            release_loss_gain=float(gain),
            release_loss_power=float(power),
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
        validate_axis_task(axis, task)
        self._axis_tasks[axis] = task

    def _resolve_axis_tasks(self, active_dofs: np.ndarray) -> tuple[AxisTask, ...]:
        return resolve_axis_tasks(self._axis_tasks, active_dofs)

    def evaluate_objective(
        self, q: np.ndarray, target: TargetPose, active_dofs: np.ndarray,
        previous_q: np.ndarray | None = None, previous_q2: np.ndarray | None = None,
        nullspace_speed: float = 0.0, tolerance_rotation: np.ndarray | None = None,
    ) -> RangedIKDiagnostics:
        """Evaluate all RangedIK terms once, without invoking PANOC.

        Traditional DLS uses this only for a comparable live loss chart: the
        weights do not participate in its Cartesian or null-space command.
        """
        started = time.perf_counter()
        q = np.asarray(q, dtype=float).copy()
        previous_q = q.copy() if previous_q is None else np.asarray(previous_q, dtype=float)
        previous_q2 = previous_q.copy() if previous_q2 is None else np.asarray(previous_q2, dtype=float)
        axis_tasks = self._resolve_axis_tasks(active_dofs)
        chart_rotation = (
            tolerance_rotation
            if any(
                task.kind is not TaskKind.SPECIFIC
                or task.absolute_rotation_reference is not None
                for task in axis_tasks[3:]
            )
            else None
        )
        objective = make_controller_objective(
            self.kinematics, target, active_dofs,
            MotionState(q, previous_q, previous_q2), self.objective_settings,
            axis_tasks, chart_rotation,
        )
        cost, task_costs = objective.evaluate(q, include_breakdown=True)
        state = self.kinematics.evaluate(q)
        singular_values = np.linalg.svd(state.jacobian, compute_uv=False)
        return RangedIKDiagnostics(
            float(singular_values[-1]), state.manipulability, float(nullspace_speed),
            float(cost), 0, 0.0, (time.perf_counter() - started) * 1000.0,
            task_costs, objective.penalty_breakdown(task_costs), "dls",
            None, objective.release_loss_multiplier,
        )

    def solve(self, data: mujoco.MjData, target: TargetPose, active_dofs: np.ndarray, tolerance_rotation: np.ndarray | None = None) -> tuple[np.ndarray, RangedIKDiagnostics]:
        # The live controller is open-loop after initialization: measured q is
        # read only for the first seed. The optional measured-history mode is
        # retained solely for explicit comparison experiments.
        if self._xopt is None or self.use_measured_history:
            xopt = data.qpos[self.handles.qpos_ids].copy()
        else:
            xopt = self._xopt
        previous_state = xopt.copy() if self._previous_state is None else self._previous_state
        previous_state2 = previous_state.copy() if self._previous_state2 is None else self._previous_state2
        motion = MotionState(xopt, previous_state, previous_state2)
        # Equation (4): the reference PANOC backend projects only to the
        # robot's hard joint rectangle.
        lower = self.handles.joint_lower
        upper = self.handles.joint_upper
        axis_tasks = self._resolve_axis_tasks(active_dofs)
        chart_rotation = (
            tolerance_rotation
            if any(
                task.kind is not TaskKind.SPECIFIC
                or task.absolute_rotation_reference is not None
                for task in axis_tasks[3:]
            )
            else None
        )
        objective = make_controller_objective(
            self.kinematics, target, active_dofs, motion, self.objective_settings,
            axis_tasks, chart_rotation,
        )
        # The reference RangedIK pipeline warm-starts each per-instant solve
        # from the previous optimisation result; it does not inject DLS.
        seed = np.clip(xopt, lower, upper)
        result = self.solver.solve(objective, seed, lower, upper)
        self._previous_state2 = previous_state.copy()
        self._previous_state = xopt.copy()
        self._xopt = result.q.copy()
        state = self.kinematics.evaluate(result.q)
        singular_values = np.linalg.svd(state.jacobian, compute_uv=False)
        diagnostics = RangedIKDiagnostics(
            float(singular_values[-1]),
            state.manipulability,
            0.0,
            result.cost,
            result.iterations,
            result.gradient_norm,
            result.elapsed_ms,
            result.task_costs,
            objective.penalty_breakdown(result.task_costs),
            "ranged",
            result.converged,
            objective.release_loss_multiplier,
        )
        return result.q, diagnostics

    def solve_specific_counterfactual(
        self,
        data: mujoco.MjData,
        target: TargetPose,
        active_dofs: np.ndarray,
        tolerance_rotation: np.ndarray | None = None,
    ) -> tuple[np.ndarray, RangedIKDiagnostics]:
        """Solve an all-Specific rotational reference without advancing state.

        The live Ranged solve that follows starts from the exact same PANOC
        warm start and motion history.  The resulting FK difference therefore
        isolates the instantaneous effect of releasing rotational tolerance.
        """
        saved_xopt = None if self._xopt is None else self._xopt.copy()
        saved_previous = (
            None if self._previous_state is None
            else self._previous_state.copy()
        )
        saved_previous2 = (
            None if self._previous_state2 is None
            else self._previous_state2.copy()
        )
        saved_tasks = self._axis_tasks.copy()
        try:
            for axis in range(3, 6):
                self._axis_tasks[axis] = AxisTask(
                    TaskKind.SPECIFIC, goal=0.0,
                )
            return self.solve(
                data, target, active_dofs, tolerance_rotation,
            )
        finally:
            self._xopt = saved_xopt
            self._previous_state = saved_previous
            self._previous_state2 = saved_previous2
            self._axis_tasks = saved_tasks
