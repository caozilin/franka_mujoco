from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from ..dls import TargetPose
from ..ranged_ik.kinematics import RobotKinematics
from ..ranged_ik.objective import MotionState, ObjectiveSettings, RangedObjective
from ..ranged_ik.types import AxisTask, TaskKind
from ...simulation.robot import RobotHandles

from .solver import ConstraintValues, FullSpaceSQPSolver
from .types import SQPSettings


@dataclass(frozen=True)
class ConstrainedSQPDiagnostics:
    sigma_min: float
    manipulability: float | None
    nullspace_speed: float
    cost: float
    iterations: int
    qp_iterations: int
    optimality: float
    elapsed_ms: float
    task_costs: dict[str, float]
    task_penalties: dict[str, float]
    feasible: bool
    converged: bool
    position_residual: float
    strict_rotation_residual: float
    tolerance_violation: float
    status: str
    controller_mode: str = "sqp"


class ConstrainedSQPIK:
    """Single-step full-space SQP with hard Cartesian task constraints.

    Position and every Specific rotational axis are nonlinear equalities.
    Ranged rotational axes remain in the existing RangedIK objective but also
    receive hard interval constraints. Joint limits are QP inequalities.
    """

    _RANGED_KINDS = {
        TaskKind.RANGE,
        TaskKind.PREFERRED_RANGE,
        TaskKind.FLAT_RANGE,
    }

    def __init__(
        self,
        model: mujoco.MjModel,
        handles: RobotHandles,
        settings: SQPSettings = SQPSettings(),
        objective_settings: ObjectiveSettings | None = None,
    ) -> None:
        self.handles = handles
        self.kinematics = RobotKinematics(model, handles)
        self.solver = FullSpaceSQPSolver(settings)
        self.objective_settings = (
            objective_settings or ObjectiveSettings.reference_defaults()
        )
        self._axis_tasks: list[AxisTask | None] = [None] * 6
        self._xopt: np.ndarray | None = None
        self._previous_state: np.ndarray | None = None
        self._previous_state2: np.ndarray | None = None

    def reset(self) -> None:
        self._xopt = None
        self._previous_state = None
        self._previous_state2 = None
        self.solver.reset()

    def set_objective_weights(self, weights: np.ndarray) -> None:
        weights = np.clip(np.asarray(weights, dtype=float), 0.0, 1000.0)
        if weights.shape != (8,):
            raise ValueError("Expected eight objective weights.")
        updated = replace(
            self.objective_settings,
            position_weight=weights[0],
            rotation_weight=weights[1],
            velocity_weight=weights[2],
            acceleration_weight=weights[3],
            jerk_weight=weights[4],
            joint_limit_weight=weights[5],
            manipulability_weight=weights[6],
            self_collision_weight=weights[7],
        )
        if updated != self.objective_settings:
            self.objective_settings = updated
            self.solver.reset()

    def set_axis_task(self, axis: int, task: AxisTask | None) -> None:
        if not 0 <= axis < 6:
            raise IndexError("Cartesian axis must be in [0, 5].")
        if (
            task is not None
            and task.kind not in (TaskKind.FREE, TaskKind.SPECIFIC)
            and task.lower >= task.upper
        ):
            raise ValueError("Range task requires lower < upper.")
        if (
            task is not None
            and (
                not np.isfinite(task.preference_weight)
                or task.preference_weight < 0.0
            )
        ):
            raise ValueError(
                "Task preference weight must be finite and non-negative.",
            )
        self._axis_tasks[axis] = task

    def _resolve_axis_tasks(
        self, active_dofs: np.ndarray,
    ) -> tuple[AxisTask, ...]:
        return tuple(
            task
            if task is not None
            else AxisTask(
                TaskKind.SPECIFIC if active else TaskKind.FREE,
            )
            for task, active in zip(
                self._axis_tasks, active_dofs, strict=True,
            )
        )

    @staticmethod
    def _objective_tasks(
        tasks: tuple[AxisTask, ...],
    ) -> tuple[AxisTask, ...]:
        # Hard task rows must not also participate as weighted losses.
        result = [AxisTask(TaskKind.FREE) for _ in range(6)]
        for index in range(3, 6):
            if tasks[index].kind in ConstrainedSQPIK._RANGED_KINDS:
                result[index] = tasks[index]
        return tuple(result)

    def _constraint_values(
        self,
        q: np.ndarray,
        target: TargetPose,
        tasks: tuple[AxisTask, ...],
        tolerance_rotation: np.ndarray | None,
    ) -> ConstraintValues:
        return self._constraint_values_and_jacobian(
            q, target, tasks, tolerance_rotation,
        )[0]

    def _constraint_values_and_jacobian(
        self,
        q: np.ndarray,
        target: TargetPose,
        tasks: tuple[AxisTask, ...],
        tolerance_rotation: np.ndarray | None,
    ) -> tuple[ConstraintValues, tuple[np.ndarray, np.ndarray]]:
        state = self.kinematics.evaluate(
            q,
            include_manipulability=False,
            include_link_points=False,
        )
        error = self.kinematics.pose_error(
            state,
            target.position,
            target.rotation,
            tolerance_rotation,
        )
        pose_jacobian = self.kinematics.pose_error_jacobian(
            state, target.rotation, tolerance_rotation,
        )
        equality_values: list[float] = list(error[:3])
        equality_rows: list[np.ndarray] = [
            pose_jacobian[index] for index in range(3)
        ]
        strict_rotation_values: list[float] = []
        inequality_values: list[float] = []
        inequality_rows: list[np.ndarray] = []
        for index in range(3, 6):
            task = tasks[index]
            value = float(error[index])
            if task.kind is TaskKind.SPECIFIC:
                residual = value - task.goal
                equality_values.append(residual)
                equality_rows.append(pose_jacobian[index])
                strict_rotation_values.append(residual)
            elif task.kind in self._RANGED_KINDS:
                if np.isfinite(task.lower):
                    inequality_values.append(value - task.lower)
                    inequality_rows.append(pose_jacobian[index])
                if np.isfinite(task.upper):
                    inequality_values.append(task.upper - value)
                    inequality_rows.append(-pose_jacobian[index])

        equality = np.asarray(equality_values, dtype=float)
        inequality = np.asarray(inequality_values, dtype=float)
        values = ConstraintValues(
            equality=equality,
            inequality=inequality,
            position_residual=float(np.max(np.abs(error[:3]))),
            rotation_residual=(
                float(np.max(np.abs(strict_rotation_values)))
                if strict_rotation_values
                else 0.0
            ),
            inequality_violation=(
                float(np.max(np.maximum(-inequality, 0.0)))
                if inequality.size
                else 0.0
            ),
        )
        return values, (
            np.asarray(equality_rows, dtype=float).reshape(-1, q.size),
            np.asarray(inequality_rows, dtype=float).reshape(-1, q.size),
        )

    def solve(
        self,
        data: mujoco.MjData,
        target: TargetPose,
        active_dofs: np.ndarray,
        tolerance_rotation: np.ndarray | None = None,
    ) -> tuple[np.ndarray, ConstrainedSQPDiagnostics]:
        measured_q = data.qpos[self.handles.qpos_ids].copy()
        seed = measured_q if self._xopt is None else self._xopt.copy()
        previous = seed if self._previous_state is None else self._previous_state
        previous2 = previous if self._previous_state2 is None else self._previous_state2
        tasks = self._resolve_axis_tasks(np.asarray(active_dofs, dtype=bool))
        objective = RangedObjective(
            self.kinematics,
            target,
            active_dofs,
            MotionState(seed, previous, previous2),
            self.objective_settings,
            self._objective_tasks(tasks),
            tolerance_rotation,
        )

        constraint_cache: dict[
            bytes,
            tuple[ConstraintValues, tuple[np.ndarray, np.ndarray]],
        ] = {}

        def constraint_evaluation(
            q: np.ndarray,
        ) -> tuple[ConstraintValues, tuple[np.ndarray, np.ndarray]]:
            key = np.ascontiguousarray(q).tobytes()
            cached = constraint_cache.get(key)
            if cached is None:
                cached = self._constraint_values_and_jacobian(
                    q, target, tasks, tolerance_rotation,
                )
                constraint_cache[key] = cached
            return cached

        result = self.solver.solve(
            objective.evaluate,
            lambda q: constraint_evaluation(q)[0],
            seed,
            self.handles.joint_lower,
            self.handles.joint_upper,
            lambda q, _values: constraint_evaluation(q)[1],
            lambda q: objective.gradient(
                q,
                self.solver.settings.derivative_epsilon,
                self.handles.joint_lower,
                self.handles.joint_upper,
                self.solver.settings.expensive_gradient_refresh_rad,
            ),
        )
        # Hard means hard: never send an infeasible new waypoint. Preserve the
        # previous command and do not advance optimizer history on failure.
        command = result.q if result.feasible else seed
        if result.feasible:
            self._previous_state2 = previous.copy()
            self._previous_state = seed.copy()
            self._xopt = result.q.copy()

        command_constraints = (
            result.constraints
            if result.feasible
            else self._constraint_values(
                command, target, tasks, tolerance_rotation,
            )
        )
        command_state = self.kinematics.evaluate(
            command,
            include_manipulability=True,
            include_link_points=False,
        )
        singular_values = np.linalg.svd(
            command_state.jacobian, compute_uv=False,
        )
        if result.feasible:
            command_cost = result.cost
            command_parts = result.task_costs
        else:
            command_cost, command_parts = objective.evaluate(
                command, include_breakdown=True,
            )
        diagnostics = ConstrainedSQPDiagnostics(
            sigma_min=float(singular_values[-1]),
            manipulability=command_state.manipulability,
            nullspace_speed=0.0,
            cost=float(command_cost),
            iterations=result.iterations,
            qp_iterations=result.qp_iterations,
            optimality=result.optimality,
            elapsed_ms=result.elapsed_ms,
            task_costs=command_parts,
            task_penalties=objective.penalty_breakdown(command_parts),
            feasible=result.feasible,
            converged=result.converged,
            position_residual=command_constraints.position_residual,
            strict_rotation_residual=command_constraints.rotation_residual,
            tolerance_violation=command_constraints.inequality_violation,
            status=result.status,
        )
        return command, diagnostics
