from __future__ import annotations

# TEMPORARILY DEPRECATED: historical experiment implementation only.  The
# constructor intentionally raises before creating a usable controller.

import time
from typing import Sequence

import mujoco
import numpy as np

from ..constrained_sqp.solver import ConstraintValues, FullSpaceSQPSolver
from ..dls import TargetPose
from ..ranged_ik.kinematics import RobotKinematics
from ..ranged_ik.objective import ObjectiveSettings
from ..ranged_ik.types import AxisTask, TaskKind, resolve_axis_tasks, validate_axis_task
from ...simulation.robot import RobotHandles
from .objective import BlockObjective
from .types import BlockSQPDiagnostics, BlockSQPSettings


class BlockSQPIK:
    """TEMPORARILY DEPRECATED and unavailable whole-stage SQP prototype.

    Block SQP is intentionally disabled and unmaintained. The source remains
    only to preserve old experiment provenance; do not use it in new code.
    """

    MAINTAINED = False

    _RANGED_KINDS = {
        TaskKind.RANGE,
        TaskKind.PREFERRED_RANGE,
        TaskKind.FLAT_RANGE,
    }

    def __init__(
        self,
        model: mujoco.MjModel,
        handles: RobotHandles,
        settings: BlockSQPSettings,
        objective_settings: ObjectiveSettings | None = None,
    ) -> None:
        raise RuntimeError(
            "Block SQP is temporarily unavailable; it is TEMPORARILY "
            "DEPRECATED and not maintained. "
            "Use ConstrainedSQPIK for supported single-step SQP."
        )
        self.handles = handles
        self.settings = settings
        self.kinematics = RobotKinematics(model, handles)
        self.solver = FullSpaceSQPSolver(settings.sqp)
        self.objective_settings = (
            objective_settings or ObjectiveSettings.reference_defaults()
        )
        self._axis_tasks: list[AxisTask | None] = [None] * 6

    def reset(self) -> None:
        self.solver.reset()

    def set_axis_task(self, axis: int, task: AxisTask | None) -> None:
        validate_axis_task(axis, task)
        self._axis_tasks[axis] = task

    def _tasks(self, active_dofs: np.ndarray) -> tuple[AxisTask, ...]:
        return resolve_axis_tasks(
            self._axis_tasks,
            np.asarray(active_dofs, dtype=bool),
        )

    @classmethod
    def _objective_tasks(
        cls,
        tasks: tuple[AxisTask, ...],
    ) -> tuple[AxisTask, ...]:
        """Hard Cartesian rows cannot be traded against secondary losses."""
        return tuple(
            task
            if index >= 3 and task.kind in cls._RANGED_KINDS
            else AxisTask(TaskKind.FREE)
            for index, task in enumerate(tasks)
        )

    def _constraints(
        self,
        flat: np.ndarray,
        targets: tuple[TargetPose, ...],
        tasks: tuple[tuple[AxisTask, ...], ...],
        frames: tuple[np.ndarray | None, ...],
        *,
        jacobian: bool,
    ) -> tuple[
        ConstraintValues,
        tuple[np.ndarray, np.ndarray] | None,
    ]:
        dof = self.handles.spec.arm_dof
        blocks = np.asarray(flat, dtype=float).reshape(len(targets), dof)
        equality_values: list[float] = []
        equality_rows: list[np.ndarray] = []
        inequality_values: list[float] = []
        inequality_rows: list[np.ndarray] = []
        position_residual = 0.0
        rotation_residual = 0.0

        for knot, (q, target, knot_tasks, frame) in enumerate(
            zip(blocks, targets, tasks, frames, strict=True),
        ):
            state = self.kinematics.evaluate(
                q,
                include_manipulability=False,
                include_link_points=False,
            )
            error = self.kinematics.pose_error(
                state, target.position, target.rotation, frame,
            )
            pose_jacobian = (
                self.kinematics.pose_error_jacobian(
                    state, target.rotation, frame,
                )
                if jacobian else None
            )
            position_residual = max(
                position_residual,
                float(np.max(np.abs(error[:3]))),
            )
            for axis in range(3):
                equality_values.append(float(error[axis]))
                if pose_jacobian is not None:
                    row = np.zeros(flat.size)
                    row[knot * dof:(knot + 1) * dof] = pose_jacobian[axis]
                    equality_rows.append(row)

            for axis in range(3, 6):
                task = knot_tasks[axis]
                value = float(error[axis])
                if task.kind is TaskKind.SPECIFIC:
                    residual = value - task.goal
                    equality_values.append(residual)
                    rotation_residual = max(rotation_residual, abs(residual))
                    if pose_jacobian is not None:
                        row = np.zeros(flat.size)
                        row[knot * dof:(knot + 1) * dof] = pose_jacobian[axis]
                        equality_rows.append(row)
                elif task.kind in self._RANGED_KINDS:
                    if np.isfinite(task.lower):
                        inequality_values.append(value - task.lower)
                        if pose_jacobian is not None:
                            row = np.zeros(flat.size)
                            row[knot * dof:(knot + 1) * dof] = pose_jacobian[axis]
                            inequality_rows.append(row)
                    if np.isfinite(task.upper):
                        inequality_values.append(task.upper - value)
                        if pose_jacobian is not None:
                            row = np.zeros(flat.size)
                            row[knot * dof:(knot + 1) * dof] = -pose_jacobian[axis]
                            inequality_rows.append(row)

        inequality = np.asarray(inequality_values, dtype=float)
        values = ConstraintValues(
            equality=np.asarray(equality_values, dtype=float),
            inequality=inequality,
            position_residual=position_residual,
            rotation_residual=rotation_residual,
            inequality_violation=(
                float(np.max(np.maximum(-inequality, 0.0)))
                if inequality.size else 0.0
            ),
        )
        if not jacobian:
            return values, None
        return values, (
            np.asarray(equality_rows, dtype=float).reshape(-1, flat.size),
            np.asarray(inequality_rows, dtype=float).reshape(-1, flat.size),
        )

    def solve_epoch(
        self,
        data: mujoco.MjData,
        targets: Sequence[TargetPose],
        active_dofs: Sequence[np.ndarray],
        tolerance_frames: Sequence[np.ndarray | None],
        initial_plan: np.ndarray,
        *,
        previous_q: np.ndarray | None = None,
        previous_q2: np.ndarray | None = None,
        axis_tasks: Sequence[Sequence[AxisTask]] | None = None,
    ) -> tuple[np.ndarray, BlockSQPDiagnostics]:
        """Run one configured Block-SQP epoch from an explicit feasible plan."""
        horizon = len(targets)
        if horizon != self.settings.horizon:
            raise ValueError(
                f"Expected horizon {self.settings.horizon}, got {horizon}",
            )
        if len(active_dofs) != horizon or len(tolerance_frames) != horizon:
            raise ValueError("Every BlockSQP target needs tasks and a frame")
        target_tuple = tuple(targets)
        active_tuple = tuple(
            np.asarray(value, dtype=bool).copy() for value in active_dofs
        )
        if any(value.shape != (6,) for value in active_tuple):
            raise ValueError("BlockSQP active DOFs must have shape (6,)")
        frame_tuple = tuple(
            None if value is None else np.asarray(value, dtype=float).copy()
            for value in tolerance_frames
        )
        dof = self.handles.spec.arm_dof
        plan = np.asarray(initial_plan, dtype=float)
        expected_shape = (horizon, dof)
        if plan.shape != expected_shape or not np.all(np.isfinite(plan)):
            raise ValueError(f"initial_plan must be a finite array of shape {expected_shape}")

        entry_q = data.qpos[self.handles.qpos_ids].copy()
        history1 = entry_q if previous_q is None else np.asarray(previous_q, dtype=float)
        history2 = history1 if previous_q2 is None else np.asarray(previous_q2, dtype=float)
        if axis_tasks is None:
            tasks = tuple(self._tasks(active) for active in active_tuple)
        else:
            if len(axis_tasks) != horizon:
                raise ValueError("Every BlockSQP target needs six axis tasks")
            tasks = tuple(tuple(value) for value in axis_tasks)
            if any(len(value) != 6 for value in tasks):
                raise ValueError("Every BlockSQP knot needs six axis tasks")
            for knot_tasks in tasks:
                for axis, task in enumerate(knot_tasks):
                    validate_axis_task(axis, task)
        objective_tasks = tuple(self._objective_tasks(value) for value in tasks)
        lower = np.tile(self.handles.joint_lower, horizon)
        upper = np.tile(self.handles.joint_upper, horizon)
        seed = np.clip(plan.reshape(-1), lower, upper)
        objective = BlockObjective(
            self.kinematics,
            target_tuple,
            objective_tasks,
            frame_tuple,
            entry_q,
            history1,
            history2,
            self.objective_settings,
            self.handles.joint_lower,
            self.handles.joint_upper,
            self.solver.settings.derivative_epsilon,
            self.solver.settings.expensive_gradient_refresh_rad,
        )
        seed_cost, seed_parts = objective.evaluate(seed, include_breakdown=True)
        cache: dict[
            bytes,
            tuple[ConstraintValues, tuple[np.ndarray, np.ndarray] | None],
        ] = {}

        def evaluate_constraints(value: np.ndarray):
            key = np.ascontiguousarray(value).tobytes()
            if key not in cache:
                cache[key] = self._constraints(
                    value,
                    target_tuple,
                    tasks,
                    frame_tuple,
                    jacobian=True,
                )
            return cache[key]

        started = time.perf_counter()
        result = self.solver.solve(
            objective.evaluate,
            lambda value: evaluate_constraints(value)[0],
            seed,
            lower,
            upper,
            lambda value, _evaluated: evaluate_constraints(value)[1],
            objective.gradient,
            # A direct whole-stage initializer need not already satisfy every
            # Cartesian equality.  Phase-I restores feasibility over bounded
            # major iterations; once feasible, the ordinary null-space QP is
            # used automatically.  Feasible warm starts are unaffected.
            elastic_phase_one=True,
            equality_block_size=dof,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        candidate = result.q.reshape(expected_shape)
        diagnostics = BlockSQPDiagnostics(
            cost=float(result.cost),
            seed_cost=float(seed_cost),
            iterations=result.iterations,
            qp_iterations=result.qp_iterations,
            optimality=result.optimality,
            elapsed_ms=elapsed_ms,
            feasible=result.feasible,
            iteration_succeeded=result.status in {
                "converged",
                "major iteration limit",
                "feasible (major iteration limit)",
                "time limit",
                "feasible (time limit)",
            },
            step_succeeded=bool(
                result.feasible
                and result.status in {
                    "converged",
                    "feasible (time limit)",
                    "feasible (major iteration limit)",
                }
            ),
            converged=result.converged,
            position_residual=result.constraints.position_residual,
            strict_rotation_residual=result.constraints.rotation_residual,
            tolerance_violation=result.constraints.inequality_violation,
            status=result.status,
            horizon=horizon,
            task_costs=result.task_costs,
            seed_task_costs=seed_parts,
        )
        return candidate, diagnostics
