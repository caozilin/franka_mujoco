from __future__ import annotations

from dataclasses import replace
import time
from typing import Sequence

import mujoco
import numpy as np

from ..constrained_sqp.solver import ConstraintValues, FullSpaceSQPSolver
from ..constrained_sqp.controller import RotationReleaseStep, rotation_release_error_and_jacobian
from ..dls import TargetPose
from ..ranged_ik.kinematics import RobotKinematics
from ..ranged_ik.objective import ObjectiveSettings
from ..ranged_ik.types import AxisTask, TaskKind
from ...simulation.robot import RobotHandles
from .objective import BlockObjective
from .types import BlockSQPDiagnostics, BlockSQPSettings


class BlockSQPIK:
    """Full-space SQP coordinating a configurable block of future actions."""

    _RANGED_KINDS = {
        TaskKind.RANGE,
        TaskKind.PREFERRED_RANGE,
        TaskKind.FLAT_RANGE,
        TaskKind.FREE,
    }

    def __init__(
        self,
        model: mujoco.MjModel,
        handles: RobotHandles,
        settings: BlockSQPSettings = BlockSQPSettings(),
        objective_settings: ObjectiveSettings | None = None,
    ) -> None:
        self.handles = handles
        self.settings = settings
        self.kinematics = RobotKinematics(model, handles)
        self.solver = FullSpaceSQPSolver(settings.sqp)
        self.objective_settings = (
            objective_settings or ObjectiveSettings.reference_defaults()
        )
        self._axis_tasks: list[AxisTask | None] = [None] * 6
        self._previous_q: np.ndarray | None = None
        self._previous_q2: np.ndarray | None = None

    def reset(self) -> None:
        self._previous_q = None
        self._previous_q2 = None
        self.solver.reset()

    def commit_history(self, plan: np.ndarray) -> None:
        """Commit a fully executed plan for offline whole-block rollouts.

        ``solve_block`` keeps realtime receding-horizon history (the measured
        state at solve time).  Offline benchmarks execute every returned knot,
        so they must explicitly stitch the terminal three states instead.
        """
        plan = np.asarray(plan, dtype=float)
        if plan.ndim != 2 or plan.shape[1] != self.handles.spec.arm_dof:
            raise ValueError("plan must have shape (horizon, arm_dof)")
        if len(plan) == 0:
            return
        self._previous_q = plan[-1].copy()
        self._previous_q2 = plan[-2].copy() if len(plan) >= 2 else plan[-1].copy()

    def _failure_description(self, result) -> tuple[str, str]:
        """Translate a low-level SQP failure into an actionable UI message."""
        status = result.status.lower()
        if status == "time limit":
            code = "TIME LIMIT"
            explanation = "chunk solve exhausted its time budget"
        elif status == "major iteration limit":
            code = "ITERATION LIMIT"
            explanation = "SQP stopped before satisfying the hard pose"
        elif status.startswith("qp failed:"):
            qp_status = status.removeprefix("qp failed:").strip()
            if qp_status == "inconsistent active constraints":
                code = "QP CONFLICT"
                explanation = (
                    "linearized hard pose conflicts with joint/trust-region "
                    "bounds; target may be unreachable or the step too large"
                )
            elif qp_status == "active-set iteration limit":
                code = "QP ITERATION LIMIT"
                explanation = "QP active set did not settle within its limit"
            elif qp_status == "dependent violated constraint":
                code = "QP DEPENDENCY"
                explanation = "QP encountered dependent conflicting constraints"
            elif qp_status == "non-finite kkt solution":
                code = "NUMERICAL FAILURE"
                explanation = "QP KKT solve produced a non-finite result"
            else:
                code = "QP FAILURE"
                explanation = result.status
        elif status == "merit line search failed":
            code = "LINE SEARCH"
            explanation = "SQP could not find a constraint-improving step"
        else:
            code = "INFEASIBLE"
            explanation = result.status

        residuals: list[str] = []
        constraints = result.constraints
        if constraints.position_residual > self.solver.settings.position_tolerance:
            residuals.append(
                "position "
                f"{constraints.position_residual:.2e}>"
                f"{self.solver.settings.position_tolerance:.1e} m"
            )
        if constraints.rotation_residual > self.solver.settings.rotation_tolerance:
            residuals.append(
                "strict rotation "
                f"{constraints.rotation_residual:.2e}>"
                f"{self.solver.settings.rotation_tolerance:.1e} rad"
            )
        if constraints.inequality_violation > self.solver.settings.inequality_tolerance:
            residuals.append(
                "inequality "
                f"{constraints.inequality_violation:.2e}>"
                f"{self.solver.settings.inequality_tolerance:.1e}"
            )
        if residuals:
            explanation += "; residual: " + ", ".join(residuals)
        return code, explanation

    def set_objective_weights(self, weights: np.ndarray) -> None:
        weights = np.clip(np.asarray(weights, dtype=float), 0.0, 1000.0)
        if weights.shape not in ((8,), (9,)):
            raise ValueError("Expected eight or nine objective weights.")
        tolerance_weight = (
            self.objective_settings.tolerance_weight
            if weights.size == 8 else weights[8]
        )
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
            tolerance_weight=tolerance_weight,
        )
        if updated != self.objective_settings:
            self.objective_settings = updated
            self.solver.reset()

    def set_axis_task(self, axis: int, task: AxisTask | None) -> None:
        if not 0 <= axis < 6:
            raise IndexError("Cartesian axis must be in [0, 5].")
        self._axis_tasks[axis] = task

    def _tasks(
        self, active_dofs: np.ndarray,
    ) -> tuple[AxisTask, ...]:
        tasks: list[AxisTask] = []
        for index, active in enumerate(active_dofs):
            configured = self._axis_tasks[index]
            if index >= 3 and active:
                task = (
                    configured
                    if (
                        configured is not None
                        and configured.kind is TaskKind.SPECIFIC
                    )
                    else AxisTask(TaskKind.SPECIFIC)
                )
            elif index >= 3:
                task = (
                    configured
                    if (
                        configured is not None
                        and configured.kind in self._RANGED_KINDS
                    )
                    else AxisTask(TaskKind.FREE)
                )
                task = AxisTask(
                    TaskKind.FLAT_RANGE,
                    lower=-np.inf,
                    upper=np.inf,
                    preference_goal=task.preference_goal,
                    preference_weight=task.preference_weight,
                )
            else:
                task = configured or AxisTask(
                    TaskKind.SPECIFIC if active else TaskKind.FREE,
                )
            tasks.append(task)
        return tuple(tasks)

    @staticmethod
    def _objective_tasks(
        tasks: tuple[AxisTask, ...],
    ) -> tuple[AxisTask, ...]:
        return tuple(
            task
            if index >= 3 and task.kind is not TaskKind.SPECIFIC
            else AxisTask(TaskKind.FREE)
            for index, task in enumerate(tasks)
        )

    def _constraints(
        self,
        flat: np.ndarray,
        targets: tuple[TargetPose, ...],
        tasks: tuple[tuple[AxisTask, ...], ...],
        frames: tuple[np.ndarray | None, ...],
        release_steps: tuple[RotationReleaseStep | None, ...],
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
        for knot, (q, target, knot_tasks, frame, release_step) in enumerate(
            zip(blocks, targets, tasks, frames, release_steps, strict=True),
        ):
            state = self.kinematics.evaluate(
                q,
                include_manipulability=False,
                include_link_points=False,
            )
            if release_step is None:
                error = self.kinematics.pose_error(
                    state, target.position, target.rotation, frame,
                )
                pose_jacobian = (
                    self.kinematics.pose_error_jacobian(
                        state, target.rotation, frame,
                    )
                    if jacobian else None
                )
            else:
                error = np.zeros(6, dtype=float)
                error[:3] = state.position - target.position
                error[3:], release_jacobian = rotation_release_error_and_jacobian(
                    self.kinematics, state, release_step,
                )
                pose_jacobian = (
                    np.vstack((state.jacobian[:3], release_jacobian))
                    if jacobian else None
                )
            position_residual = max(
                position_residual, float(np.max(np.abs(error[:3]))),
            )
            for axis in range(3):
                equality_values.append(float(error[axis]))
                if pose_jacobian is not None:
                    row = np.zeros(flat.size)
                    row[knot * dof:(knot + 1) * dof] = pose_jacobian[axis]
                    equality_rows.append(row)
            for axis in range(3, 6):
                task = knot_tasks[axis]
                axis_error = error
                axis_jacobian = pose_jacobian
                if release_step is not None and task.kind is not TaskKind.SPECIFIC:
                    if release_step.state.mask[axis - 3]:
                        value = float(axis_error[axis])
                        direction = int(release_step.state.cycle_correction_direction[axis - 3])
                        current_error = float(release_step.state.cycle_stage_relative_error[axis - 3])
                        if direction < 0:
                            inequality_values.append(current_error - float(axis_error[axis]))
                            if axis_jacobian is not None:
                                row = np.zeros(flat.size)
                                row[knot * dof:(knot + 1) * dof] = -axis_jacobian[axis]
                                inequality_rows.append(row)
                        elif direction > 0:
                            inequality_values.append(float(axis_error[axis]) - current_error)
                            if axis_jacobian is not None:
                                row = np.zeros(flat.size)
                                row[knot * dof:(knot + 1) * dof] = axis_jacobian[axis]
                                inequality_rows.append(row)
                    continue
                if task.kind is not TaskKind.SPECIFIC:
                    if task.kind is not TaskKind.FREE:
                        value = float(axis_error[axis])
                        if np.isfinite(task.lower):
                            inequality_values.append(value - task.lower)
                            if axis_jacobian is not None:
                                row = np.zeros(flat.size)
                                row[knot * dof:(knot + 1) * dof] = axis_jacobian[axis]
                                inequality_rows.append(row)
                        if np.isfinite(task.upper):
                            inequality_values.append(task.upper - value)
                            if axis_jacobian is not None:
                                row = np.zeros(flat.size)
                                row[knot * dof:(knot + 1) * dof] = -axis_jacobian[axis]
                                inequality_rows.append(row)
                    continue
                if release_step is None and task.absolute_rotation_reference is not None:
                    reference = np.asarray(
                        task.absolute_rotation_reference, dtype=float,
                    )
                    axis_error = self.kinematics.pose_error(
                        state, target.position, reference, frame,
                    )
                    if jacobian:
                        axis_jacobian = self.kinematics.pose_error_jacobian(
                            state, reference, frame,
                        )
                residual = float(
                    axis_error[axis]
                    if release_step is not None
                    else axis_error[axis] - task.goal
                )
                equality_values.append(residual)
                rotation_residual = max(rotation_residual, abs(residual))
                if axis_jacobian is not None:
                    row = np.zeros(flat.size)
                    row[knot * dof:(knot + 1) * dof] = axis_jacobian[axis]
                    equality_rows.append(row)
        values = ConstraintValues(
            equality=np.asarray(equality_values, dtype=float),
            inequality=np.asarray(inequality_values, dtype=float),
            position_residual=position_residual,
            rotation_residual=rotation_residual,
            inequality_violation=(
                float(np.max(np.maximum(-np.asarray(inequality_values), 0.0)))
                if inequality_values else 0.0
            ),
        )
        if not jacobian:
            return values, None
        return values, (
            np.asarray(equality_rows, dtype=float).reshape(-1, flat.size),
            np.asarray(inequality_rows, dtype=float).reshape(-1, flat.size),
        )

    def _rollout_seed(
        self,
        measured_q: np.ndarray,
        targets: tuple[TargetPose, ...],
        tasks: tuple[tuple[AxisTask, ...], ...],
        frames: tuple[np.ndarray | None, ...],
        release_steps: tuple[RotationReleaseStep | None, ...],
    ) -> np.ndarray:
        """Build a chunk-local seed by following adjacent hard poses."""
        q = measured_q.copy()
        result: list[np.ndarray] = []
        for target, knot_tasks, frame, release_step in zip(
            targets, tasks, frames, release_steps, strict=True,
        ):
            max_seed_iterations = (
                2 if self.settings.seed_mode == "rollout"
                else self.settings.seed_max_iterations
            )
            for _ in range(max_seed_iterations):
                state = self.kinematics.evaluate(
                    q,
                    include_manipulability=False,
                    include_link_points=False,
                )
                if release_step is None:
                    error = self.kinematics.pose_error(
                        state, target.position, target.rotation, frame,
                    )
                    jacobian = self.kinematics.pose_error_jacobian(
                        state, target.rotation, frame,
                    )
                else:
                    error = np.zeros(6, dtype=float)
                    error[:3] = state.position - target.position
                    error[3:], jacobian_rot = rotation_release_error_and_jacobian(
                        self.kinematics, state, release_step,
                    )
                    jacobian = np.vstack((state.jacobian[:3], jacobian_rot))
                rows = [0, 1, 2]
                residual = [float(value) for value in error[:3]]
                for axis in range(3, 6):
                    task = knot_tasks[axis]
                    if task.kind is TaskKind.SPECIFIC:
                        rows.append(axis)
                        if release_step is not None or task.absolute_rotation_reference is None:
                            axis_error = error
                            axis_jacobian = jacobian
                        else:
                            reference = np.asarray(
                                task.absolute_rotation_reference, dtype=float,
                            )
                            axis_error = self.kinematics.pose_error(
                                state, target.position, reference, frame,
                            )
                            axis_jacobian = (
                                self.kinematics.pose_error_jacobian(
                                    state, reference, frame,
                                )
                            )
                        residual.append(float(
                            axis_error[axis]
                            if release_step is not None
                            else axis_error[axis] - task.goal
                        ))
                        jacobian[axis] = axis_jacobian[axis]
                residual_array = np.asarray(residual)
                if (
                    np.max(np.abs(residual_array[:3]))
                    <= self.solver.settings.position_tolerance
                    and (
                        residual_array.size == 3
                        or np.max(np.abs(residual_array[3:]))
                        <= self.solver.settings.rotation_tolerance
                    )
                ):
                    break
                hard_jacobian = jacobian[rows]
                damping = 1e-5
                normal = (
                    hard_jacobian.T @ hard_jacobian
                    + damping * np.eye(q.size)
                )
                step = np.linalg.solve(
                    normal,
                    -hard_jacobian.T @ residual_array,
                )
                peak = float(np.linalg.norm(step, ord=np.inf))
                if peak > 0.25:
                    step *= 0.25 / peak
                q = np.clip(
                    q + step,
                    self.handles.joint_lower,
                    self.handles.joint_upper,
                )
                # In offline mode keep iterating until the hard pose is
                # reached; this isolates feasibility of the initial seed from
                # the subsequent block-SQP major iterations.
            result.append(q.copy())
        return np.asarray(result)

    def _solve_prefix(
        self,
        measured_q: np.ndarray,
        previous_q: np.ndarray,
        previous_q2: np.ndarray,
        targets: tuple[TargetPose, ...],
        active_dofs: tuple[np.ndarray, ...],
        frames: tuple[np.ndarray | None, ...],
        release_steps: tuple[RotationReleaseStep | None, ...],
        initial_plan: np.ndarray | None = None,
    ):
        horizon = len(targets)
        tasks = tuple(self._tasks(active) for active in active_dofs)
        frames = tuple(
            frame
            if any(
                task.kind is not TaskKind.SPECIFIC
                or task.absolute_rotation_reference is not None
                for task in knot_tasks[3:]
            )
            else None
            for frame, knot_tasks in zip(frames, tasks, strict=True)
        )
        objective_tasks = tuple(
            self._objective_tasks(step) for step in tasks
        )
        lower = np.tile(self.handles.joint_lower, horizon)
        upper = np.tile(self.handles.joint_upper, horizon)
        if initial_plan is None:
            seed_plan = self._rollout_seed(
                measured_q, targets, tasks, frames, release_steps,
            )
        else:
            seed_plan = np.asarray(initial_plan, dtype=float)
            expected_shape = (horizon, self.handles.spec.arm_dof)
            if seed_plan.shape != expected_shape:
                raise ValueError(
                    "BlockSQP initial_plan must have shape "
                    f"{expected_shape}, got {seed_plan.shape}."
                )
            if not np.all(np.isfinite(seed_plan)):
                raise ValueError("BlockSQP initial_plan must contain finite values.")
        seed = np.clip(seed_plan.reshape(-1), lower, upper)
        objective = BlockObjective(
            self.kinematics,
            targets,
            objective_tasks,
            frames,
            measured_q,
            previous_q,
            previous_q2,
            self.objective_settings,
            self.handles.joint_lower,
            self.handles.joint_upper,
            self.solver.settings.derivative_epsilon,
            self.solver.settings.expensive_gradient_refresh_rad,
            release_steps,
        )
        cache: dict[
            bytes,
            tuple[ConstraintValues, tuple[np.ndarray, np.ndarray] | None],
        ] = {}

        def constraints(value: np.ndarray):
            key = np.ascontiguousarray(value).tobytes()
            if key not in cache:
                cache[key] = self._constraints(
                    value, targets, tasks, frames, release_steps, jacobian=True,
                )
            return cache[key][0]

        def constraint_jacobian(
            value: np.ndarray, _evaluated: ConstraintValues,
        ):
            key = np.ascontiguousarray(value).tobytes()
            if key not in cache:
                cache[key] = self._constraints(
                    value, targets, tasks, frames, release_steps, jacobian=True,
                )
            result = cache[key][1]
            assert result is not None
            return result

        def objective_gradient(value: np.ndarray) -> np.ndarray:
            evaluated = constraints(value)
            # Phase I: first restore the hard Cartesian manifold. A strong
            # released-axis preference must not drive the initial QP into a
            # trust-region corner before a feasible block exists.
            if (
                evaluated.position_residual
                > self.solver.settings.position_tolerance
                or evaluated.rotation_residual
                > self.solver.settings.rotation_tolerance
            ):
                return np.zeros_like(value)
            return objective.gradient(value)

        result = self.solver.solve(
            objective.evaluate,
            constraints,
            seed,
            lower,
            upper,
            constraint_jacobian,
            objective_gradient,
            elastic_phase_one=True,
        )
        return result, objective, seed

    def solve_block(
        self,
        data: mujoco.MjData,
        targets: Sequence[TargetPose],
        active_dofs: Sequence[np.ndarray],
        tolerance_frames: Sequence[np.ndarray | None],
        rotation_release_steps: Sequence[RotationReleaseStep | None] | None = None,
        initial_plan: np.ndarray | None = None,
    ) -> tuple[np.ndarray, BlockSQPDiagnostics]:
        """Solve a block, optionally refining a precomputed joint-plan seed.

        ``initial_plan`` is intended for controlled comparisons: callers can
        first run the same targets through single-step SQP and pass the ten
        resulting knots here.  Omitting it preserves the normal rollout seed.
        """
        requested = min(len(targets), self.settings.horizon)
        if requested <= 0:
            raise ValueError("BlockSQP requires at least one target.")
        if len(active_dofs) < requested or len(tolerance_frames) < requested:
            raise ValueError("Every BlockSQP target needs tasks and a frame.")
        target_tuple = tuple(targets[:requested])
        active_tuple = tuple(
            np.asarray(value, dtype=bool).copy()
            for value in active_dofs[:requested]
        )
        if any(value.shape != (6,) for value in active_tuple):
            raise ValueError("BlockSQP active DOFs must have shape (6,).")
        frame_tuple = tuple(
            None if value is None else np.asarray(value, dtype=float).copy()
            for value in tolerance_frames[:requested]
        )
        release_tuple = (
            tuple(rotation_release_steps[:requested])
            if rotation_release_steps is not None
            else (None,) * requested
        )
        if len(release_tuple) != requested:
            raise ValueError("Every BlockSQP target needs a release context.")
        initial_plan_array = None
        if initial_plan is not None:
            initial_plan_array = np.asarray(initial_plan, dtype=float)
            expected_shape = (requested, self.handles.spec.arm_dof)
            if initial_plan_array.shape != expected_shape:
                raise ValueError(
                    "BlockSQP initial_plan must have shape "
                    f"{expected_shape}, got {initial_plan_array.shape}."
                )
            if not np.all(np.isfinite(initial_plan_array)):
                raise ValueError("BlockSQP initial_plan must contain finite values.")
        measured_q = data.qpos[self.handles.qpos_ids].copy()
        previous_q = (
            measured_q if self._previous_q is None else self._previous_q
        )
        previous_q2 = (
            previous_q if self._previous_q2 is None else self._previous_q2
        )
        started = time.perf_counter()
        chosen_result = None
        chosen_objective = None
        chosen_seed = None
        feasible_horizon = 0
        failed_result = None
        failed_horizon = None
        attempted_horizons: set[int] = set()
        attempts = (
            range(requested, 0, -1)
            if self.settings.allow_feasible_prefix
            else (requested,)
        )
        original_settings = self.solver.settings
        for horizon in attempts:
            elapsed = time.perf_counter() - started
            remaining = original_settings.max_time_s - elapsed
            if remaining <= 0.0:
                break
            self.solver.settings = replace(
                original_settings,
                max_time_s=remaining,
            )
            attempted_horizons.add(horizon)
            result, objective, seed = self._solve_prefix(
                measured_q,
                previous_q,
                previous_q2,
                target_tuple[:horizon],
                active_tuple[:horizon],
                frame_tuple[:horizon],
                release_tuple[:horizon],
                None if initial_plan_array is None else initial_plan_array[:horizon],
            )
            chosen_result, chosen_objective, chosen_seed = result, objective, seed
            if result.feasible:
                feasible_horizon = horizon
                break
            failed_result = result
            failed_horizon = horizon
            self.solver.reset()
        self.solver.settings = original_settings

        if feasible_horizon == 0 and 1 not in attempted_horizons:
            # Preserve a bounded emergency single-step attempt even if the
            # full block consumed its cooperative budget.
            self.solver.reset()
            self.solver.settings = replace(
                original_settings,
                max_time_s=min(original_settings.max_time_s, 0.020),
            )
            result, objective, seed = self._solve_prefix(
                measured_q,
                previous_q,
                previous_q2,
                target_tuple[:1],
                active_tuple[:1],
                frame_tuple[:1],
                release_tuple[:1],
                None if initial_plan_array is None else initial_plan_array[:1],
            )
            chosen_result, chosen_objective, chosen_seed = result, objective, seed
            feasible_horizon = 1 if result.feasible else 0
            if not result.feasible:
                failed_result = result
                failed_horizon = 1
            attempted_horizons.add(1)
            self.solver.settings = original_settings

        if chosen_result is None or chosen_objective is None:
            raise RuntimeError("BlockSQP did not execute any solver attempt.")

        result = chosen_result
        objective = chosen_objective
        if feasible_horizon:
            plan = result.q.reshape(feasible_horizon, -1)
            self._previous_q2 = previous_q.copy()
            self._previous_q = measured_q.copy()
        else:
            plan = measured_q[None, :].copy()
        command_state = self.kinematics.evaluate(
            plan[0],
            include_manipulability=True,
            include_link_points=False,
        )
        singular_values = np.linalg.svd(
            command_state.jacobian, compute_uv=False,
        )
        cost, parts = objective.evaluate(
            result.q if feasible_horizon else np.tile(
                measured_q, len(objective.targets),
            ),
            include_breakdown=True,
        )
        seed_cost, seed_parts = objective.evaluate(
            np.asarray(chosen_seed, dtype=float).reshape(-1),
            include_breakdown=True,
        )
        full_feasible = feasible_horizon == requested
        failure_code = None
        failure_reason = None
        if not full_feasible and failed_result is not None:
            failure_code, failure_reason = self._failure_description(
                failed_result,
            )
        status = result.status
        if feasible_horizon and not full_feasible:
            status = (
                f"full block rejected; first omitted step "
                f"{feasible_horizon + 1}; "
                f"{failure_code}; executing feasible "
                f"prefix {feasible_horizon}/{requested}"
            )
        elif not feasible_horizon:
            status = (
                "block and single-step SQP infeasible; "
                f"{failure_code}; holding previous command"
            )
        diagnostics = BlockSQPDiagnostics(
            sigma_min=float(singular_values[-1]),
            manipulability=command_state.manipulability,
            nullspace_speed=0.0,
            cost=float(cost),
            iterations=result.iterations,
            qp_iterations=result.qp_iterations,
            optimality=result.optimality,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            task_costs=parts,
            task_penalties=objective.penalty_breakdown(parts),
            feasible=bool(feasible_horizon),
            converged=result.converged,
            position_residual=result.constraints.position_residual,
            strict_rotation_residual=result.constraints.rotation_residual,
            tolerance_violation=result.constraints.inequality_violation,
            status=status,
            requested_horizon=requested,
            feasible_horizon=feasible_horizon,
            block_feasible=full_feasible,
            fallback_used=not full_feasible,
            earliest_infeasible_step=(
                None if full_feasible else feasible_horizon + 1
            ),
            failure_code=failure_code,
            failure_reason=failure_reason,
            failure_horizon=failed_horizon,
            failure_position_residual=(
                None
                if failed_result is None
                else failed_result.constraints.position_residual
            ),
            failure_rotation_residual=(
                None
                if failed_result is None
                else failed_result.constraints.rotation_residual
            ),
            execution_index=1,
            plan_length=feasible_horizon,
            solved_this_cycle=True,
            seed_cost=float(seed_cost),
            seed_task_costs=seed_parts,
        )
        return plan, diagnostics
