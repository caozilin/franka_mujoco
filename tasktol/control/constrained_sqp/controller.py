from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from ..dls import TargetPose
from ..ranged_ik.kinematics import RobotKinematics
from ..ranged_ik.objective import (
    MotionState,
    ObjectiveSettings,
    make_controller_objective,
    tolerance_ema_weights_for_tasks,
)
from ..ranged_ik.types import (
    AxisTask,
    TaskKind,
    resolve_axis_tasks,
    validate_axis_task,
)
from ...geometry import (
    nominal_rotation_coordinate_jacobian,
    nominal_rotation_coordinates,
    rotation_increment_coordinates,
)
from ...simulation.robot import RobotHandles
from ...tolerance.release_state import RotationReleaseState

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
    tolerance_ema_weight: float = 0.05
    candidate_cumulative_tolerance_release: np.ndarray | None = None
    release_increment_rad: np.ndarray | None = None
    nominal_rotation_error_rad: np.ndarray | None = None
    release_bound_utilization: np.ndarray | None = None


@dataclass(frozen=True)
class RotationReleaseStep:
    state: RotationReleaseState
    # One-cycle nominal action in base coordinates. This is the legacy
    # fallback when an absolute nominal rotation is not supplied.
    nominal_increment_base: np.ndarray | None = None
    # Absolute cumulative nominal reference for the current cycle.
    nominal_rotation: np.ndarray | None = None


def rotation_release_error_and_jacobian(
    kinematics: RobotKinematics,
    state,
    step: RotationReleaseStep,
) -> tuple[np.ndarray, np.ndarray]:
    """Return nominal-relative fixed-XYZ release coordinates and Jacobian.

    Both online SQP controllers use this function so a block knot cannot fall
    back to the legacy fixed-target rotation chart.
    """
    bias = np.asarray(step.state.release_bias, dtype=float)
    if step.nominal_rotation is not None:
        nominal_rotation = np.asarray(step.nominal_rotation, dtype=float)
        if nominal_rotation.shape != (3, 3):
            raise ValueError("Nominal rotation must have shape (3, 3)")
        angular_world = state.rotation @ state.jacobian[3:]
        error = (
            nominal_rotation_coordinates(
                state.rotation, nominal_rotation, step.state.frame,
            )
            - bias
        )
        jacobian = nominal_rotation_coordinate_jacobian(
            state.rotation,
            nominal_rotation,
            angular_world,
            step.state.frame,
        )
        return error, jacobian

    increment, jacobian = kinematics.rotation_increment_and_jacobian(
        state, step.state.anchor_rotation, step.state.frame,
    )
    nominal = step.nominal_increment_base
    if nominal is None:
        nominal = np.zeros(3, dtype=float)
    nominal_frame = rotation_increment_coordinates(
        np.asarray(nominal, dtype=float), step.state.frame,
    )
    return increment - nominal_frame - bias, jacobian


class ConstrainedSQPIK:
    """SQP backend with hard Cartesian tasks and shared RangedIK losses.

    Position and Specific rotation are hard equalities; ranged rotation and
    joint limits are hard inequalities. Within that feasible set, SQP uses
    the same motion, collision, manipulability, and dynamic tolerance losses
    and weights as RangedIK.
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

    def set_tolerance_ema_weight(
        self, offset: float, gain: float, power: float,
    ) -> None:
        """Set the EMA multiplier ``offset + gain*a**power``."""
        values = np.asarray((offset, gain, power), dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError("Tolerance EMA parameters must be finite and non-negative.")
        if power <= 0.0:
            raise ValueError("Tolerance EMA power must be positive.")
        updated = replace(
            self.objective_settings,
            tolerance_ema_offset=float(offset),
            tolerance_ema_gain=float(gain),
            tolerance_ema_power=float(power),
        )
        if updated != self.objective_settings:
            self.objective_settings = updated
            self.solver.reset()

    def tolerance_ema_weights(
        self,
        tasks: tuple[AxisTask, ...] | list[AxisTask],
    ) -> np.ndarray:
        """Return the live release weights used by this SQP instance."""
        return tolerance_ema_weights_for_tasks(tasks, self.objective_settings)

    def set_axis_task(self, axis: int, task: AxisTask | None) -> None:
        validate_axis_task(axis, task)
        self._axis_tasks[axis] = task

    def _resolve_axis_tasks(
        self, active_dofs: np.ndarray,
    ) -> tuple[AxisTask, ...]:
        return resolve_axis_tasks(self._axis_tasks, active_dofs)

    @staticmethod
    def _objective_tasks(
        tasks: tuple[AxisTask, ...],
    ) -> tuple[AxisTask, ...]:
        """Remove hard pose rows while retaining ranged preference losses."""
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
        rotation_release_step: RotationReleaseStep | None = None,
    ) -> ConstraintValues:
        return self._constraint_values_and_jacobian(
            q, target, tasks, tolerance_rotation, rotation_release_step,
        )[0]

    def _constraint_values_and_jacobian(
        self,
        q: np.ndarray,
        target: TargetPose,
        tasks: tuple[AxisTask, ...],
        tolerance_rotation: np.ndarray | None,
        rotation_release_step: RotationReleaseStep | None = None,
    ) -> tuple[ConstraintValues, tuple[np.ndarray, np.ndarray]]:
        state = self.kinematics.evaluate(
            q,
            include_manipulability=False,
            include_link_points=False,
        )
        if rotation_release_step is None:
            error = self.kinematics.pose_error(state, target.position, target.rotation, tolerance_rotation)
            pose_jacobian = self.kinematics.pose_error_jacobian(state, target.rotation, tolerance_rotation)
        else:
            error = np.zeros(6, dtype=float)
            error[:3] = state.position - target.position
            error[3:], rotation_jacobian = rotation_release_error_and_jacobian(
                self.kinematics, state, rotation_release_step,
            )
            pose_jacobian = np.vstack((state.jacobian[:3], rotation_jacobian))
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
            row = pose_jacobian[index]
            if rotation_release_step is None and task.absolute_rotation_reference is not None:
                absolute_reference = np.asarray(
                    task.absolute_rotation_reference, dtype=float,
                )
                absolute_error = self.kinematics.pose_error(
                    state,
                    target.position,
                    absolute_reference,
                    tolerance_rotation,
                )
                absolute_jacobian = self.kinematics.pose_error_jacobian(
                    state,
                    absolute_reference,
                    tolerance_rotation,
                )
                value = float(absolute_error[index])
                row = absolute_jacobian[index]
            if rotation_release_step is not None and rotation_release_step.state.mask[index - 3]:
                axis = index - 3
                # Cumulative release is telemetry/state, not a hard bound.
                # Once this cycle starts outside a tolerance, keep the SQP
                # correction one-sided so it cannot move farther out on the
                # same axis.  Inside tolerance there is no extra inequality;
                # the existing joint/Cartesian tasks remain unchanged.
                direction = int(
                    rotation_release_step.state.cycle_correction_direction[axis]
                )
                if direction < 0:
                    current_error = float(
                        rotation_release_step.state.cycle_nominal_error[axis]
                    )
                    inequality_values.append(current_error - value)
                    inequality_rows.append(-row)
                elif direction > 0:
                    current_error = float(
                        rotation_release_step.state.cycle_nominal_error[axis]
                    )
                    inequality_values.append(value - current_error)
                    inequality_rows.append(row)
            elif rotation_release_step is not None and task.kind is TaskKind.SPECIFIC:
                # Specific axes remain strict, but in release mode strictness
                # is relative to this cycle's nominal rotation. Their legacy
                # fixed-stage chart goal is not a cycle residual and must not
                # be subtracted here (especially at grasp -> postgrasp).
                residual = value
                equality_values.append(residual)
                equality_rows.append(row)
                strict_rotation_values.append(residual)
            elif task.kind is TaskKind.SPECIFIC:
                residual = value - task.goal
                equality_values.append(residual)
                equality_rows.append(row)
                strict_rotation_values.append(residual)
            elif task.kind in self._RANGED_KINDS:
                if np.isfinite(task.lower):
                    inequality_values.append(value - task.lower)
                    inequality_rows.append(row)
                if np.isfinite(task.upper):
                    inequality_values.append(task.upper - value)
                    inequality_rows.append(-row)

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
        rotation_release_step: RotationReleaseStep | None = None,
    ) -> tuple[np.ndarray, ConstrainedSQPDiagnostics]:
        measured_q = data.qpos[self.handles.qpos_ids].copy()
        seed = measured_q if self._xopt is None else self._xopt.copy()
        previous = seed if self._previous_state is None else self._previous_state
        previous2 = previous if self._previous_state2 is None else self._previous_state2
        tasks = self._resolve_axis_tasks(np.asarray(active_dofs, dtype=bool))
        chart_rotation = (
            tolerance_rotation
            if any(
                task.kind is not TaskKind.SPECIFIC
                or task.absolute_rotation_reference is not None
                for task in tasks[3:]
            )
            else None
        )
        if rotation_release_step is not None:
            chart_rotation = None
        objective = make_controller_objective(
            self.kinematics,
            target,
            active_dofs,
            MotionState(seed, previous, previous2),
            self.objective_settings,
            self._objective_tasks(tasks),
            chart_rotation,
            rotation_release_step=rotation_release_step,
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
                    q, target, tasks, chart_rotation, rotation_release_step,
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
        # A solve is committed atomically.  A line-search failure can happen
        # after one or more accepted major iterations, leaving ``result.q``
        # feasible but still an unfinished intermediate.  Publishing that
        # point lets a failed solve create a large joint jump and advances the
        # release accumulator from a non-final iterate.  Only a completed or
        # time-limited feasible solve is publishable; all other failures retry
        # from the previous accepted seed with a fresh Hessian model.
        publishable = result.feasible and result.status != "merit line search failed"
        command = result.q if publishable else seed
        if publishable:
            self._previous_state2 = previous.copy()
            self._previous_state = seed.copy()
            self._xopt = result.q.copy()
        elif result.status == "merit line search failed":
            self.solver.reset()

        command_constraints = (
            result.constraints
            if publishable
            else self._constraint_values(
                command, target, tasks, chart_rotation, rotation_release_step,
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
        if publishable:
            command_cost = result.cost
            command_parts = result.task_costs
        else:
            command_cost, command_parts = objective.evaluate(
                command, include_breakdown=True,
            )
        release_candidate = (
            None if rotation_release_step is None else rotation_release_step.state.candidate(
                command,
                rotation_release_step.nominal_increment_base,
                rotation_release_step.nominal_rotation,
            )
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
            feasible=publishable,
            converged=result.converged,
            position_residual=command_constraints.position_residual,
            strict_rotation_residual=command_constraints.rotation_residual,
            tolerance_violation=command_constraints.inequality_violation,
            status=result.status,
            tolerance_ema_weight=objective.tolerance_ema_weight,
            candidate_cumulative_tolerance_release=None if release_candidate is None else release_candidate.cumulative_tolerance_release,
            release_increment_rad=None if release_candidate is None else release_candidate.release_increment,
            nominal_rotation_error_rad=None if release_candidate is None else release_candidate.release_increment,
            release_bound_utilization=(
                None if release_candidate is None else np.divide(
                    np.abs(release_candidate.cumulative_tolerance_release),
                    np.maximum(np.maximum(np.abs(rotation_release_step.state.negative_limits), rotation_release_step.state.positive_limits), 1e-12),
                )
            ),
        )
        return command, diagnostics
