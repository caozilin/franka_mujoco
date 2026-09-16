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
    release_loss_multipliers_for_tasks,
)
from ..ranged_ik.types import (
    AxisTask,
    TaskKind,
    resolve_axis_tasks,
    validate_axis_task,
)
from ...geometry import (
    nominal_rotation_coordinate_jacobian,
)
from ...simulation.robot import RobotHandles
from ...tolerance.release_state import (
    RotationReleaseCandidate,
    RotationReleaseStep,
)

from .solver import ConstraintValues, FullSpaceSQPSolver, SQPSolverResult
from .types import SQPSettings


_PUBLISHABLE_SOLVER_STATUSES = frozenset({
    "converged",
    "feasible (time limit)",
    "feasible (major iteration limit)",
})


def _is_publishable_result(result: SQPSolverResult) -> bool:
    """Accept only nonlinear-feasible results with an approved termination."""
    return bool(
        result.feasible and result.status in _PUBLISHABLE_SOLVER_STATUSES
    )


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
    effective_constraint_violation: float
    status: str
    controller_mode: str = "sqp"
    release_loss_multiplier: float = 0.05
    stage_relative_tolerance_release_rad: np.ndarray | None = None
    stage_relative_rotation_error_rad: np.ndarray | None = None
    incremental_release_rad: np.ndarray | None = None
    predicted_tolerance_violation_rad: np.ndarray | None = None


def rotation_release_error_and_jacobian(
    kinematics: RobotKinematics,
    state,
    step: RotationReleaseStep,
) -> tuple[np.ndarray, np.ndarray]:
    """Return total stage-relative coordinates and their analytic Jacobian.

    The maintained SQP backend uses this function for its stage-relative chart.
    """
    reference = step.stage_reference_rotation()
    angular_world = state.rotation @ state.jacobian[3:]
    error = step.stage_relative_coordinates(state.rotation)
    jacobian = nominal_rotation_coordinate_jacobian(
        state.rotation, reference, angular_world, step.tolerance_frame,
    )
    return error, jacobian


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
        quadratic_initial = (
            self.objective_settings.squared_delta_q_weight != 0.0
            or self.objective_settings.squared_acceleration_weight != 0.0
            or self.objective_settings.sigma_min_weight != 0.0
        )
        self._ranged_objective_settings = (
            ObjectiveSettings.reference_defaults()
            if quadratic_initial
            else self.objective_settings
        )
        self._loss_profile = "ranged"
        self._set_loss_profile_from_initial_settings()
        self._axis_tasks: list[AxisTask | None] = [None] * 6
        self._xopt: np.ndarray | None = None
        self._previous_state: np.ndarray | None = None
        self._previous_state2: np.ndarray | None = None
        self._warm_start: np.ndarray | None = None

    def reset(self) -> None:
        self._xopt = None
        self._previous_state = None
        self._previous_state2 = None
        self._warm_start = None
        self.solver.reset()

    def set_warm_start(self, q: np.ndarray) -> None:
        """Replace the next SQP seed while preserving accepted motion history."""
        candidate = np.asarray(q, dtype=float)
        expected_shape = (self.handles.spec.arm_dof,)
        if candidate.shape != expected_shape or not np.all(np.isfinite(candidate)):
            raise ValueError(f"SQP warm start must have shape {expected_shape} and be finite")
        if np.any(candidate < self.handles.joint_lower) or np.any(
            candidate > self.handles.joint_upper
        ):
            raise ValueError("SQP warm start must satisfy joint limits")
        self._warm_start = candidate.copy()
        self.solver.reset()

    def set_objective_weights(self, weights: np.ndarray) -> None:
        weights = np.clip(np.asarray(weights, dtype=float), 0.0, 1000.0)
        if weights.shape not in ((8,), (9,)):
            raise ValueError("Expected eight or nine objective weights.")
        release_loss_weight = (
            self.objective_settings.release_loss_weight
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
            release_loss_weight=release_loss_weight,
        )
        if updated != self.objective_settings:
            self.objective_settings = updated
            if self._loss_profile == "ranged":
                self._ranged_objective_settings = updated
            self.solver.reset()

    @property
    def loss_profile(self) -> str:
        """Name of the currently active secondary objective family."""
        return self._loss_profile

    def _set_loss_profile_from_initial_settings(self) -> None:
        """Detect a constructor-supplied quadratic profile without changing it."""
        if (
            self.objective_settings.squared_delta_q_weight != 0.0
            or self.objective_settings.squared_acceleration_weight != 0.0
            or self.objective_settings.sigma_min_weight != 0.0
        ):
            self._loss_profile = "delta_q_squared_sigma_min"

    def set_loss_profile(
        self,
        profile: str,
        weights: np.ndarray | None = None,
    ) -> None:
        """Switch between legacy RangedIK and the quadratic sigma-min loss.

        Legacy weights are kept in a separate snapshot, so changing profiles
        in the UI does not destroy the user's previous RangedIK settings.
        ``weights`` for the new profile are ordered as
        ``(delta_q_squared, acceleration_squared, sigma_min)``.
        """
        if profile not in ("ranged", "delta_q_squared_sigma_min"):
            raise ValueError(f"Unknown SQP loss profile: {profile}")
        if profile == "ranged":
            updated = self._ranged_objective_settings
        else:
            if weights is None:
                weights = np.array((1.0, 0.0, 1.0), dtype=float)
            values = np.asarray(weights, dtype=float)
            if values.shape != (3,) or not np.all(np.isfinite(values)):
                raise ValueError("New SQP loss weights must contain three finite values")
            values = np.clip(values, 0.0, 1000.0)
            if self._loss_profile == "ranged":
                self._ranged_objective_settings = self.objective_settings
            updated = ObjectiveSettings.delta_q_squared_sigma_min(
                motion_weight=float(values[0]),
                acceleration_weight=float(values[1]),
                sigma_min_weight=float(values[2]),
                length_scale_m=self.objective_settings.sigma_min_length_scale_m,
            )
        if profile != self._loss_profile or updated != self.objective_settings:
            self.objective_settings = updated
            self._loss_profile = profile
            self.solver.reset()

    def set_release_loss_schedule(
        self, offset: float, gain: float, power: float,
    ) -> None:
        """Set the intent/activity release multiplier schedule."""
        values = np.asarray((offset, gain, power), dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError("Release-loss parameters must be finite and non-negative.")
        if power <= 0.0:
            raise ValueError("Release-loss power must be positive.")
        updated = replace(
            self.objective_settings,
            release_loss_offset=float(offset),
            release_loss_gain=float(gain),
            release_loss_power=float(power),
        )
        if updated != self.objective_settings:
            self.objective_settings = updated
            self.solver.reset()

    def release_loss_multipliers(
        self,
        tasks: tuple[AxisTask, ...] | list[AxisTask],
    ) -> np.ndarray:
        """Return the live release weights used by this SQP instance."""
        return release_loss_multipliers_for_tasks(
            tasks, self.objective_settings,
        )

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
            if rotation_release_step is not None and rotation_release_step.mask[index - 3]:
                axis = index - 3
                lower = float(
                    rotation_release_step.effective_lower_limits[axis]
                )
                upper = float(
                    rotation_release_step.effective_upper_limits[axis]
                )
                if np.isfinite(lower):
                    inequality_values.append(value - lower)
                    inequality_rows.append(row)
                if np.isfinite(upper):
                    inequality_values.append(upper - value)
                    inequality_rows.append(-row)
            elif rotation_release_step is not None:
                # Specific axes remain strict in this cycle's stage-relative chart.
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
        last_command = measured_q if self._xopt is None else self._xopt.copy()
        seed = (
            last_command.copy()
            if self._warm_start is None
            else self._warm_start.copy()
        )
        previous = (
            last_command
            if self._previous_state is None
            else self._previous_state
        )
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
            MotionState(last_command, previous, previous2),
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
            elastic_phase_one=self.solver.settings.elastic_phase_one,
        )
        # Commit only a nonlinear-feasible result with an explicitly accepted
        # termination. Algorithmic, numerical, and unknown failures may leave
        # a feasible intermediate iterate, but never publish it.
        publishable = _is_publishable_result(result)
        command = result.q if publishable else last_command
        # History records commands returned by this controller, including a
        # repeated command after a rejected solve. A warm start is only a
        # numerical seed and never enters the physical motion history.
        self._previous_state2 = previous.copy()
        self._previous_state = last_command.copy()
        self._xopt = command.copy()
        self._warm_start = None
        if not publishable:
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
        if publishable:
            command_cost = result.cost
            command_parts = result.task_costs
        else:
            command_cost, command_parts = objective.evaluate(
                command, include_breakdown=True,
            )
        if rotation_release_step is None:
            release_candidate = None
        else:
            release_error = rotation_release_step.stage_relative_coordinates(
                command_state.rotation,
            )
            release_candidate = RotationReleaseCandidate(
                rotation=command_state.rotation.copy(),
                stage_relative_error_fixed_xyz_rad=release_error.copy(),
                stage_relative_tolerance_release_rad=np.where(
                    rotation_release_step.mask, release_error, 0.0,
                ),
                predicted_tolerance_violation_rad=(
                    rotation_release_step.predicted_violation(release_error)
                ),
                incremental_release_rad=(
                    rotation_release_step.incremental_release_coordinates(
                        command_state.rotation,
                    )
                ),
            )
        diagnostics = ConstrainedSQPDiagnostics(
            sigma_min=objective.minimum_singular_value(command_state),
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
            effective_constraint_violation=(
                command_constraints.inequality_violation
            ),
            status=result.status,
            release_loss_multiplier=objective.release_loss_multiplier,
            stage_relative_tolerance_release_rad=None if release_candidate is None else release_candidate.stage_relative_tolerance_release_rad,
            stage_relative_rotation_error_rad=None if release_candidate is None else release_candidate.stage_relative_error_fixed_xyz_rad,
            incremental_release_rad=None if release_candidate is None else release_candidate.incremental_release_rad,
            predicted_tolerance_violation_rad=None if release_candidate is None else release_candidate.predicted_tolerance_violation_rad,
        )
        return command, diagnostics
