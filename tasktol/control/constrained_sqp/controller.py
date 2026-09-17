from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable

import mujoco
import numpy as np

from ..dls import TargetPose
from ..ranged_ik.kinematics import RobotKinematics
from ..ranged_ik.objective import (
    MotionState,
    ObjectiveSettings,
    RangedObjective,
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

if TYPE_CHECKING:
    from ..ipopt import IpoptResult, IpoptSettings


_PUBLISHABLE_SOLVER_STATUSES = frozenset({
    "converged",
    "feasible (time limit)",
    "feasible (major iteration limit)",
})
MAX_CONSECUTIVE_SOLVER_FAILURES = 3


def _is_publishable_result(result: SQPSolverResult) -> bool:
    """Accept only nonlinear-feasible results with an approved termination."""
    return bool(
        result.feasible and result.status in _PUBLISHABLE_SOLVER_STATUSES
    )


@dataclass(frozen=True)
class _SingleStepNLP:
    seed: np.ndarray
    last_command: np.ndarray
    previous: np.ndarray
    previous2: np.ndarray
    tasks: tuple[AxisTask, ...]
    chart_rotation: np.ndarray | None
    objective: RangedObjective
    constraint_evaluation: Callable[
        [np.ndarray],
        tuple[ConstraintValues, tuple[np.ndarray, np.ndarray]],
    ]


@dataclass(frozen=True)
class ConstrainedSQPDiagnostics:
    sigma_min_raw: float
    sigma_min_normalized: float
    sigma_max_normalized: float
    sigma_min_gap_normalized: float
    inverse_condition_index: float
    conditioning_enabled: bool
    conditioning_eta_low: float
    conditioning_eta_high: float
    conditioning_penalty: float
    conditioning_activation: float
    conditioning_region: str
    conditioning_active: bool
    manipulability: float | None
    nullspace_speed: float
    cost: float
    iterations: int
    qp_iterations: int
    optimality: float
    elapsed_ms: float
    task_costs: dict[str, float]
    task_penalties: dict[str, float]
    objective_gradient_norms: dict[str, float]
    objective_tangent_gradient_norms: dict[str, float]
    objective_gradient_cancellation_ratio: float
    objective_tangent_gradient_cancellation_ratio: float
    feasible: bool
    converged: bool
    position_residual: float
    strict_rotation_residual: float
    effective_constraint_violation: float
    status: str
    consecutive_failures: int = 0
    conditioning_gradient_norm: float | None = None
    conditioning_gradient_relative_error_half_step: float | None = None
    conditioning_gradient_relative_error_double_step: float | None = None
    conditioning_gradient_cosine_half_step: float | None = None
    conditioning_gradient_cosine_double_step: float | None = None
    conditioning_diagnostic_inverse_condition_index: float | None = None
    conditioning_diagnostic_sigma_min_gap_normalized: float | None = None
    controller_mode: str = "sqp"
    release_loss_multiplier: float = 0.05
    stage_relative_tolerance_release_rad: np.ndarray | None = None
    stage_relative_rotation_error_rad: np.ndarray | None = None
    incremental_release_rad: np.ndarray | None = None
    predicted_tolerance_violation_rad: np.ndarray | None = None

    @property
    def sigma_min(self) -> float:
        """Compatibility alias for the former raw full-Jacobian diagnostic."""
        return self.sigma_min_raw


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
        settings: SQPSettings = SQPSettings(hessian_mode="profile"),
        objective_settings: ObjectiveSettings | None = None,
        *,
        diagnose_conditioning_gradient: bool = False,
    ) -> None:
        self.handles = handles
        self.kinematics = RobotKinematics(model, handles)
        self._hessian_mode_policy = settings.hessian_mode
        self._configured_fixed_hessian_scale = (
            settings.fixed_hessian_scale
        )
        self._configured_step_tolerance = settings.step_tolerance
        self.solver = FullSpaceSQPSolver(settings)
        self.objective_settings = (
            objective_settings or ObjectiveSettings.reference_defaults()
        )
        self.diagnose_conditioning_gradient = bool(
            diagnose_conditioning_gradient
        )
        self._conditioning_config = replace(
            self.objective_settings.conditioning,
            enabled=True,
        )
        quadratic_initial = (
            self.objective_settings.squared_delta_q_weight != 0.0
            or self.objective_settings.squared_acceleration_weight != 0.0
            or self.objective_settings.sigma_min_weight != 0.0
            or self.objective_settings.conditioning.enabled
        )
        self._ranged_objective_settings = (
            ObjectiveSettings.reference_defaults()
            if quadratic_initial
            else self.objective_settings
        )
        self._loss_profile = "ranged"
        self._set_loss_profile_from_initial_settings()
        self._apply_profile_hessian_mode()
        self._axis_tasks: list[AxisTask | None] = [None] * 6
        self._xopt: np.ndarray | None = None
        self._previous_state: np.ndarray | None = None
        self._previous_state2: np.ndarray | None = None
        self._warm_start: np.ndarray | None = None
        self._consecutive_failures = 0

    def reset(self) -> None:
        self._xopt = None
        self._previous_state = None
        self._previous_state2 = None
        self._warm_start = None
        self._consecutive_failures = 0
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
        if self.objective_settings.conditioning.enabled:
            self._loss_profile = "delta_q_squared_conditioning_safeguard"
        elif self.objective_settings.sigma_min_weight != 0.0:
            self._loss_profile = "delta_q_squared_sigma_min_legacy"
        elif self.objective_settings.squared_delta_q_weight != 0.0:
            self._loss_profile = "delta_q_squared_only"

    def _apply_profile_hessian_mode(self) -> None:
        """Resolve curvature policy for the active objective family."""
        mode = self._hessian_mode_policy
        scale = self._configured_fixed_hessian_scale
        step_tolerance = self._configured_step_tolerance
        if mode == "profile":
            if self._loss_profile in (
                "delta_q_squared_only",
                "delta_q_squared_conditioning_safeguard",
            ):
                mode = "fixed"
                scale = max(
                    2.0 * (
                        self.objective_settings.squared_delta_q_weight
                        + self.objective_settings.squared_acceleration_weight
                    ),
                    np.finfo(float).eps,
                )
            else:
                mode = "bfgs"
        if self._loss_profile == "delta_q_squared_conditioning_safeguard":
            # C's safeguard gradient is sampled at this scale. Requiring a
            # smaller SQP step than the available first-order resolution can
            # turn a feasible stationary point into a merit-line-search
            # failure.
            step_tolerance = max(
                step_tolerance,
                self.objective_settings
                .conditioning.finite_difference_relative_step,
            )
        self.solver.settings = replace(
            self.solver.settings,
            hessian_mode=mode,
            fixed_hessian_scale=scale,
            step_tolerance=step_tolerance,
        )
        self.solver.reset()

    def set_loss_profile(
        self,
        profile: str,
        weights: np.ndarray | None = None,
    ) -> None:
        """Switch among legacy RangedIK and the A/B/C quadratic profiles.

        Legacy weights are kept in a separate snapshot, so changing profiles
        in the UI does not destroy the user's previous RangedIK settings.
        ``weights`` are ordered as ``(delta_q_squared, acceleration_squared,
        secondary)``. Profile A ignores the latter two entries; B and C use
        acceleration as a one-step second-difference penalty.
        """
        if profile == "delta_q_squared_sigma_min":
            profile = "delta_q_squared_sigma_min_legacy"
        profiles = (
            "ranged",
            "delta_q_squared_only",
            "delta_q_squared_sigma_min_legacy",
            "delta_q_squared_conditioning_safeguard",
        )
        if profile not in profiles:
            raise ValueError(f"Unknown SQP loss profile: {profile}")
        if profile == "ranged":
            updated = self._ranged_objective_settings
        else:
            if weights is None:
                weights = np.array((
                    1.0,
                    0.0,
                    0.1 if profile.endswith("conditioning_safeguard") else 1.0,
                ), dtype=float)
            values = np.asarray(weights, dtype=float)
            if values.shape != (3,) or not np.all(np.isfinite(values)):
                raise ValueError("New SQP loss weights must contain three finite values")
            values = np.clip(values, 0.0, 1000.0)
            if self._loss_profile == "ranged":
                self._ranged_objective_settings = self.objective_settings
            if profile == "delta_q_squared_only":
                updated = replace(
                    ObjectiveSettings.delta_q_squared_only(),
                    squared_delta_q_weight=float(values[0]),
                )
            elif profile == "delta_q_squared_sigma_min_legacy":
                updated = ObjectiveSettings.delta_q_squared_sigma_min_legacy(
                    motion_weight=float(values[0]),
                    acceleration_weight=float(values[1]),
                    sigma_min_weight=float(values[2]),
                    length_scale_m=(
                        self.objective_settings.sigma_min_length_scale_m
                    ),
                )
            else:
                config = self._conditioning_config
                updated = (
                    ObjectiveSettings
                    .delta_q_squared_conditioning_safeguard(
                        motion_weight=float(values[0]),
                        acceleration_weight=float(values[1]),
                        conditioning_weight=float(values[2]),
                        eta_low=config.eta_low,
                        eta_high=config.eta_high,
                        sigma_epsilon=config.sigma_epsilon,
                        finite_difference_relative_step=(
                            config.finite_difference_relative_step
                        ),
                    )
                )
                self._conditioning_config = updated.conditioning
        if profile != self._loss_profile or updated != self.objective_settings:
            self.objective_settings = updated
            self._loss_profile = profile
            self._consecutive_failures = 0
            self._apply_profile_hessian_mode()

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
    def _project_to_constraint_tangent(
        vector: np.ndarray,
        rows: np.ndarray,
    ) -> np.ndarray:
        """Project a joint-space vector into the local hard-constraint tangent."""
        if rows.size == 0:
            return vector.copy()
        _, singular_values, vh = np.linalg.svd(rows, full_matrices=True)
        tolerance = (
            max(rows.shape) * np.finfo(float).eps * singular_values[0]
            if singular_values.size else 0.0
        )
        rank = int(np.count_nonzero(singular_values > tolerance))
        nullspace = vh[rank:].T
        if nullspace.size == 0:
            return np.zeros_like(vector)
        return nullspace @ (nullspace.T @ vector)

    @staticmethod
    def _component_norm_diagnostics(
        components: dict[str, np.ndarray],
        tangent_rows: np.ndarray,
    ) -> tuple[dict[str, float], dict[str, float], float, float]:
        raw = {name: float(np.linalg.norm(value)) for name, value in components.items()}
        projected_vectors = {
            name: ConstrainedSQPIK._project_to_constraint_tangent(
                value, tangent_rows,
            )
            for name, value in components.items()
        }
        tangent = {
            name: float(np.linalg.norm(value))
            for name, value in projected_vectors.items()
        }

        def cancellation(vectors: dict[str, np.ndarray]) -> float:
            denominator = sum(float(np.linalg.norm(value)) for value in vectors.values())
            if denominator <= 1.0e-15:
                return 1.0
            return float(np.linalg.norm(sum(vectors.values()))) / denominator

        return raw, tangent, cancellation(components), cancellation(projected_vectors)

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

    def _prepare_single_step_nlp(
        self,
        data: mujoco.MjData,
        target: TargetPose,
        active_dofs: np.ndarray,
        tolerance_rotation: np.ndarray | None = None,
        rotation_release_step: RotationReleaseStep | None = None,
    ) -> _SingleStepNLP:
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

        return _SingleStepNLP(
            seed=seed,
            last_command=last_command,
            previous=previous,
            previous2=previous2,
            tasks=tasks,
            chart_rotation=chart_rotation,
            objective=objective,
            constraint_evaluation=constraint_evaluation,
        )

    def evaluate_ipopt_candidate(
        self,
        data: mujoco.MjData,
        target: TargetPose,
        active_dofs: np.ndarray,
        tolerance_rotation: np.ndarray | None = None,
        rotation_release_step: RotationReleaseStep | None = None,
        *,
        settings: IpoptSettings | None = None,
    ) -> IpoptResult:
        """Evaluate an IPOPT candidate without mutating controller state.

        This diagnostic path neither publishes a command nor updates motion
        history, warm starts, or failure counters. It uses the maintained
        pre-SQP reference and cumulative-release problem definition.
        """

        from ..ipopt import IpoptAdapter, IpoptSettings

        problem = self._prepare_single_step_nlp(
            data,
            target,
            active_dofs,
            tolerance_rotation,
            rotation_release_step,
        )
        adapter = IpoptAdapter(
            IpoptSettings() if settings is None else settings,
        )
        return adapter.solve(
            lambda q: float(problem.objective.evaluate(q)),
            lambda q: problem.objective.gradient(
                q,
                self.solver.settings.derivative_epsilon,
                self.handles.joint_lower,
                self.handles.joint_upper,
                self.solver.settings.expensive_gradient_refresh_rad,
            ),
            lambda q: problem.constraint_evaluation(q)[0],
            lambda q, _values: problem.constraint_evaluation(q)[1],
            problem.seed,
            self.handles.joint_lower,
            self.handles.joint_upper,
            position_tolerance=self.solver.settings.position_tolerance,
            rotation_tolerance=self.solver.settings.rotation_tolerance,
            inequality_tolerance=self.solver.settings.inequality_tolerance,
        )

    def solve(
        self,
        data: mujoco.MjData,
        target: TargetPose,
        active_dofs: np.ndarray,
        tolerance_rotation: np.ndarray | None = None,
        rotation_release_step: RotationReleaseStep | None = None,
        *,
        backend: str = "constrained_sqp",
        ipopt_settings: IpoptSettings | None = None,
    ) -> tuple[np.ndarray, ConstrainedSQPDiagnostics]:
        """Solve and publish one command through the selected NLP backend.

        Both backends share problem construction, nonlinear acceptance,
        temporal-history updates, failed-step hold behavior, and diagnostics.
        ``constrained_sqp`` preserves the original project solver verbatim;
        ``ipopt`` selects the optional cyipopt adapter.
        """
        if backend not in ("constrained_sqp", "ipopt"):
            raise ValueError(f"Unknown constrained optimizer backend: {backend}")
        problem = self._prepare_single_step_nlp(
            data,
            target,
            active_dofs,
            tolerance_rotation,
            rotation_release_step,
        )
        seed = problem.seed
        last_command = problem.last_command
        previous = problem.previous
        previous2 = problem.previous2
        tasks = problem.tasks
        chart_rotation = problem.chart_rotation
        objective = problem.objective
        constraint_evaluation = problem.constraint_evaluation

        objective_gradient = lambda q: objective.gradient(
            q,
            self.solver.settings.derivative_epsilon,
            self.handles.joint_lower,
            self.handles.joint_upper,
            self.solver.settings.expensive_gradient_refresh_rad,
        )
        if backend == "constrained_sqp":
            result = self.solver.solve(
                objective.evaluate,
                lambda q: constraint_evaluation(q)[0],
                seed,
                self.handles.joint_lower,
                self.handles.joint_upper,
                lambda q, _values: constraint_evaluation(q)[1],
                objective_gradient,
                elastic_phase_one=self.solver.settings.elastic_phase_one,
            )
            publishable = _is_publishable_result(result)
        else:
            from ..ipopt import IpoptAdapter, IpoptSettings

            ipopt_result = IpoptAdapter(
                IpoptSettings() if ipopt_settings is None else ipopt_settings,
            ).solve(
                lambda q: float(objective.evaluate(q)),
                objective_gradient,
                lambda q: constraint_evaluation(q)[0],
                lambda q, _values: constraint_evaluation(q)[1],
                seed,
                self.handles.joint_lower,
                self.handles.joint_upper,
                position_tolerance=self.solver.settings.position_tolerance,
                rotation_tolerance=self.solver.settings.rotation_tolerance,
                inequality_tolerance=self.solver.settings.inequality_tolerance,
            )
            ipopt_cost, ipopt_parts = objective.evaluate(
                ipopt_result.q, include_breakdown=True,
            )
            result = SQPSolverResult(
                q=ipopt_result.q,
                cost=float(ipopt_cost),
                iterations=ipopt_result.iterations,
                qp_iterations=0,
                optimality=ipopt_result.optimality,
                elapsed_ms=ipopt_result.elapsed_ms,
                converged=ipopt_result.solver_succeeded,
                feasible=ipopt_result.validation.feasible,
                status=f"ipopt: {ipopt_result.status}",
                constraints=ipopt_result.constraints,
                task_costs=ipopt_parts,
            )
            publishable = bool(
                ipopt_result.status_code in (0, 1, -1, -4)
                and ipopt_result.validation.feasible
            )
        # Commit only a nonlinear-feasible result with an explicitly accepted
        # termination. Algorithmic, numerical, and unknown failures may leave
        # a feasible intermediate iterate, but never publish it.
        self._consecutive_failures = (
            0 if publishable else self._consecutive_failures + 1
        )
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
        condition = objective.conditioning_metrics(command_state)
        condition_penalty = objective.conditioning_penalty(command_state)
        condition_activation = objective.conditioning_activation(
            command_state,
        )
        condition_region = objective.conditioning_region(command_state)
        component_gradients = {
            "delta_q_squared": (
                2.0 * objective.settings.squared_delta_q_weight
                * (command - last_command)
            ),
            "acceleration_squared": (
                2.0 * objective.settings.squared_acceleration_weight
                * (command - 2.0 * last_command + previous)
            ),
            "conditioning": objective.conditioning_gradient(
                command,
                self.handles.joint_lower,
                self.handles.joint_upper,
                current_metrics=condition,
            ),
        }
        _, command_jacobians = constraint_evaluation(command)
        equality_rows, inequality_rows = command_jacobians
        active_tolerance = max(
            10.0 * self.solver.settings.inequality_tolerance,
            1.0e-6,
        )
        active = command_constraints.inequality <= active_tolerance
        tangent_rows = equality_rows
        if np.any(active):
            tangent_rows = np.vstack((
                equality_rows,
                inequality_rows[active],
            ))
        (
            gradient_norms,
            tangent_gradient_norms,
            gradient_cancellation,
            tangent_gradient_cancellation,
        ) = self._component_norm_diagnostics(
            component_gradients,
            tangent_rows,
        )
        gradient_consistency = None
        diagnostic_condition = None
        if (
            self.diagnose_conditioning_gradient
            and objective.settings.conditioning.enabled
        ):
            diagnostic_state = self.kinematics.evaluate(
                result.q,
                include_manipulability=False,
                include_link_points=False,
            )
            diagnostic_condition = objective.conditioning_metrics(
                diagnostic_state
            )
            gradient_consistency = objective.conditioning_gradient_consistency(
                result.q,
                self.handles.joint_lower,
                self.handles.joint_upper,
            )
        diagnostics = ConstrainedSQPDiagnostics(
            sigma_min_raw=condition.sigma_min_raw,
            sigma_min_normalized=condition.sigma_min_normalized,
            sigma_max_normalized=condition.sigma_max_normalized,
            sigma_min_gap_normalized=condition.sigma_min_gap_normalized,
            inverse_condition_index=condition.inverse_condition_index,
            conditioning_enabled=bool(
                objective.settings.conditioning.enabled
            ),
            conditioning_eta_low=float(
                objective.settings.conditioning.eta_low
            ),
            conditioning_eta_high=float(
                objective.settings.conditioning.eta_high
            ),
            conditioning_penalty=condition_penalty,
            conditioning_activation=condition_activation,
            conditioning_region=condition_region,
            conditioning_active=bool(
                objective.settings.conditioning.enabled
                and condition.inverse_condition_index
                < objective.settings.conditioning.eta_high
            ),
            manipulability=command_state.manipulability,
            nullspace_speed=0.0,
            cost=float(command_cost),
            iterations=result.iterations,
            qp_iterations=result.qp_iterations,
            optimality=result.optimality,
            elapsed_ms=result.elapsed_ms,
            task_costs=command_parts,
            task_penalties=objective.penalty_breakdown(command_parts),
            objective_gradient_norms=gradient_norms,
            objective_tangent_gradient_norms=tangent_gradient_norms,
            objective_gradient_cancellation_ratio=gradient_cancellation,
            objective_tangent_gradient_cancellation_ratio=(
                tangent_gradient_cancellation
            ),
            feasible=publishable,
            converged=result.converged,
            position_residual=command_constraints.position_residual,
            strict_rotation_residual=command_constraints.rotation_residual,
            effective_constraint_violation=(
                command_constraints.inequality_violation
            ),
            status=result.status,
            consecutive_failures=self._consecutive_failures,
            conditioning_gradient_norm=(
                None if gradient_consistency is None
                else gradient_consistency.gradient_norm
            ),
            conditioning_gradient_relative_error_half_step=(
                None if gradient_consistency is None
                else gradient_consistency.relative_error_half_step
            ),
            conditioning_gradient_relative_error_double_step=(
                None if gradient_consistency is None
                else gradient_consistency.relative_error_double_step
            ),
            conditioning_gradient_cosine_half_step=(
                None if gradient_consistency is None
                else gradient_consistency.cosine_half_step
            ),
            conditioning_gradient_cosine_double_step=(
                None if gradient_consistency is None
                else gradient_consistency.cosine_double_step
            ),
            conditioning_diagnostic_inverse_condition_index=(
                None if diagnostic_condition is None
                else diagnostic_condition.inverse_condition_index
            ),
            conditioning_diagnostic_sigma_min_gap_normalized=(
                None if diagnostic_condition is None
                else diagnostic_condition.sigma_min_gap_normalized
            ),
            release_loss_multiplier=objective.release_loss_multiplier,
            stage_relative_tolerance_release_rad=None if release_candidate is None else release_candidate.stage_relative_tolerance_release_rad,
            stage_relative_rotation_error_rad=None if release_candidate is None else release_candidate.stage_relative_error_fixed_xyz_rad,
            incremental_release_rad=None if release_candidate is None else release_candidate.incremental_release_rad,
            predicted_tolerance_violation_rad=None if release_candidate is None else release_candidate.predicted_tolerance_violation_rad,
            controller_mode=("sqp" if backend == "constrained_sqp" else "ipopt"),
        )
        return command, diagnostics
