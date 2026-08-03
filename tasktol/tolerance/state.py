from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..control.ranged_ik.types import AxisTask, TaskKind
from ..geometry import (
    rotation_error_in_frame,
    rotation_matrix,
    rotation_vector,
)


DEFAULT_ROTATION_TOLERANCE_RAD = np.radians((30.0, 30.0, 45.0))
DEFAULT_STAGE_RANGED = np.array((
    (False, False, False),
    (False, False, False),
    (False, False, False),
    (False, False, False),
), dtype=bool)
DEFAULT_STAGE_LIMITS_DEG = np.tile(np.array((30.0, 30.0, 45.0)), (4, 1))
ROTATION_STAGE_COUNT = 4
PREGRASP_STAGE = 0
GRASP_STAGE = 1
POSTGRASP_STAGE = 2
RELEASE_STAGE = 3
STRICT_ROTATION_STAGES = (GRASP_STAGE, RELEASE_STAGE)

# At 10 Hz a full-speed keyboard command is 4.5 deg per planner step. These
# normalized thresholds also work for continuous VLA actions below full scale.
_NOMINAL_ACTION_STEP_RAD = np.radians(4.5)
_SIGNAL_TIME_CONSTANT_S = 0.35
_CONFIDENCE_ATTACK_S = 0.25
_CONFIDENCE_RELEASE_S = 0.80
_ACTIVITY_LOW = 0.05 * _NOMINAL_ACTION_STEP_RAD
_ACTIVITY_HIGH = 0.35 * _NOMINAL_ACTION_STEP_RAD
_INSTANT_PREFERENCE_FLOOR = 0.15


def counterfactual_release_target(
    planned_rotation: np.ndarray,
    ranged_rotation: np.ndarray,
    specific_rotation: np.ndarray,
    tolerance_frame: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply only this cycle's Ranged-vs-Specific rotation to the plan."""
    planned = np.asarray(planned_rotation, dtype=float)
    ranged = np.asarray(ranged_rotation, dtype=float)
    specific = np.asarray(specific_rotation, dtype=float)
    frame = np.asarray(tolerance_frame, dtype=float)
    if any(matrix.shape != (3, 3) for matrix in (
        planned, ranged, specific, frame,
    )):
        raise ValueError("Counterfactual rotations must be 3x3 matrices")
    release_world = ranged @ specific.T
    return (
        release_world @ planned,
        frame.T @ rotation_vector(release_world),
    )


def projected_release_target(
    planned_rotation: np.ndarray,
    optimized_rotation: np.ndarray,
    tolerance_frame: np.ndarray,
    ranged_axes: np.ndarray,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project an optimized pose onto only the currently released axes.

    Full-space controllers already enforce the remaining rotational axes as
    hard constraints, so their optimized pose is the best available
    instantaneous release target.  Explicit projection prevents small hard
    constraint residuals from being baked into the next strict stage.
    """
    planned = np.asarray(planned_rotation, dtype=float)
    optimized = np.asarray(optimized_rotation, dtype=float)
    frame = np.asarray(tolerance_frame, dtype=float)
    ranged = np.asarray(ranged_axes, dtype=bool)
    if (
        planned.shape != (3, 3)
        or optimized.shape != (3, 3)
        or frame.shape != (3, 3)
        or ranged.shape != (3,)
    ):
        raise ValueError("Invalid projected release state")
    release = rotation_error_in_frame(optimized, planned, frame)
    release[~ranged] = 0.0
    if lower is not None or upper is not None:
        if lower is None or upper is None:
            raise ValueError("Projected release bounds must be supplied together")
        lower_array = np.asarray(lower, dtype=float)
        upper_array = np.asarray(upper, dtype=float)
        if lower_array.shape != (3,) or upper_array.shape != (3,):
            raise ValueError("Projected release bounds must contain three axes")
        release[ranged] = np.clip(
            release[ranged], lower_array[ranged], upper_array[ranged],
        )
    return rotation_matrix(frame @ release) @ planned, release


def stage_handoff_target(
    planned_rotation: np.ndarray,
    instantaneous_rotation: np.ndarray,
    previous_ranged: np.ndarray,
    *,
    stage_changed: bool,
) -> np.ndarray:
    """Merge the last instantaneous release into the sole target at handoff."""
    planned = np.asarray(planned_rotation, dtype=float)
    instantaneous = np.asarray(instantaneous_rotation, dtype=float)
    ranged = np.asarray(previous_ranged, dtype=bool)
    if (
        planned.shape != (3, 3)
        or instantaneous.shape != (3, 3)
        or ranged.shape != (3,)
    ):
        raise ValueError("Invalid stage handoff state")
    if stage_changed and np.any(ranged):
        return instantaneous.copy()
    return planned.copy()


@dataclass
class RotationalToleranceState:
    """Independent rotational goal, coordinate frame and symmetric bounds."""

    limits: np.ndarray = field(default_factory=lambda: DEFAULT_ROTATION_TOLERANCE_RAD.copy())
    ranged: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=bool))
    target: np.ndarray = field(default_factory=lambda: np.eye(3))
    frame: np.ndarray = field(default_factory=lambda: np.eye(3))
    active_stage: int = 0
    _intent_signed: np.ndarray = field(default_factory=lambda: np.zeros((ROTATION_STAGE_COUNT, 3)), init=False, repr=False)
    _intent_magnitude: np.ndarray = field(default_factory=lambda: np.zeros((ROTATION_STAGE_COUNT, 3)), init=False, repr=False)
    _intent_confidence: np.ndarray = field(default_factory=lambda: np.zeros((ROTATION_STAGE_COUNT, 3)), init=False, repr=False)
    _instant_activity: np.ndarray = field(default_factory=lambda: np.zeros((ROTATION_STAGE_COUNT, 3)), init=False, repr=False)
    _instant_action: np.ndarray = field(default_factory=lambda: np.zeros((ROTATION_STAGE_COUNT, 3)), init=False, repr=False)
    _stage_targets: np.ndarray = field(default_factory=lambda: np.tile(np.eye(3), (ROTATION_STAGE_COUNT, 1, 1)), init=False, repr=False)
    _stage_frames: np.ndarray = field(default_factory=lambda: np.tile(np.eye(3), (ROTATION_STAGE_COUNT, 1, 1)), init=False, repr=False)
    _postgrasp_error_bias: np.ndarray = field(default_factory=lambda: np.zeros(3), init=False, repr=False)
    _postgrasp_bias_captured: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.limits = np.asarray(self.limits, dtype=float).copy()
        self.ranged = np.asarray(self.ranged, dtype=bool).copy()
        self.target = np.asarray(self.target, dtype=float).copy()
        self.frame = np.asarray(self.frame, dtype=float).copy()
        if (
            self.limits.shape != (3,) or self.ranged.shape != (3,)
            or self.target.shape != (3, 3) or self.frame.shape != (3, 3)
        ):
            raise ValueError("Invalid rotational tolerance state shape.")
        if not 0 <= self.active_stage < ROTATION_STAGE_COUNT:
            raise ValueError("Active tolerance stage is out of range.")
        self._stage_targets[:] = self.target
        self._stage_frames[:] = self.frame

    def configure_stage(
        self,
        stage: int,
        target: np.ndarray,
        frame: np.ndarray,
        limits: np.ndarray,
        *,
        preserve_postgrasp_bias: bool = False,
    ) -> None:
        """Activate one stage and adopt its goal, axes and tolerances.

        Changing either its goal or axes resets that stage's intent filter.
        Boundary state is always recomputed as actual-minus-goal error and
        expressed along the independent tolerance-frame axes.
        """
        if not 0 <= stage < ROTATION_STAGE_COUNT:
            raise IndexError("Tolerance stage is out of range.")
        target = np.asarray(target, dtype=float)
        frame = np.asarray(frame, dtype=float)
        limits = np.asarray(limits, dtype=float)
        if target.shape != (3, 3) or frame.shape != (3, 3) or limits.shape != (3,):
            raise ValueError("Invalid stage tolerance configuration shape.")
        coordinates_changed = (
            not np.allclose(target, self._stage_targets[stage], atol=1e-10)
            or not np.allclose(frame, self._stage_frames[stage], atol=1e-10)
        )
        if coordinates_changed:
            self._stage_targets[stage] = target
            self._stage_frames[stage] = frame
            self._intent_signed[stage] = 0.0
            self._intent_magnitude[stage] = 0.0
            self._intent_confidence[stage] = 0.0
            self._instant_activity[stage] = 0.0
            self._instant_action[stage] = 0.0
            # A recorded Post-grasp offset belongs to one exact goal/frame
            # pair. Editing either coordinate system invalidates it.
            if stage == POSTGRASP_STAGE and not preserve_postgrasp_bias:
                self.clear_postgrasp_bias()
        self.active_stage = stage
        self.target = target.copy()
        self.frame = frame.copy()
        self.limits = limits.copy()

    def actual_tolerance(
        self,
        current_rotation: np.ndarray,
        target_rotation: np.ndarray | None = None,
    ) -> np.ndarray:
        """Actual-minus-target rotation error in the independent frame."""
        current_rotation = np.asarray(current_rotation, dtype=float)
        if current_rotation.shape != (3, 3):
            raise ValueError("Current EE rotation must be a 3x3 matrix.")
        goal = (
            self.target
            if target_rotation is None
            else np.asarray(target_rotation, dtype=float)
        )
        if goal.shape != (3, 3):
            raise ValueError("Target EE rotation must be a 3x3 matrix.")
        return rotation_error_in_frame(current_rotation, goal, self.frame)

    def target_error(
        self,
        current_rotation: np.ndarray,
        target_rotation: np.ndarray | None = None,
    ) -> np.ndarray:
        """Target-minus-actual error for telemetry and recorded statistics."""
        return -self.actual_tolerance(current_rotation, target_rotation)

    @property
    def postgrasp_error_bias(self) -> np.ndarray:
        """Fixed post-grasp boundary offset in tolerance coordinates."""
        return self._postgrasp_error_bias.copy()

    @property
    def postgrasp_bias_active(self) -> bool:
        return (
            self.active_stage == POSTGRASP_STAGE
            and self._postgrasp_bias_captured
        )

    def clear_postgrasp_bias(self) -> None:
        """Start a new grasp subtask without an inherited post-grasp offset."""
        self._postgrasp_error_bias[:] = 0.0
        self._postgrasp_bias_captured = False

    def handle_phase_transition(
        self,
        previous_stage: int,
        new_stage: int,
        current_rotation: np.ndarray,
        target_rotation: np.ndarray | None = None,
    ) -> None:
        """Capture once after grasp and reset only after release completes.

        The bias does not alter the commanded orientation or add an objective
        term. It only changes the error coordinate used to choose the live
        one-/two-sided ranged interval. It remains fixed through release and
        is cleared on Release -> Pre-grasp, i.e. after release is complete.
        """
        if not 0 <= previous_stage < ROTATION_STAGE_COUNT:
            raise IndexError("Previous tolerance stage is out of range.")
        if not 0 <= new_stage < ROTATION_STAGE_COUNT:
            raise IndexError("New tolerance stage is out of range.")
        if previous_stage == RELEASE_STAGE and new_stage == PREGRASP_STAGE:
            self.clear_postgrasp_bias()
        elif (
            previous_stage == GRASP_STAGE
            and new_stage == POSTGRASP_STAGE
            and not self._postgrasp_bias_captured
        ):
            self._postgrasp_error_bias = self.actual_tolerance(
                current_rotation, target_rotation,
            )
            self._postgrasp_bias_captured = True

    def boundary_tolerance(
        self,
        current_rotation: np.ndarray,
        target_rotation: np.ndarray | None = None,
    ) -> np.ndarray:
        """Error used only for live ranged-boundary construction."""
        actual = self.actual_tolerance(current_rotation, target_rotation)
        if self.postgrasp_bias_active:
            actual = actual - self._postgrasp_error_bias
        return actual

    def bias_adjusted_target_error(
        self,
        current_rotation: np.ndarray,
        target_rotation: np.ndarray | None = None,
    ) -> np.ndarray:
        """Target-minus-actual telemetry after removing captured bias.

        ``boundary_tolerance`` deliberately retains the controller's
        actual-minus-target coordinate. This method exposes its exact inverse
        for human-facing statistics, where a positive unmet target command
        should be displayed as positive.
        """
        return -self.boundary_tolerance(current_rotation, target_rotation)

    @staticmethod
    def _smoothstep(value: np.ndarray, lower: float, upper: float) -> np.ndarray:
        scaled = np.clip((value - lower) / (upper - lower), 0.0, 1.0)
        return scaled * scaled * (3.0 - 2.0 * scaled)

    @property
    def intent_confidence(self) -> np.ndarray:
        return self._intent_confidence[self.active_stage].copy()

    @property
    def intent_preference(self) -> np.ndarray:
        # A fresh non-zero command receives an immediate but deliberately weak
        # response; only sustained coherent intent approaches full preference.
        return np.maximum(
            _INSTANT_PREFERENCE_FLOOR * self._instant_activity[self.active_stage],
            self._intent_confidence[self.active_stage],
        )

    def reset_intent(self) -> None:
        self._intent_signed.fill(0.0)
        self._intent_magnitude.fill(0.0)
        self._intent_confidence.fill(0.0)
        self._instant_activity.fill(0.0)
        self._instant_action.fill(0.0)

    def update_intent(
        self,
        rotation_action: np.ndarray,
        target_rotation: np.ndarray,
        rotation_in_base: bool,
        dt: float,
    ) -> None:
        """Update VLA intent memory and its unfiltered nominal rotation step."""
        action = np.asarray(rotation_action, dtype=float)
        if action.shape != (3,) or dt <= 0.0:
            raise ValueError("Rotation intent requires a 3-vector and positive dt.")
        # Convert the action vector from its selected command frame to world,
        # then into the fixed tolerance frame used by the ranged coordinates.
        action_world = action if rotation_in_base else np.asarray(target_rotation, dtype=float) @ action
        action_tolerance = self.frame.T @ action_world

        signal_alpha = 1.0 - np.exp(-dt / _SIGNAL_TIME_CONSTANT_S)
        for stage in range(ROTATION_STAGE_COUNT):
            sample = action_tolerance if stage == self.active_stage else np.zeros(3)
            self._instant_action[stage] = sample
            self._intent_signed[stage] += signal_alpha * (sample - self._intent_signed[stage])
            self._intent_magnitude[stage] += signal_alpha * (np.abs(sample) - self._intent_magnitude[stage])
            activity = self._smoothstep(self._intent_magnitude[stage], _ACTIVITY_LOW, _ACTIVITY_HIGH)
            coherence = np.divide(
                np.abs(self._intent_signed[stage]),
                self._intent_magnitude[stage],
                out=np.zeros(3),
                where=self._intent_magnitude[stage] > 1e-12,
            )
            raw_confidence = activity * np.clip(coherence, 0.0, 1.0)
            rising = raw_confidence > self._intent_confidence[stage]
            alpha = np.where(
                rising,
                1.0 - np.exp(-dt / _CONFIDENCE_ATTACK_S),
                1.0 - np.exp(-dt / _CONFIDENCE_RELEASE_S),
            )
            self._intent_confidence[stage] += alpha * (raw_confidence - self._intent_confidence[stage])
            self._instant_activity[stage] = self._smoothstep(np.abs(sample), _ACTIVITY_LOW, _ACTIVITY_HIGH)

    def task(
        self,
        axis: int,
        current_rotation: np.ndarray,
        target_rotation: np.ndarray | None = None,
        reference_rotation: np.ndarray | None = None,
    ) -> AxisTask:
        if self.active_stage in STRICT_ROTATION_STAGES:
            return AxisTask(TaskKind.SPECIFIC, goal=0.0)
        if self.ranged[axis]:
            # Boundary availability is determined from the projected expected
            # pose. Measured FK feedback never enters the command integrator.
            actual = self.boundary_tolerance(
                current_rotation, target_rotation,
            )
            value = float(actual[axis])
            nominal_value = float(self.actual_tolerance(
                current_rotation, target_rotation,
            )[axis])
            # ``target_rotation`` is already the previous projected expected
            # pose advanced by this cycle's unfiltered VLA increment. In the
            # live path ``previous_reference`` is therefore the same pose and
            # the minimum-intervention candidate error is exactly zero.
            previous_reference = (
                current_rotation
                if reference_rotation is None
                else np.asarray(reference_rotation, dtype=float)
            )
            if previous_reference.shape != (3, 3):
                raise ValueError("Previous rotation reference must be 3x3.")
            reference_value = float(self.actual_tolerance(
                previous_reference, target_rotation,
            )[axis])
            # RangedIK optimizes candidate-minus-current-expected error,
            # whereas tolerance membership uses the fixed stage target.
            # Construct the fixed-target interval first, then translate it
            # into the optimizer's nominal-error coordinate.
            fixed_boundary_value = float(self.boundary_tolerance(
                current_rotation,
            )[axis])
            fixed_value = float(self.actual_tolerance(
                current_rotation,
            )[axis])
            fixed_center = fixed_value - fixed_boundary_value
            nominal_from_fixed = nominal_value - fixed_value
            limit = float(self.limits[axis])
            if value > limit:
                # A numerical overshoot must not trigger an abrupt recovery
                # task.  It may stay where it is or move back toward the
                # admissible interval, but it may not worsen the overshoot.
                # Keep a finite, practically one-sided span so the ordinary
                # RangedIK swamp loss can represent it without a special
                # high-gain wall or an infinity-specific objective branch.
                lower, upper = -2.0 * limit, 0.0
            elif value < -limit:
                lower, upper = 0.0, 2.0 * limit
            else:
                # Convert the fixed task tolerance into this cycle's scalar
                # step tolerance before invoking RangedIK.  The optimiser is
                # deliberately unaware of the actual/task coordinates:
                # at +29 deg in a +/-30 deg task it simply receives
                # [-59 deg, +1 deg], and at the upper boundary [-60 deg, 0].
                lower = -limit - value
                upper = limit - value
                # RangedIK's pose error is already relative to the expected
                # target. It must not subtract ``value`` a
                # second time, which formerly created an effective tau/2 wall.
            if fixed_boundary_value > limit:
                fixed_lower = fixed_center - limit
                fixed_upper = fixed_value
            elif fixed_boundary_value < -limit:
                fixed_lower = fixed_value
                fixed_upper = fixed_center + limit
            else:
                fixed_lower = fixed_center - limit
                fixed_upper = fixed_center + limit
            absolute_lower = fixed_lower + nominal_from_fixed
            absolute_upper = fixed_upper + nominal_from_fixed
            instantaneous_release_goal = float(np.clip(
                reference_value,
                absolute_lower,
                absolute_upper,
            ))
            at_fixed_boundary = (
                abs(fixed_boundary_value) >= limit - 1e-6
            )
            instantaneous_activity = float(
                self._instant_activity[self.active_stage, axis]
            )
            preference_weight = float(self.intent_preference[axis])
            if at_fixed_boundary:
                # Hold only this rotational coordinate strongly at/outside its
                # fixed-stage bound. Joint-space translation and null-space
                # motion remain available to the optimizer.
                instantaneous_activity = 1.0
                preference_weight = 1.0
            return AxisTask(
                TaskKind.FLAT_RANGE,
                lower=lower,
                upper=upper,
                # The residual is relative to the current expected pose, which
                # already contains both the previous legal tolerance projection
                # and this cycle's VLA increment.
                preference_goal=0.0,
                instantaneous_release_goal=instantaneous_release_goal,
                preference_weight=preference_weight,
                instantaneous_activity=instantaneous_activity,
                absolute_lower=absolute_lower,
                absolute_upper=absolute_upper,
            )
        return AxisTask(TaskKind.SPECIFIC, goal=0.0)

    def error(self, current_rotation: np.ndarray, target_rotation: np.ndarray) -> np.ndarray:
        """Return current-minus-target rotation error in this stage's frame."""
        return rotation_error_in_frame(current_rotation, target_rotation, self.frame)

    def apply_increment(
        self,
        target_rotation: np.ndarray,
        rotation_action: np.ndarray,
        rotation_in_base: bool,
    ) -> np.ndarray:
        """Update the target rotation in the selected base or tool frame."""
        increment = rotation_matrix(np.asarray(rotation_action, dtype=float))
        return increment @ target_rotation if rotation_in_base else target_rotation @ increment

    def reconcile_modes(
        self,
        target_rotation: np.ndarray,
        active_rotations: np.ndarray,
        toggled_axes: tuple[int, ...],
    ) -> np.ndarray:
        """Change Specific/Ranged modes without changing the nominal target."""
        active_rotations = np.asarray(active_rotations, dtype=bool)
        for axis in toggled_axes:
            if not 0 <= axis < 3:
                raise IndexError("Rotational axis must be in [0, 2].")
        self.ranged = ~active_rotations
        return np.asarray(target_rotation, dtype=float).copy()
