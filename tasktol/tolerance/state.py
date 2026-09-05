from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable

import numpy as np

from ..control.ranged_ik.types import AxisTask, TaskKind
from ..geometry import (
    fixed_xyz_rotation_angles,
    rotation_error_in_frame,
    rotation_matrix,
    rotation_tolerance_coordinates,
)
from .projection import projected_release_target, stage_handoff_target


DEFAULT_ROTATION_TOLERANCE_RAD = np.radians((30.0, 30.0, 30.0))
DEFAULT_STAGE_RANGED = np.array((
    (False, False, False),
    (False, False, False),
    (False, False, False),
    (False, False, False),
), dtype=bool)
DEFAULT_STAGE_LIMITS_DEG = np.tile(np.array((30.0, 30.0, 30.0)), (4, 1))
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


ORIENTATION_REFERENCE_BASELINE = "baseline"
ORIENTATION_REFERENCE_SHADOW = "zero_tolerance_shadow"
ORIENTATION_REFERENCE_MODES = frozenset((
    ORIENTATION_REFERENCE_BASELINE,
    ORIENTATION_REFERENCE_SHADOW,
))


@dataclass(frozen=True)
class ShadowOrientationDiagnostics:
    """One step of historical tolerance-bias projection telemetry."""

    raw_bias_tolerance_frame: np.ndarray
    kept_bias_tolerance_frame: np.ndarray
    corrected_bias_tolerance_frame: np.ndarray
    non_tolerance_residual_rad: float
    anchor_reset: bool


def project_historical_tolerance_bias(
    raw_rotation: np.ndarray,
    shadow_rotation: np.ndarray,
    stage_target_rotation: np.ndarray,
    tolerance_frame: np.ndarray,
    ranged_axes: np.ndarray,
) -> tuple[np.ndarray, ShadowOrientationDiagnostics]:
    """Remove only non-tolerant components of propagated SQP history.

    Raw and zero-tolerance shadow proposals are decomposed in the same ordered
    XYZ chart about the fixed stage target. Released coordinates retain the
    optimized history; locked coordinates come from the VLA-only shadow.
    """
    raw = np.asarray(raw_rotation, dtype=float)
    shadow = np.asarray(shadow_rotation, dtype=float)
    stage_target = np.asarray(stage_target_rotation, dtype=float)
    frame = np.asarray(tolerance_frame, dtype=float)
    mask = np.asarray(ranged_axes, dtype=bool)
    if (
        raw.shape != (3, 3)
        or shadow.shape != (3, 3)
        or stage_target.shape != (3, 3)
        or frame.shape != (3, 3)
        or mask.shape != (3,)
        or not np.all(np.isfinite(raw))
        or not np.all(np.isfinite(shadow))
        or not np.all(np.isfinite(stage_target))
        or not np.all(np.isfinite(frame))
    ):
        raise ValueError("Invalid zero-tolerance shadow projection state")

    raw_coordinates = rotation_tolerance_coordinates(
        raw, stage_target, frame,
    )
    shadow_coordinates = rotation_tolerance_coordinates(
        shadow, stage_target, frame,
    )
    corrected, corrected_bias_coordinates = projected_release_target(
        shadow,
        raw,
        frame,
        mask,
        reference_rotation=stage_target,
    )
    raw_bias_coordinates = raw_coordinates - shadow_coordinates
    residual = (
        float(np.max(np.abs(corrected_bias_coordinates[~mask])))
        if np.any(~mask) else 0.0
    )
    # This is an invariant of the mask-only reconstruction, not a tolerance
    # magnitude check. Keep it explicit so any frame/order regression is seen
    # at the reference boundary before it reaches SQP.
    if residual > 1.0e-9:
        raise AssertionError(
            "Zero-tolerance shadow retained a non-tolerance component: "
            f"{residual:.3e} rad",
        )
    return corrected, ShadowOrientationDiagnostics(
        raw_bias_tolerance_frame=raw_bias_coordinates.copy(),
        kept_bias_tolerance_frame=corrected_bias_coordinates.copy(),
        corrected_bias_tolerance_frame=corrected_bias_coordinates.copy(),
        non_tolerance_residual_rad=residual,
        anchor_reset=False,
    )


@dataclass
class ZeroToleranceOrientationState:
    """Propagate the optimized reference without tolerance-history leakage."""

    shadow_rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    _initialized: bool = field(default=False, init=False, repr=False)
    _semantic_key: Hashable | None = field(default=None, init=False, repr=False)
    _ranged_axes: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=bool),
        init=False,
        repr=False,
    )
    _tolerance_frame: np.ndarray = field(
        default_factory=lambda: np.eye(3),
        init=False,
        repr=False,
    )
    _stage_target: np.ndarray = field(
        default_factory=lambda: np.eye(3),
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        rotation = np.asarray(self.shadow_rotation, dtype=float)
        if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
            raise ValueError("Shadow orientation must be a finite 3x3 matrix")
        self.shadow_rotation = rotation.copy()

    def reset(
        self,
        optimized_rotation: np.ndarray,
        *,
        semantic_key: Hashable,
        ranged_axes: np.ndarray,
        stage_target_rotation: np.ndarray,
        tolerance_frame: np.ndarray,
    ) -> None:
        """Anchor a new task-stage context at the optimized orientation."""
        optimized = np.asarray(optimized_rotation, dtype=float)
        mask = np.asarray(ranged_axes, dtype=bool)
        stage_target = np.asarray(stage_target_rotation, dtype=float)
        frame = np.asarray(tolerance_frame, dtype=float)
        if (
            optimized.shape != (3, 3)
            or mask.shape != (3,)
            or stage_target.shape != (3, 3)
            or frame.shape != (3, 3)
            or not np.all(np.isfinite(optimized))
            or not np.all(np.isfinite(stage_target))
            or not np.all(np.isfinite(frame))
        ):
            raise ValueError("Invalid zero-tolerance shadow anchor")
        self.shadow_rotation = optimized.copy()
        self._semantic_key = semantic_key
        self._ranged_axes = mask.copy()
        self._stage_target = stage_target.copy()
        self._tolerance_frame = frame.copy()
        self._initialized = True

    def _ensure_context(
        self,
        optimized_rotation: np.ndarray,
        *,
        semantic_key: Hashable,
        ranged_axes: np.ndarray,
        stage_target_rotation: np.ndarray,
        tolerance_frame: np.ndarray,
    ) -> bool:
        mask = np.asarray(ranged_axes, dtype=bool)
        stage_target = np.asarray(stage_target_rotation, dtype=float)
        frame = np.asarray(tolerance_frame, dtype=float)
        anchor_changed = (
            not self._initialized
            or semantic_key != self._semantic_key
            or not np.array_equal(mask, self._ranged_axes)
        )
        if anchor_changed:
            self.reset(
                optimized_rotation,
                semantic_key=semantic_key,
                ranged_axes=mask,
                stage_target_rotation=stage_target,
                tolerance_frame=frame,
            )
        else:
            # The shadow and optimized references are absolute rotations.
            # Keeping them unchanged while replacing the chart origin/frame
            # re-expresses both poses in the updated tolerance coordinates on
            # the next projection. A chart update is not a new stage anchor.
            self._stage_target = stage_target.copy()
            self._tolerance_frame = frame.copy()
        return anchor_changed

    def advance(
        self,
        optimized_rotation: np.ndarray,
        rotation_action: np.ndarray,
        stage_target_rotation: np.ndarray,
        tolerance_frame: np.ndarray,
        ranged_axes: np.ndarray,
        *,
        semantic_key: Hashable,
    ) -> tuple[np.ndarray, ShadowOrientationDiagnostics]:
        """Advance raw and shadow proposals with the same base-left action."""
        optimized = np.asarray(optimized_rotation, dtype=float)
        action = np.asarray(rotation_action, dtype=float)
        if optimized.shape != (3, 3) or action.shape != (3,):
            raise ValueError("Shadow propagation requires a 3x3 pose and 3-vector")
        anchor_reset = self._ensure_context(
            optimized,
            semantic_key=semantic_key,
            ranged_axes=ranged_axes,
            stage_target_rotation=stage_target_rotation,
            tolerance_frame=tolerance_frame,
        )
        increment = rotation_matrix(action)
        raw_proposal = increment @ optimized
        shadow_proposal = increment @ self.shadow_rotation
        corrected, diagnostics = project_historical_tolerance_bias(
            raw_proposal,
            shadow_proposal,
            stage_target_rotation,
            tolerance_frame,
            ranged_axes,
        )
        self.shadow_rotation = shadow_proposal
        return corrected, ShadowOrientationDiagnostics(
            raw_bias_tolerance_frame=(
                diagnostics.raw_bias_tolerance_frame.copy()
            ),
            kept_bias_tolerance_frame=(
                diagnostics.kept_bias_tolerance_frame.copy()
            ),
            corrected_bias_tolerance_frame=(
                diagnostics.corrected_bias_tolerance_frame.copy()
            ),
            non_tolerance_residual_rad=(
                diagnostics.non_tolerance_residual_rad
            ),
            anchor_reset=anchor_reset,
        )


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
        fixed_xyz_rotation_angles(frame.T @ release_world @ frame),
    )


@dataclass
class RotationalToleranceState:
    """Independent rotational goal, coordinate frame and symmetric bounds."""

    limits: np.ndarray = field(default_factory=lambda: DEFAULT_ROTATION_TOLERANCE_RAD.copy())
    negative_limits: np.ndarray | None = None
    positive_limits: np.ndarray | None = None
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
    _signed_limits_are_custom: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.limits = np.asarray(self.limits, dtype=float).copy()
        self._signed_limits_are_custom = bool(
            self.negative_limits is not None or self.positive_limits is not None
        )
        self.negative_limits = np.asarray(
            self.limits if self.negative_limits is None else self.negative_limits,
            dtype=float,
        ).copy()
        self.positive_limits = np.asarray(
            self.limits if self.positive_limits is None else self.positive_limits,
            dtype=float,
        ).copy()
        self.ranged = np.asarray(self.ranged, dtype=bool).copy()
        self.target = np.asarray(self.target, dtype=float).copy()
        self.frame = np.asarray(self.frame, dtype=float).copy()
        if (
            self.limits.shape != (3,)
            or self.negative_limits.shape != (3,)
            or self.positive_limits.shape != (3,)
            or self.ranged.shape != (3,)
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
        negative_limits: np.ndarray | None = None,
        positive_limits: np.ndarray | None = None,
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
        negative = np.asarray(
            limits if negative_limits is None else negative_limits,
            dtype=float,
        )
        positive = np.asarray(
            limits if positive_limits is None else positive_limits,
            dtype=float,
        )
        if target.shape != (3, 3) or frame.shape != (3, 3) or limits.shape != (3,):
            raise ValueError("Invalid stage tolerance configuration shape.")
        if (
            negative.shape != (3,)
            or positive.shape != (3,)
            or np.any(negative < 0.0)
            or np.any(positive < 0.0)
        ):
            raise ValueError("Invalid signed stage tolerance limits.")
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
        self.negative_limits = negative.copy()
        self.positive_limits = positive.copy()
        self._signed_limits_are_custom = bool(
            negative_limits is not None or positive_limits is not None
        )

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
        dt: float,
    ) -> None:
        """Update intent from a base-frame nominal rotation increment."""
        action = np.asarray(rotation_action, dtype=float)
        if action.shape != (3,) or dt <= 0.0:
            raise ValueError("Rotation intent requires a 3-vector and positive dt.")
        action_tolerance = self.frame.T @ action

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
        fixed_stage_reference = (
            self.target.copy() if np.any(self.ranged) else None
        )
        planned_coordinates = (
            self.actual_tolerance(current_rotation)
            if fixed_stage_reference is not None
            else None
        )
        if self.ranged[axis]:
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
            # Membership is always evaluated directly in the fixed stage
            # target's ordered-XYZ chart. Nominal/VLA preference remains
            # relative to this cycle's planned target, so no component-wise
            # translation between two non-commuting charts is performed.
            fixed_boundary_value = float(self.boundary_tolerance(
                current_rotation,
            )[axis])
            fixed_value = float(self.actual_tolerance(
                current_rotation,
            )[axis])
            fixed_center = fixed_value - fixed_boundary_value
            negative_limit = float(
                self.negative_limits[axis]
                if self._signed_limits_are_custom
                else self.limits[axis]
            )
            positive_limit = float(
                self.positive_limits[axis]
                if self._signed_limits_are_custom
                else self.limits[axis]
            )
            # An explicitly unbounded released axis is a genuinely free
            # optimizer dimension.  Do not approximate infinity with a large
            # Euler-angle interval: that creates artificial walls and chart
            # singularities in the experiment intended to measure natural
            # SQP release.
            if np.isposinf(negative_limit) and np.isposinf(positive_limit):
                return AxisTask(
                    TaskKind.FREE,
                    absolute_rotation_reference=fixed_stage_reference,
                )
            # A counterfactual search that fails every discrete angle
            # reports a zero signed bound.  Translating that into a
            # FLAT_RANGE with ``lower == upper == 0`` would emit two
            # linearly dependent hard inequalities (``value >= 0`` and
            # ``-value >= 0``); the SQP active-set QP rejects them with
            # ``dependent violated constraint`` and the controller stalls.
            # Collapse the task to a strict Specific goal at this cycle's
            # nominal coordinate in the same fixed-stage chart. This matches
            # the user-visible effect of clearing the ranged mask without
            # resetting the VLA command to the stage target.
            if negative_limit <= 0.0 and positive_limit <= 0.0:
                assert planned_coordinates is not None
                goal = float(planned_coordinates[axis])
                if abs(goal) <= 1.0e-12:
                    goal = 0.0
                return AxisTask(
                    TaskKind.SPECIFIC,
                    goal=goal,
                    absolute_rotation_reference=fixed_stage_reference,
                )
            if fixed_boundary_value > positive_limit:
                fixed_lower = fixed_center - negative_limit
                fixed_upper = fixed_value
            elif fixed_boundary_value < -negative_limit:
                fixed_lower = fixed_value
                fixed_upper = fixed_center + positive_limit
            else:
                fixed_lower = fixed_center - negative_limit
                fixed_upper = fixed_center + positive_limit
            absolute_lower = fixed_lower
            absolute_upper = fixed_upper
            instantaneous_release_goal = float(np.clip(
                reference_value,
                -negative_limit,
                positive_limit,
            ))
            at_fixed_boundary = (
                fixed_boundary_value >= positive_limit - 1e-6
                or fixed_boundary_value <= -negative_limit + 1e-6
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
                lower=absolute_lower,
                upper=absolute_upper,
                preference_goal=0.0,
                instantaneous_release_goal=instantaneous_release_goal,
                preference_weight=preference_weight,
                instantaneous_activity=instantaneous_activity,
                absolute_lower=absolute_lower,
                absolute_upper=absolute_upper,
                absolute_rotation_reference=fixed_stage_reference,
            )
        # In a mixed tolerance mask, locked and released coordinates must be
        # evaluated about the same fixed stage target.  Locking this axis to
        # the cycle's VLA-updated target would silently admit any current-cycle
        # command on the supposedly Specific axis (e.g. roll leakage in 011).
        if fixed_stage_reference is None:
            return AxisTask(TaskKind.SPECIFIC, goal=0.0)
        assert planned_coordinates is not None
        return AxisTask(
            TaskKind.SPECIFIC,
            goal=float(planned_coordinates[axis]),
            absolute_rotation_reference=fixed_stage_reference,
        )

    def error(self, current_rotation: np.ndarray, target_rotation: np.ndarray) -> np.ndarray:
        """Return current-minus-target rotation error in this stage's frame."""
        return rotation_error_in_frame(current_rotation, target_rotation, self.frame)

    def apply_increment(
        self,
        target_rotation: np.ndarray,
        rotation_action: np.ndarray,
    ) -> np.ndarray:
        """Left-multiply one base-frame increment onto the target."""
        increment = rotation_matrix(np.asarray(rotation_action, dtype=float))
        return increment @ target_rotation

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
