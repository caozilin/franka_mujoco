from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class TaskKind(str, Enum):
    """Paper task categories plus controller-only flat range and omission."""

    SPECIFIC = "specific"
    RANGE = "range"
    PREFERRED_RANGE = "preferred_range"
    # Controller-side per-cycle admissible interval. Unlike the paper's
    # swamp RANGE, every value inside this interval (including its endpoints)
    # has exactly zero loss.
    FLAT_RANGE = "flat_range"
    FREE = "free"


@dataclass(frozen=True)
class AxisTask:
    """One scalar Cartesian-error task; limits are expressed in error units."""

    kind: TaskKind
    goal: float = 0.0
    lower: float = -1.0
    upper: float = 1.0
    # Optional dynamic intent attraction layered on an equally-valid RANGE.
    # Zero preserves the paper's unmodified ranged-goal task exactly.
    preference_goal: float = 0.0
    preference_weight: float = 0.0
    # Unfiltered activity of the current nominal command in this task axis.
    # RangedIK combines it with ``preference_weight`` (the filtered memory)
    # so a newly-started VLA command is never delayed by the filter.
    instantaneous_activity: float = 0.0
    # Candidate error produced by advancing the measured pose with only the
    # current VLA increment. Used solely by RangedIK's residual penalty.
    instantaneous_release_goal: float | None = None
    # Optional absolute pose-error bounds used only by RangedIK. Other
    # controllers retain the live per-cycle interval in ``lower``/``upper``.
    absolute_lower: float | None = None
    absolute_upper: float | None = None


@dataclass(frozen=True)
class LossParameters:
    """Parameters Ω used by the paper's parametric loss functions."""

    c: float = 0.10
    a1: float = 1.0
    a2: float = 0.05
    a3: float = 100.0
    m: int = 2
    n: int = 20
    b: float | None = None

    @property
    def wall_scale(self) -> float:
        # Equation (7)'s paper setting: 95% of wall height at |x'| = 1.
        if self.b is not None:
            return self.b
        return float((-1.0 / np.log(0.05)) ** (1.0 / self.n))


@dataclass(frozen=True)
class OptimizerSettings:
    max_iterations: int = 100
    gradient_epsilon: float = 1e-7
    gradient_tolerance: float = 1e-6
    initial_step: float = 1e-3
    max_step: float = 0.10
    max_time_s: float = 0.095
    # Pose, motion and joint-limit terms have exact first derivatives.
    # Manipulability and self-collision retain finite differences, cached
    # locally while PANOC remains in the same small joint neighbourhood.
    use_analytic_gradient: bool = True
    expensive_gradient_refresh_rad: float = 0.015
