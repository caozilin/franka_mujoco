from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SQPSettings:
    """Numerical settings for the single-step full-space SQP solver."""

    max_iterations: int = 20
    max_time_s: float = 0.095
    # Match RangedIK's finite-difference scale for the two expensive objective
    # terms that do not have closed-form derivatives.
    derivative_epsilon: float = 1e-7
    step_tolerance: float = 1e-7
    position_tolerance: float = 1e-5
    rotation_tolerance: float = 1e-4
    inequality_tolerance: float = 1e-7
    trust_region: float = 0.35
    merit_penalty: float = 1_000.0
    max_line_search_iterations: int = 12
    max_qp_iterations: int = 32
    # Manipulability and collision require seven extra MuJoCo evaluations.
    # Reuse their finite-difference gradient inside one SQP solve while the
    # iterate stays in this small joint-space neighbourhood.
    expensive_gradient_refresh_rad: float = 0.015
    use_nullspace_reduction: bool = False
    # Permit an internal constraint-only restoration phase when the current
    # warm start is infeasible (for example after a trajectory phase changes
    # from ranged to strict orientation constraints).
    elastic_phase_one: bool = False
