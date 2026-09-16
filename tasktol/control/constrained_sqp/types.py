from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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
    # ``profile`` selects fixed 2*w*I curvature for A/C and per-solve BFGS
    # for ranged/legacy-B. Explicit ``fixed`` and ``bfgs`` remain available
    # for controlled ablations.
    hessian_mode: str = "bfgs"
    fixed_hessian_scale: float = 2.0
    # Permit an internal constraint-only restoration phase when the current
    # warm start is infeasible (for example after a trajectory phase changes
    # from ranged to strict orientation constraints).
    elastic_phase_one: bool = False

    def __post_init__(self) -> None:
        if self.hessian_mode not in ("profile", "bfgs", "fixed"):
            raise ValueError(
                "hessian_mode must be 'profile', 'bfgs', or 'fixed'",
            )
        if (
            not np.isfinite(self.fixed_hessian_scale)
            or self.fixed_hessian_scale <= 0.0
        ):
            raise ValueError("fixed_hessian_scale must be finite and positive")
