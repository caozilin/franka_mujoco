"""TEMPORARILY DEPRECATED settings/results for archived Block-SQP code."""

from __future__ import annotations

from dataclasses import dataclass

from ..constrained_sqp.types import SQPSettings


@dataclass(frozen=True)
class BlockSQPSettings:
    """Deprecated offline whole-stage Block-SQP settings.

    One call performs ``sqp.max_iterations`` major iterations.  The pre-stage
    experiment deliberately sets that value to one and applies its own
    trajectory-metric monotonicity guard between calls. Retained only for old
    result reproduction; do not use in new experiments.
    """

    horizon: int
    sqp: SQPSettings = SQPSettings(
        max_iterations=1,
        max_time_s=float("inf"),
        max_qp_iterations=96,
        step_tolerance=1e-7,
        position_tolerance=1e-5,
        rotation_tolerance=1e-4,
        use_nullspace_reduction=True,
    )

    def __post_init__(self) -> None:
        if self.horizon <= 0:
            raise ValueError("BlockSQP horizon must be positive")
        if not self.sqp.use_nullspace_reduction:
            raise ValueError("BlockSQP must use the project's null-space QP path")


@dataclass(frozen=True)
class BlockSQPDiagnostics:
    cost: float
    seed_cost: float
    iterations: int
    qp_iterations: int
    optimality: float
    elapsed_ms: float
    feasible: bool
    # True when the major iteration advanced (or converged), even if an
    # infeasible direct initializer still needs more Phase-I iterations.
    iteration_succeeded: bool
    step_succeeded: bool
    converged: bool
    position_residual: float
    strict_rotation_residual: float
    tolerance_violation: float
    status: str
    horizon: int
    task_costs: dict[str, float]
    seed_task_costs: dict[str, float]
