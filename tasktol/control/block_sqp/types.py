from __future__ import annotations

from dataclasses import dataclass

from ..constrained_sqp.types import SQPSettings


BLOCK_POSITION_TOLERANCE_M = 1e-4
BLOCK_ROTATION_TOLERANCE_RAD = 1e-3
BLOCK_STEP_TOLERANCE_RAD = 1e-4


@dataclass(frozen=True)
class BlockSQPSettings:
    """Settings for the coordinated action-block controller."""

    horizon: int = 10
    sqp: SQPSettings = SQPSettings(
        max_iterations=3,
        max_time_s=0.095,
        max_qp_iterations=48,
        step_tolerance=BLOCK_STEP_TOLERANCE_RAD,
        position_tolerance=BLOCK_POSITION_TOLERANCE_M,
        rotation_tolerance=BLOCK_ROTATION_TOLERANCE_RAD,
    )
    allow_feasible_prefix: bool = True
    # ``rollout`` is the realtime-compatible two-step seed.  Offline
    # trajectory studies can use DLS iterations until the knot is feasible.
    seed_mode: str = "rollout"
    seed_max_iterations: int = 50

    def __post_init__(self) -> None:
        if self.horizon <= 0:
            raise ValueError("BlockSQP horizon must be positive.")
        if self.seed_mode not in {"rollout", "dls_until_feasible"}:
            raise ValueError("seed_mode must be 'rollout' or 'dls_until_feasible'.")
        if self.seed_max_iterations <= 0:
            raise ValueError("seed_max_iterations must be positive.")


@dataclass(frozen=True)
class BlockSQPDiagnostics:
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
    requested_horizon: int
    feasible_horizon: int
    block_feasible: bool
    fallback_used: bool
    earliest_infeasible_step: int | None
    failure_code: str | None
    failure_reason: str | None
    failure_horizon: int | None
    failure_position_residual: float | None
    failure_rotation_residual: float | None
    execution_index: int = 1
    plan_length: int = 1
    solved_this_cycle: bool = True
    controller_mode: str = "block_sqp"
    seed_cost: float | None = None
    seed_task_costs: dict[str, float] | None = None
