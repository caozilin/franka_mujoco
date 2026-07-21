"""Policy-agnostic benchmark orchestration contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from ..policies.base import ActionPolicy
from .metrics import BenchmarkEpisodeResult


@dataclass(frozen=True)
class BenchmarkCase:
    scene: str
    task: str
    seed: int
    instruction: str
    maximum_steps: int = 600


class BenchmarkEnvironment(Protocol):
    """Simulation/real-robot boundary required by the generic runner."""

    def reset(self, case: BenchmarkCase) -> dict[str, Any]: ...

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], bool]: ...

    def result(self) -> BenchmarkEpisodeResult: ...


class BenchmarkRunner:
    """Run one policy against cases without owning task success semantics."""

    def __init__(self, environment: BenchmarkEnvironment) -> None:
        self.environment = environment

    def run_case(
        self,
        policy: ActionPolicy,
        case: BenchmarkCase,
    ) -> BenchmarkEpisodeResult:
        observation = self.environment.reset(case)
        policy.reset()
        action_queue: list[np.ndarray] = []
        for _ in range(case.maximum_steps):
            if not action_queue:
                inferred = np.asarray(policy.infer(observation), dtype=float)
                if inferred.ndim == 1:
                    inferred = inferred[None, :]
                if inferred.ndim != 2:
                    raise ValueError("Policy actions must have shape [horizon, action_dim]")
                action_queue.extend(row.copy() for row in inferred)
            observation, terminated = self.environment.step(action_queue.pop(0))
            if terminated:
                return self.environment.result()
        return self.environment.result()
