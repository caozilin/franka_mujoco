"""Policy boundary used by teleoperation, collection, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class PolicyStep:
    """One time-aligned policy command and optional TaskTol prediction."""

    action: np.ndarray
    stage_target_rotation_vector_base_rad: np.ndarray | None = None
    tolerance_frame_rotation_vector_base_rad: np.ndarray | None = None
    rotation_tolerance_rad: np.ndarray | None = None

    @property
    def has_predicted_tolerance(self) -> bool:
        values = (
            self.stage_target_rotation_vector_base_rad,
            self.tolerance_frame_rotation_vector_base_rad,
            self.rotation_tolerance_rad,
        )
        return all(value is not None for value in values)


class ActionPolicy(Protocol):
    """Minimal VLA policy interface; implementations may be local or remote."""

    def infer(self, observation: dict[str, Any]) -> np.ndarray | dict[str, Any]: ...

    def reset(self) -> None: ...
