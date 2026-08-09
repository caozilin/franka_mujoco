"""Policy boundary used by teleoperation, collection, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from ..geometry import canonical_rotation_vector, rotation_matrix


@dataclass(frozen=True)
class PolicyStep:
    """One time-aligned policy command and optional TaskTol prediction."""

    action: np.ndarray
    stage_target_rotation_vector_base_rad: np.ndarray | None = None
    tolerance_frame_rotation_vector_base_rad: np.ndarray | None = None
    rotation_tolerance_rad: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.tolerance_frame_rotation_vector_base_rad is None:
            return
        frame = np.asarray(
            self.tolerance_frame_rotation_vector_base_rad, dtype=float,
        )
        if frame.shape != (3,) or not np.all(np.isfinite(frame)):
            raise ValueError("Predicted tolerance-frame rotvec must be finite XYZ")
        object.__setattr__(
            self,
            "tolerance_frame_rotation_vector_base_rad",
            canonical_rotation_vector(rotation_matrix(frame)),
        )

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
