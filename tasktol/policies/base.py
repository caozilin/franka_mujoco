"""Policy boundary used by teleoperation, collection, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class PolicyStep:
    """One time-aligned policy command and optional TaskTol prediction."""

    action: np.ndarray
    tolerance_frame_code: np.ndarray | None = None
    rotation_tolerance_rad: np.ndarray | None = None
    phase_override: str | None = None

    def __post_init__(self) -> None:
        action = np.asarray(self.action, dtype=float).copy()
        object.__setattr__(self, "action", action)
        if self.tolerance_frame_code is not None:
            code = np.asarray(self.tolerance_frame_code, dtype=float).copy()
            if code.shape != (2,) or not np.all(np.isfinite(code)):
                raise ValueError("Predicted tolerance frame code must be finite 2D")
            object.__setattr__(self, "tolerance_frame_code", code)
        if self.rotation_tolerance_rad is not None:
            bounds = np.asarray(self.rotation_tolerance_rad, dtype=float).copy()
            if bounds.shape != (6,) or not np.all(np.isfinite(bounds)):
                raise ValueError("Predicted rotation tolerance must be finite 6D")
            object.__setattr__(self, "rotation_tolerance_rad", bounds)
        if self.phase_override is not None:
            phase = str(self.phase_override).lower()
            if phase not in {"pregrasp", "grasp", "postgrasp", "release"}:
                raise ValueError("phase_override must be a canonical manipulation phase")
            object.__setattr__(self, "phase_override", phase)

    @property
    def has_predicted_tolerance(self) -> bool:
        values = (
            self.tolerance_frame_code,
            self.rotation_tolerance_rad,
        )
        return all(value is not None for value in values)


class ActionPolicy(Protocol):
    """Minimal VLA policy interface; implementations may be local or remote."""

    def infer(self, observation: dict[str, Any]) -> np.ndarray | dict[str, Any]: ...

    def reset(self) -> None: ...
