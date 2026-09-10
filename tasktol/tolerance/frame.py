"""SO(3) tolerance-frame filtering shared by live and offline control."""

from __future__ import annotations

from typing import Hashable

import numpy as np

from ..geometry import rotation_matrix, rotation_vector, project_to_rotation_matrix


class ToleranceFrameEMA:
    """Stage-local exponential moving average on SO(3).

    The frame is updated once per outer control cycle and is intentionally
    independent of optimizer iterations.  A stage transition starts a new
    history from the first raw frame of that stage.
    """

    def __init__(self, alpha: float = 0.25) -> None:
        self.alpha = float(alpha)
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("Tolerance frame EMA alpha must be in [0, 1]")
        self.raw_tolerance_frame = np.eye(3)
        self.ema_tolerance_frame = np.eye(3)
        self.stage_key: Hashable | None = None
        self.initialized = False

    def reset(self) -> None:
        self.raw_tolerance_frame = np.eye(3)
        self.ema_tolerance_frame = np.eye(3)
        self.stage_key = None
        self.initialized = False

    def update(
        self,
        raw_tolerance_frame: np.ndarray,
        *,
        stage_key: Hashable,
    ) -> np.ndarray:
        raw = np.asarray(raw_tolerance_frame, dtype=float)
        if raw.shape != (3, 3):
            raise ValueError("Tolerance frame must be a 3x3 matrix")
        # Keep the accepted frame on SO(3) while allowing callers to provide
        # numerically rounded matrices from configuration or telemetry.
        raw = project_to_rotation_matrix(raw)
        new_stage = (not self.initialized) or stage_key != self.stage_key
        self.raw_tolerance_frame = raw.copy()
        if new_stage:
            self.ema_tolerance_frame = raw.copy()
        else:
            delta = rotation_vector(raw @ self.ema_tolerance_frame.T)
            self.ema_tolerance_frame = rotation_matrix(
                self.alpha * delta,
            ) @ self.ema_tolerance_frame
        self.stage_key = stage_key
        self.initialized = True
        return self.ema_tolerance_frame.copy()


__all__ = ("ToleranceFrameEMA",)
