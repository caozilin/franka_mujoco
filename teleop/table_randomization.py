"""Deterministic horizontal domain randomization for the work surface."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RandomizedTablePose:
    position: np.ndarray
    xy_offset: np.ndarray


class TableRandomizer:
    """Uniformly translate a table in X/Y without changing its height."""

    MAX_XY_OFFSET_M = 0.06
    _RNG_STREAM_ID = 0x5441424C45  # "TABLE", independent of the camera stream.

    def __init__(self, center_position: np.ndarray) -> None:
        self.center_position = np.asarray(center_position, dtype=float).copy()

    def sample(self, seed: int) -> RandomizedTablePose:
        if seed == -1:
            return RandomizedTablePose(self.center_position.copy(), np.zeros(2))
        if seed < -1:
            raise ValueError("Domain seed must be -1 (disabled) or a non-negative integer")

        seed_sequence = np.random.SeedSequence((int(seed), self._RNG_STREAM_ID))
        rng = np.random.Generator(np.random.PCG64(seed_sequence))
        xy_offset = rng.uniform(-self.MAX_XY_OFFSET_M, self.MAX_XY_OFFSET_M, size=2)
        position = self.center_position.copy()
        position[:2] += xy_offset
        return RandomizedTablePose(position, xy_offset)
