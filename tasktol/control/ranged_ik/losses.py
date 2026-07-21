"""The Gaussian/Wall/Polynomial losses and RangedIK compositions.

Equations (6)--(11) of Wang et al., ICRA 2023.  Constant offsets are kept:
they make plots match the paper and do not affect optimisation gradients.
"""

from __future__ import annotations

import numpy as np

from .types import LossParameters


def _array(value: float | np.ndarray) -> np.ndarray:
    return np.asarray(value, dtype=float)


def gaussian(value: float | np.ndarray, goal: float | np.ndarray, c: float) -> np.ndarray:
    error = (_array(value) - _array(goal)) / c
    return -np.exp(-0.5 * error * error)


def polynomial(value: float | np.ndarray, goal: float | np.ndarray, a2: float, m: int) -> np.ndarray:
    return a2 * np.power(_array(value) - _array(goal), m)


def scaled(value: float | np.ndarray, lower: float | np.ndarray, upper: float | np.ndarray) -> np.ndarray:
    width = _array(upper) - _array(lower)
    if np.any(width <= 0.0):
        raise ValueError("A ranged task requires lower < upper.")
    return (2.0 * _array(value) - _array(lower) - _array(upper)) / width


def wall(value: float | np.ndarray, lower: float | np.ndarray, upper: float | np.ndarray, parameters: LossParameters) -> np.ndarray:
    x = scaled(value, lower, upper)
    exponent = -np.minimum(np.power(np.abs(x) / parameters.wall_scale, parameters.n), 700.0)
    return parameters.a1 * (1.0 - np.exp(exponent))


def groove(value: float | np.ndarray, goal: float | np.ndarray, parameters: LossParameters) -> np.ndarray:
    return gaussian(value, goal, parameters.c) + polynomial(value, goal, parameters.a2, parameters.m)


def swamp(value: float | np.ndarray, lower: float | np.ndarray, upper: float | np.ndarray, parameters: LossParameters) -> np.ndarray:
    x = scaled(value, lower, upper)
    exponent = -np.minimum(np.power(np.abs(x) / parameters.wall_scale, parameters.n), 700.0)
    return (parameters.a1 + parameters.a2 * np.power(x, parameters.m)) * (1.0 - np.exp(exponent)) - 1.0


def swamp_groove(value: float | np.ndarray, lower: float | np.ndarray, upper: float | np.ndarray, goal: float | np.ndarray, parameters: LossParameters) -> np.ndarray:
    # Reference implementation: f1 Gaussian + f2 polynomial + f3 wall.
    x = scaled(value, lower, upper)
    exponent = -np.minimum(np.power(np.abs(x) / parameters.wall_scale, parameters.n), 700.0)
    error = _array(value) - _array(goal)
    return -parameters.a1 * np.exp(-0.5 * np.square(error / parameters.c)) + parameters.a2 * np.power(error, parameters.m) + parameters.a3 * (1.0 - np.exp(exponent))
