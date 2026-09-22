"""Shared discretization helpers for directional tolerance searches."""

from __future__ import annotations

import math


def descending_aligned_caps(
    start_deg: float,
    step_deg: float,
) -> tuple[float, ...]:
    """Align the first cap downward, then return multiples to exact zero.

    For example, ``26.14`` with a ``2`` degree step produces
    ``(26, 24, ..., 2, 0)``.  The separately recorded untrimmed baseline is
    not duplicated in the grid.
    """
    start = float(start_deg)
    step = float(step_deg)
    if not math.isfinite(start) or start < 0.0:
        raise ValueError("start_deg must be finite and non-negative")
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("step_deg must be finite and positive")
    if start == 0.0:
        return (0.0,)

    aligned = math.floor((start + 1.0e-12) / step) * step
    aligned = min(start, round(aligned, 12))
    values = [aligned]
    while values[-1] > step + 1.0e-12:
        values.append(round(values[-1] - step, 12))
    if not math.isclose(values[-1], 0.0, abs_tol=1.0e-12):
        values.append(0.0)
    else:
        values[-1] = 0.0
    return tuple(values)


def aligned_reduction_values(
    maximum_deg: float,
    step_deg: float,
) -> tuple[float, ...]:
    """Return reductions corresponding to :func:`descending_aligned_caps`."""
    maximum = float(maximum_deg)
    return tuple(
        round(maximum - cap, 12)
        for cap in descending_aligned_caps(maximum, step_deg)
    )
