"""Pure fixed-chart projection primitives for rotational tolerance."""

from __future__ import annotations

import numpy as np

from ..geometry import (
    rotation_from_tolerance_coordinates,
    rotation_tolerance_coordinates,
)


def projected_release_target(
    planned_rotation: np.ndarray,
    optimized_rotation: np.ndarray,
    tolerance_frame: np.ndarray,
    ranged_axes: np.ndarray,
    reference_rotation: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep Released coordinates and zero Specific ones in a fixed chart.

    This stateless operation deliberately has no tolerance-bound inputs.
    """
    planned = np.asarray(planned_rotation, dtype=float)
    optimized = np.asarray(optimized_rotation, dtype=float)
    frame = np.asarray(tolerance_frame, dtype=float)
    ranged = np.asarray(ranged_axes, dtype=bool)
    reference = (
        planned
        if reference_rotation is None
        else np.asarray(reference_rotation, dtype=float)
    )
    if (
        planned.shape != (3, 3)
        or optimized.shape != (3, 3)
        or frame.shape != (3, 3)
        or reference.shape != (3, 3)
        or ranged.shape != (3,)
    ):
        raise ValueError("Invalid projected release state")

    optimized_coordinates = rotation_tolerance_coordinates(
        optimized, reference, frame,
    )
    # The stage reference is the zero for every axis.  Released coordinates
    # retain the candidate value; Specific coordinates are always forced to
    # zero, independent of the incoming planned pose.
    projected_coordinates = np.zeros(3, dtype=float)
    projected_coordinates[ranged] = optimized_coordinates[ranged]

    projected = rotation_from_tolerance_coordinates(
        reference, frame, projected_coordinates,
    )
    return projected, projected_coordinates.copy()
