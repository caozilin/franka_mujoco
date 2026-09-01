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
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
    reference_rotation: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge a candidate into a nominal pose using one fixed XYZ chart.

    Every one of the eight masks uses the same formula: retain the planned
    coordinate on locked axes and take the optimized coordinate on released
    axes. Optional bounds clip only released coordinates.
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

    planned_coordinates = rotation_tolerance_coordinates(
        planned, reference, frame,
    )
    optimized_coordinates = rotation_tolerance_coordinates(
        optimized, reference, frame,
    )
    projected_coordinates = planned_coordinates.copy()
    projected_coordinates[ranged] = optimized_coordinates[ranged]

    if lower is not None or upper is not None:
        if lower is None or upper is None:
            raise ValueError("Projected release bounds must be supplied together")
        lower_array = np.asarray(lower, dtype=float)
        upper_array = np.asarray(upper, dtype=float)
        if lower_array.shape != (3,) or upper_array.shape != (3,):
            raise ValueError("Projected release bounds must contain three axes")
        projected_coordinates[ranged] = np.clip(
            projected_coordinates[ranged],
            lower_array[ranged],
            upper_array[ranged],
        )

    projected = rotation_from_tolerance_coordinates(
        reference, frame, projected_coordinates,
    )
    return projected, projected_coordinates - planned_coordinates


def stage_handoff_target(
    planned_rotation: np.ndarray,
    instantaneous_rotation: np.ndarray,
    previous_ranged: np.ndarray,
    *,
    stage_changed: bool,
) -> np.ndarray:
    """Merge the last instantaneous release into the sole target at handoff."""
    planned = np.asarray(planned_rotation, dtype=float)
    instantaneous = np.asarray(instantaneous_rotation, dtype=float)
    ranged = np.asarray(previous_ranged, dtype=bool)
    if (
        planned.shape != (3, 3)
        or instantaneous.shape != (3, 3)
        or ranged.shape != (3,)
    ):
        raise ValueError("Invalid stage handoff state")
    if stage_changed and np.any(ranged):
        return instantaneous.copy()
    return planned.copy()
