"""Pure fixed-chart projection primitives for rotational tolerance."""

from __future__ import annotations

import numpy as np

from ..geometry import (
    rotation_from_tolerance_coordinates,
    rotation_tolerance_coordinates,
    stage_tolerance_coordinates,
    stage_tolerance_rotation,
)


def constraint_consistent_release_loss_reference(
    stage_reference_rotation: np.ndarray,
    carried_rotation: np.ndarray,
    tolerance_frame: np.ndarray,
    ranged_axes: np.ndarray,
    *,
    phase: object | None = None,
    beta_rad: float | None = None,
    effective_limits: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project a physical carry pose only to define incremental-loss zero.

    Lock strict axes at zero and clip open axes to the final effective box.
    Omitting the limits requests only a strict-axis projection.
    """
    reference = np.asarray(stage_reference_rotation, dtype=float)
    carried = np.asarray(carried_rotation, dtype=float)
    frame = np.asarray(tolerance_frame, dtype=float)
    ranged = np.asarray(ranged_axes, dtype=bool)
    if (
        reference.shape != (3, 3)
        or carried.shape != (3, 3)
        or frame.shape != (3, 3)
        or ranged.shape != (3,)
    ):
        raise ValueError("Invalid release-loss projection state")

    if phase is None:
        carried_coordinates = rotation_tolerance_coordinates(carried, reference, frame)
    else:
        carried_coordinates = stage_tolerance_coordinates(
            carried, reference, frame, phase=phase, beta_rad=beta_rad,
        )
    if effective_limits is not None:
        lower, upper = effective_limits
        carried_coordinates = np.clip(carried_coordinates, lower, upper)
    projected_coordinates = np.zeros(3, dtype=float)
    projected_coordinates[ranged] = carried_coordinates[ranged]

    projected = (
        rotation_from_tolerance_coordinates(reference, frame, projected_coordinates)
        if phase is None else stage_tolerance_rotation(
            reference, frame, projected_coordinates, phase=phase, beta_rad=beta_rad,
        )
    )
    return projected, projected_coordinates.copy()


__all__ = ("constraint_consistent_release_loss_reference",)
