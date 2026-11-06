"""Numerical checks for the dataset rotation-vector to 6D conversion."""

from __future__ import annotations

import numpy as np

from tasktol.geometry import rotation_matrix
from tools.validate_rotation_6d_roundtrip import (
    geodesic_error_rad,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)


def test_rotation_6d_roundtrip() -> None:
    rng = np.random.default_rng(20260810)
    rotations = [np.eye(3)]
    rotations.extend(
        rotation_matrix(axis * angle)
        for axis, angle in zip(
            rng.normal(size=(2048, 3)),
            rng.uniform(-4.0 * np.pi, 4.0 * np.pi, size=2048),
            strict=True,
        )
        if np.linalg.norm(axis) > 1e-12
    )
    maximum_error = 0.0
    for rotation in rotations:
        predicted = rotation_6d_to_matrix(matrix_to_rotation_6d(rotation))
        maximum_error = max(maximum_error, geodesic_error_rad(predicted, rotation))
        np.testing.assert_allclose(predicted.T @ predicted, np.eye(3), atol=2e-15)
        np.testing.assert_allclose(np.linalg.det(predicted), 1.0, atol=2e-15)
    assert maximum_error < 4e-8


if __name__ == "__main__":
    test_rotation_6d_roundtrip()
    print("Rotation 6D numerical round-trip checks passed")
