"""Joint19 pose/tolerance filtering and hard-coded oracle checks."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from tasktol.geometry import rotation_matrix
from tasktol.tasks.phases import ManipulationPhase
from tasktol.tolerance.prediction import (
    MODEL_TOLERANCE_MAXIMUM_RAD,
    StagePredictionEMA,
    _GROUND_TRUTH_DEG,
    ground_truth_tolerance_bounds_rad,
)


def _rotation_6d(rotation: np.ndarray) -> np.ndarray:
    return np.concatenate((rotation[:, 0], rotation[:, 1]))


def test_joint19_pose_filter_leaves_directional_bounds_raw_for_descriptor_ema() -> None:
    ema = StagePredictionEMA()
    identity = np.eye(3)
    rotated = rotation_matrix(np.array((0.0, 0.0, np.pi / 2.0)))
    first = ema.update(
        ManipulationPhase.PREGRASP,
        0,
        _rotation_6d(identity),
        np.array((-1.0, 0.1, 0.2, 9.0, 0.3, 9.0)),
    )
    assert first.initialized
    np.testing.assert_allclose(first.target_rotation, identity)
    np.testing.assert_allclose(
        first.clipped_tolerance_bounds_rad,
        np.clip(
            (-1.0, 0.1, 0.2, 9.0, 0.3, 9.0),
            0.0,
            MODEL_TOLERANCE_MAXIMUM_RAD,
        ),
    )

    second = ema.update(
        ManipulationPhase.PREGRASP,
        0,
        _rotation_6d(rotated),
        np.zeros(6),
    )
    assert not second.initialized
    np.testing.assert_allclose(
        second.tolerance_bounds_rad,
        np.zeros(6),
    )
    # Matrix EMA is projected back to a proper 9D rotation.
    np.testing.assert_allclose(
        second.target_rotation.T @ second.target_rotation,
        np.eye(3),
        atol=1e-12,
    )
    assert np.isclose(np.linalg.det(second.target_rotation), 1.0)

    # A new stable stage owns a new EMA rather than inheriting Pre values.
    post = ema.update(
        ManipulationPhase.POSTGRASP,
        0,
        _rotation_6d(rotated),
        np.full(6, 0.1),
    )
    assert post.initialized
    np.testing.assert_allclose(post.target_rotation, rotated, atol=1e-12)
    np.testing.assert_allclose(post.tolerance_bounds_rad, np.full(6, 0.1))


def test_hard_coded_ground_truth_matches_v2_csv_exactly() -> None:
    csv_path = Path("datasets/v1_tolerance_summary_v2.csv")
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    columns = (
        "pre_rx_neg", "pre_rx_pos", "pre_ry_neg", "pre_ry_pos",
        "pre_rz_neg", "pre_rz_pos", "post_rx_neg", "post_rx_pos",
        "post_ry_neg", "post_ry_pos", "post_rz_neg", "post_rz_pos",
    )
    expected = {
        (row["robot_uid"], row["training_task_id"]): tuple(
            float(row[column]) for column in columns
        )
        for row in rows
    }
    assert _GROUND_TRUTH_DEG == expected
    assert expected[("panda", "geometry_plate_ball")] == (
        20.0, 20.0, 30.0, 30.0, 45.0, 45.0,
        20.0, 20.0, 30.0, 30.0, 45.0, 45.0,
    )
    for key, degrees in expected.items():
        np.testing.assert_allclose(
            ground_truth_tolerance_bounds_rad(
                *key, ManipulationPhase.PREGRASP,
            ),
            np.radians(degrees[:6]),
        )
        np.testing.assert_allclose(
            ground_truth_tolerance_bounds_rad(
                *key, ManipulationPhase.POSTGRASP,
            ),
            np.radians(degrees[6:]),
        )
