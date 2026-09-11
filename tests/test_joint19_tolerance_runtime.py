"""Joint19 pose/tolerance filtering and hard-coded oracle checks."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from tasktol.geometry import rotation_matrix
from tasktol.control.ranged_ik.types import TaskKind
from tasktol.tasks.phases import ManipulationPhase
from tasktol.tolerance.annotations import box_tolerance_frame
from tasktol.tolerance.prediction import (
    MODEL_TOLERANCE_MAXIMUM_RAD,
    StagePredictionDecoder,
    _GROUND_TRUTH_DEG,
    ground_truth_tolerance_bounds_rad,
)
from tasktol.tolerance.state import RotationalToleranceState
from tasktol.tolerance.runtime import configure_rotation_axis_tasks


def _rotation_6d(rotation: np.ndarray) -> np.ndarray:
    return np.concatenate((rotation[:, 0], rotation[:, 1]))


def test_joint19_decoder_is_stateless_and_leaves_ema_to_descriptor() -> None:
    decoder = StagePredictionDecoder()
    identity = np.eye(3)
    rotated = rotation_matrix(np.array((0.0, 0.0, np.pi / 2.0)))
    first = decoder.decode(
        ManipulationPhase.PREGRASP,
        _rotation_6d(identity),
        np.array((-1.0, 0.1, 0.2, 9.0, 0.3, 9.0)),
    )
    np.testing.assert_allclose(first.target_rotation, identity)
    np.testing.assert_allclose(
        first.clipped_tolerance_bounds_rad,
        np.clip(
            (-1.0, 0.1, 0.2, 9.0, 0.3, 9.0),
            0.0,
            MODEL_TOLERANCE_MAXIMUM_RAD,
        ),
    )

    second = decoder.decode(
        ManipulationPhase.PREGRASP,
        _rotation_6d(rotated),
        np.zeros(6),
    )
    np.testing.assert_allclose(
        second.tolerance_bounds_rad,
        np.zeros(6),
    )
    np.testing.assert_allclose(second.target_rotation, rotated, atol=1e-12)
    # Decoding still returns a proper SO(3) rotation.
    np.testing.assert_allclose(
        second.target_rotation.T @ second.target_rotation,
        np.eye(3),
        atol=1e-12,
    )
    assert np.isclose(np.linalg.det(second.target_rotation), 1.0)

    post = decoder.decode(
        ManipulationPhase.POSTGRASP,
        _rotation_6d(rotated),
        np.full(6, 0.1),
    )
    np.testing.assert_allclose(post.target_rotation, rotated, atol=1e-12)
    np.testing.assert_allclose(post.tolerance_bounds_rad, np.full(6, 0.1))


def test_descriptor_alpha_one_tracks_each_decoded_prediction_exactly() -> None:
    decoder = StagePredictionDecoder()
    state = RotationalToleranceState(tolerance_prediction_ema_alpha=1.0)
    semantic_key = ("task", "pregrasp", 0)
    for angle, bounds in ((0.1, 0.2), (0.7, 0.4)):
        rotation = rotation_matrix(np.array((0.0, angle, 0.0)))
        prediction = decoder.decode(
            ManipulationPhase.PREGRASP,
            _rotation_6d(rotation),
            np.full(6, bounds),
        )
        raw_frame = box_tolerance_frame(prediction.target_rotation)
        state.configure_stage(
            0,
            prediction.target_rotation,
            raw_frame,
            np.full(3, bounds),
            stage_key=semantic_key,
        )
        np.testing.assert_allclose(state.frame, raw_frame, atol=1e-12)
        np.testing.assert_allclose(state.negative_limits, bounds)
        np.testing.assert_allclose(state.positive_limits, bounds)


def test_raw_zero_mask_becomes_specific_while_ema_bounds_decay() -> None:
    decoder = StagePredictionDecoder()
    state = RotationalToleranceState(tolerance_prediction_ema_alpha=0.25)
    key = ("task", "pregrasp", 0)
    rotation_6d = _rotation_6d(np.eye(3))

    positive = decoder.decode(
        ManipulationPhase.PREGRASP,
        rotation_6d,
        np.full(6, 0.4),
    )
    state.configure_stage(
        0,
        positive.target_rotation,
        box_tolerance_frame(positive.target_rotation),
        np.full(3, 0.4),
        negative_limits=positive.tolerance_bounds_rad[0::2],
        positive_limits=positive.tolerance_bounds_rad[1::2],
        stage_key=key,
    )
    state.ranged = positive.ranged_axes.copy()
    _, release_mask = configure_rotation_axis_tasks(state, ())
    np.testing.assert_array_equal(release_mask, (True, True, True))

    zero = decoder.decode(
        ManipulationPhase.PREGRASP,
        rotation_6d,
        np.zeros(6),
    )
    state.configure_stage(
        0,
        zero.target_rotation,
        box_tolerance_frame(zero.target_rotation),
        np.zeros(3),
        negative_limits=zero.tolerance_bounds_rad[0::2],
        positive_limits=zero.tolerance_bounds_rad[1::2],
        stage_key=key,
    )
    assert np.all(state.negative_limits > 0.0)
    assert np.all(state.positive_limits > 0.0)
    state.ranged = zero.ranged_axes.copy()
    tasks, release_mask = configure_rotation_axis_tasks(state, ())
    assert all(task.kind is TaskKind.SPECIFIC for task in tasks)
    np.testing.assert_array_equal(release_mask, (False, False, False))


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
