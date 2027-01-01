"""Six-dimensional policy tolerance filtering and hard-coded oracle checks."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from tasktol.control.task_space.types import TaskKind
from tasktol.tasks.phases import ManipulationPhase
from tasktol.geometry import rotation_matrix
from tasktol.tolerance.frame import box_tolerance_frame, heading_code
from tasktol.tolerance.prediction import (
    MODEL_TOLERANCE_MAXIMUM_RAD,
    StagePredictionDecoder,
    _GROUND_TRUTH_DEG,
    ground_truth_tolerance_bounds_rad,
)
from tasktol.tolerance.state import RotationalToleranceState
from tasktol.tolerance.runtime import configure_rotation_axis_tasks


def test_decoder_clips_six_directional_bounds() -> None:
    decoder = StagePredictionDecoder()
    first = decoder.decode(
        ManipulationPhase.PREGRASP,
        np.array((-1.0, 0.1, 0.2, 9.0, 0.3, 9.0)),
    )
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
        np.zeros(6),
    )
    np.testing.assert_allclose(
        second.tolerance_bounds_rad,
        np.zeros(6),
    )

    post = decoder.decode(
        ManipulationPhase.POSTGRASP,
        np.full(6, 0.1),
    )
    np.testing.assert_allclose(post.tolerance_bounds_rad, np.full(6, 0.1))


def test_descriptor_alpha_one_tracks_each_decoded_prediction_exactly() -> None:
    decoder = StagePredictionDecoder()
    state = RotationalToleranceState(tolerance_prediction_ema_alpha=1.0)
    semantic_key = ("task", "pregrasp", 0)
    for angle, bounds in ((0.1, 0.2), (0.7, 0.4)):
        nominal_rotation = rotation_matrix(np.array((0.0, 0.0, angle)))
        raw_frame = box_tolerance_frame(nominal_rotation)
        prediction = decoder.decode(
            ManipulationPhase.PREGRASP,
            np.full(6, bounds),
        )
        state.configure_stage(
            0,
            nominal_rotation,
            raw_frame,
            np.full(3, bounds),
            negative_limits=prediction.tolerance_bounds_rad[0::2],
            positive_limits=prediction.tolerance_bounds_rad[1::2],
            stage_key=semantic_key,
        )
        np.testing.assert_allclose(state.frame, raw_frame, atol=1e-12)
        np.testing.assert_allclose(state.negative_limits, bounds)
        np.testing.assert_allclose(state.positive_limits, bounds)


def test_raw_zero_mask_becomes_specific_while_ema_bounds_decay() -> None:
    decoder = StagePredictionDecoder()
    state = RotationalToleranceState(tolerance_prediction_ema_alpha=0.25)
    key = ("task", "pregrasp", 0)
    nominal_frame = box_tolerance_frame(np.eye(3))

    positive = decoder.decode(
        ManipulationPhase.PREGRASP,
        np.full(6, 0.4),
    )
    state.configure_stage(
        0,
        np.eye(3),
        nominal_frame,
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
        np.zeros(6),
    )
    state.configure_stage(
        0,
        np.eye(3),
        nominal_frame,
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


@pytest.mark.parametrize("bounds", [np.zeros(2), np.zeros(7), np.full(6, np.nan)])
def test_decoder_rejects_invalid_bounds(bounds: np.ndarray) -> None:
    with pytest.raises(ValueError, match="six finite values"):
        StagePredictionDecoder().decode(ManipulationPhase.PREGRASP, bounds)


@pytest.mark.parametrize("phase", [ManipulationPhase.GRASP, ManipulationPhase.RELEASE])
def test_decoder_rejects_predictions_in_strict_stages(phase: ManipulationPhase) -> None:
    with pytest.raises(ValueError, match="only in Pre/Post"):
        StagePredictionDecoder().decode(phase, np.ones(6))


@pytest.mark.parametrize("phase", [ManipulationPhase.GRASP, ManipulationPhase.RELEASE])
@pytest.mark.parametrize("alpha", [1.0, 0.25])
def test_bounds_only_uses_filtered_numeric_bounds_in_every_phase(phase, alpha):
    decoder = StagePredictionDecoder()
    state = RotationalToleranceState(tolerance_prediction_ema_alpha=alpha, bounds_only=True)
    rotation = np.eye(3)
    for incoming in ((0., 0.4, 0., 0., 0.2, 0.), (0., 0., 0., 0., 0.2, 0.)):
        prediction = decoder.decode(phase, np.array(incoming), all_phases=True)
        bounds = prediction.tolerance_bounds_rad
        state.configure_stage(
            int(phase), rotation, rotation, np.maximum(bounds[0::2], bounds[1::2]),
            negative_limits=bounds[0::2], positive_limits=bounds[1::2],
        )
    tasks, axes = configure_rotation_axis_tasks(state, ())
    np.testing.assert_array_equal(axes, (alpha < 1.0, False, True))
    assert tasks[1].kind is TaskKind.SPECIFIC
    assert tasks[2].lower == pytest.approx(-0.2)
    assert tasks[2].upper == 0.
    if alpha < 1.0:
        assert tasks[0].upper == pytest.approx(0.4 * (1.0 - alpha))


def test_heading_code_uses_projected_x_axis_when_stage_y_is_vertical() -> None:
    stage_rotation = np.array((
        (1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        (0.0, 1.0, 0.0),
    ))

    np.testing.assert_allclose(heading_code(stage_rotation), (1.0, 0.0))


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
        20.0, 20.0, 30.0, 30.0, 30.0, 30.0,
        20.0, 20.0, 30.0, 30.0, 30.0, 30.0,
    )
    assert max(value for values in expected.values() for value in values) <= 30.0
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
