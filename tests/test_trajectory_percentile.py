from __future__ import annotations

import numpy as np
import pytest

from tasktol.benchmark.metrics import (
    BenchmarkEpisodeResult,
    EvaluationRecorder,
    EvaluationSummary,
    aggregate_episode_results,
    trajectory_percentile,
)


def test_trajectory_percentile_uses_linear_interpolation() -> None:
    values = np.arange(20, dtype=float)

    assert trajectory_percentile(values, 5.0) == pytest.approx(0.95)


def test_trajectory_percentile_handles_empty_and_endpoints() -> None:
    assert trajectory_percentile(np.array([]), 5.0) == 0.0
    assert trajectory_percentile(np.array((0.2, 0.4, 0.8)), 0.0) == 0.2
    assert trajectory_percentile(np.array((0.2, 0.4, 0.8)), 100.0) == 0.8


@pytest.mark.parametrize(
    ("values", "percentile", "message"),
    (
        (np.zeros((2, 2)), 5.0, "one-dimensional"),
        (np.array((0.0, np.nan)), 5.0, "finite"),
        (np.array((0.0, 1.0)), -1.0, r"in \[0, 100\]"),
        (np.array((0.0, 1.0)), 101.0, r"in \[0, 100\]"),
    ),
)
def test_trajectory_percentile_rejects_invalid_inputs(
    values: np.ndarray,
    percentile: float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        trajectory_percentile(values, percentile)


def test_optimized_waypoint_p5_is_in_episode_and_task_summary() -> None:
    recorder = EvaluationRecorder()
    recorder.start()
    pose = (np.zeros(3), np.eye(3), np.zeros(3), np.eye(3))
    for sigma_min in (0.1, 0.2, 0.3):
        recorder.sample(
            *pose,
            np.zeros(7),
            0.5,
            0.1,
            commanded=True,
            sigma_min_full=sigma_min,
        )

    expected_p5 = trajectory_percentile(np.array((0.1, 0.2, 0.3)), 5.0)
    assert recorder.summary.p5_sigma_min_full == pytest.approx(expected_p5)
    assert EvaluationSummary().p5_sigma_min_full is None

    episode = BenchmarkEpisodeResult(
        scene="scene",
        task="task",
        seed=0,
        success=True,
        termination_reason="success",
        collision_count=0,
        elapsed_s=1.0,
        frames=10,
        trajectory=EvaluationSummary(),
        optimized_10hz_trajectory=recorder.summary,
    )
    assert (
        episode.as_dict()["optimized_10hz_trajectory"]["p5_sigma_min_full"]
        == pytest.approx(expected_p5)
    )
    summary = aggregate_episode_results([episode])
    assert summary.mean_p5_sigma_min_full == pytest.approx(expected_p5)
