from __future__ import annotations

import numpy as np
import pytest

from tasktol.benchmark.metrics import (
    BenchmarkEpisodeResult,
    EvaluationRecorder,
    EvaluationSummary,
    aggregate_episode_results,
)


def test_optimized_waypoint_minimum_is_in_episode_and_task_summary() -> None:
    recorder = EvaluationRecorder()
    recorder.start()
    pose = (np.zeros(3), np.eye(3), np.zeros(3), np.eye(3))
    for sigma_min in (0.2, 0.1, 0.3):
        recorder.sample(
            *pose,
            np.zeros(7),
            0.5,
            0.1,
            commanded=True,
            sigma_min_full=sigma_min,
        )

    assert recorder.summary.minimum_sigma_min_full == pytest.approx(0.1)
    assert EvaluationSummary().minimum_sigma_min_full is None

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
        episode.as_dict()["optimized_10hz_trajectory"][
            "minimum_sigma_min_full"
        ]
        == pytest.approx(0.1)
    )
    summary = aggregate_episode_results([episode])
    assert summary.mean_minimum_sigma_min_full == pytest.approx(0.1)


@pytest.mark.parametrize("sigma_min", (-0.1, np.nan, np.inf))
def test_minimum_sigma_rejects_invalid_samples(sigma_min: float) -> None:
    recorder = EvaluationRecorder()
    recorder.start()
    with pytest.raises(ValueError, match="finite and non-negative"):
        recorder.sample(
            np.zeros(3),
            np.eye(3),
            np.zeros(3),
            np.eye(3),
            np.zeros(7),
            0.5,
            0.1,
            commanded=True,
            sigma_min_full=sigma_min,
        )
