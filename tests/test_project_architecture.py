"""Cross-layer contracts introduced by the TaskTol-VLA refactor."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tasktol.benchmark.metrics import (
    BenchmarkEpisodeResult,
    EvaluationSummary,
    aggregate_episode_results,
)
from tasktol.policies.openpi import franka_mujoco_observation
from tasktol.tasks.phases import ManipulationPhase
from tasktol.tolerance.specification import StageTolerance, TaskTolerance, symmetric_rotation_tolerance_bounds


def _stage(phase: ManipulationPhase, limits: tuple[float, float, float]) -> StageTolerance:
    return StageTolerance(
        phase=phase,
        target_rotation_vector_base_rad=np.array((math.pi, 0.0, 0.0)),
        tolerance_frame_rotation_vector_base_rad=np.array((math.pi, 0.0, 0.0)),
        rotation_tolerance_bounds_rad=symmetric_rotation_tolerance_bounds(limits),
    )


def main() -> None:
    tolerance = TaskTolerance(
        pregrasp=_stage(ManipulationPhase.PREGRASP, (0.0, math.pi / 6.0, 0.0)),
        postgrasp=_stage(ManipulationPhase.POSTGRASP, (0.0, 0.0, math.pi / 6.0)),
    )
    np.testing.assert_array_equal(tolerance.pregrasp.ranged_axes, (False, True, False))
    np.testing.assert_array_equal(tolerance.postgrasp.ranged_axes, (False, False, True))
    assert not tolerance.pregrasp.rotation_tolerance_bounds_rad.flags.writeable
    asymmetric = StageTolerance(
        phase=ManipulationPhase.PREGRASP,
        target_rotation_vector_base_rad=np.zeros(3),
        tolerance_frame_rotation_vector_base_rad=np.zeros(3),
        rotation_tolerance_bounds_rad=np.radians((5.0, 10.0, 0.0, 20.0, 30.0, 0.0)),
    )
    np.testing.assert_allclose(asymmetric.negative_limits_rad, np.radians((5.0, 0.0, 30.0)))
    np.testing.assert_allclose(asymmetric.positive_limits_rad, np.radians((10.0, 20.0, 0.0)))
    with pytest.raises(ValueError, match="must not exceed 30 degrees"):
        _stage(ManipulationPhase.PREGRASP, (0.0, 0.0, math.radians(31.0)))

    observation = franka_mujoco_observation(
        np.array((0.4, 0.0, 0.5)), np.array((math.pi, 0.0, 0.0)),
        np.array((0.04, 0.04)),
        np.zeros((480, 640, 3), dtype=np.uint8),
        np.zeros((480, 640, 3), dtype=np.uint8),
        "Place the blue block on the white plate",
    )
    assert observation["observation/state"].shape == (7,)
    assert observation["observation/image"].shape == (480, 640, 3)

    trajectory = EvaluationSummary(samples=10, mean_joint_movement_rad=0.02)
    results = [
        BenchmarkEpisodeResult("Blocks", "Blue block -> plate", -1, True, "success", 0, 8.0, 80, trajectory),
        BenchmarkEpisodeResult("Blocks", "Blue block -> plate", 7, False, "robot_distractor_collision", 1, 4.0, 40, trajectory),
    ]
    summary = aggregate_episode_results(results)
    assert summary.success_rate == 0.5
    assert summary.collision_rate == 0.5
    assert summary.mean_elapsed_s == 6.0
    print("TaskTol-VLA architecture contract checks passed")


if __name__ == "__main__":
    main()
