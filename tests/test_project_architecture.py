"""Cross-layer contracts introduced by the TaskTol-VLA refactor."""

from __future__ import annotations

import math

import numpy as np

from tasktol.benchmark.metrics import (
    BenchmarkEpisodeResult,
    EvaluationSummary,
    aggregate_episode_results,
)
from tasktol.policies.openpi import libero_style_observation
from tasktol.tasks.phases import ManipulationPhase
from tasktol.tolerance.specification import StageTolerance, TaskTolerance


def _stage(phase: ManipulationPhase, limits: tuple[float, float, float]) -> StageTolerance:
    return StageTolerance(
        phase=phase,
        target_rotation_vector_base_rad=np.array((math.pi, 0.0, 0.0)),
        tolerance_frame_rotation_vector_base_rad=np.array((math.pi, 0.0, 0.0)),
        symmetric_limits_rad=np.asarray(limits),
    )


def main() -> None:
    tolerance = TaskTolerance(
        free=_stage(ManipulationPhase.FREE, (0.0, math.pi / 6.0, 0.0)),
        attached=_stage(ManipulationPhase.ATTACHED, (0.0, 0.0, math.pi / 4.0)),
    )
    np.testing.assert_array_equal(tolerance.free.ranged_axes, (False, True, False))
    np.testing.assert_array_equal(tolerance.attached.ranged_axes, (False, False, True))
    assert not tolerance.free.symmetric_limits_rad.flags.writeable

    observation = libero_style_observation(
        np.zeros(7), 0.08,
        np.zeros((480, 640, 3), dtype=np.uint8),
        np.zeros((480, 640, 3), dtype=np.uint8),
        "Place the blue block on the white plate",
    )
    assert observation["observation/state"].shape == (8,)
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
