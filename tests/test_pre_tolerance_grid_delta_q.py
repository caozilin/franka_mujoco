from __future__ import annotations

import numpy as np

from benchmark_pre_tolerance_grid_delta_q import (
    _continuous_phase_metrics,
    _descending_axis_caps,
    _pre_cap_grid,
    _release_statistics,
)
from tasktol.tasks.phases import ManipulationPhase


def test_pre_cap_grid_uses_seed_specific_one_degree_decay() -> None:
    grid = _pre_cap_grid(
        np.array((False, True, True)),
        np.array((99.0, 2.4, -1.2)),
    )

    assert len(grid) == 12
    assert grid[0] == (0.0, 2.4, 1.2)
    assert grid[-1] == (0.0, 0.0, 0.0)
    assert all(value[0] == 0.0 for value in grid)


def test_axis_caps_preserve_exact_start_and_zero_endpoint() -> None:
    assert _descending_axis_caps(2.4) == (2.4, 1.4, 0.4, 0.0)
    assert _descending_axis_caps(0.0) == (0.0,)


def test_release_statistics_record_sum_peak_and_variation() -> None:
    values = np.radians(np.array(((1.0, -2.0, 0.0), (3.0, 1.0, 0.0))))
    result = _release_statistics(values)

    np.testing.assert_allclose(result["signed_sum_deg"], (4.0, -1.0, 0.0))
    np.testing.assert_allclose(result["absolute_sum_deg"], (4.0, 3.0, 0.0))
    np.testing.assert_allclose(result["peak_absolute_deg"], (3.0, 2.0, 0.0))
    np.testing.assert_allclose(result["cumulative_variation_deg"], (3.0, 5.0, 0.0))
    np.testing.assert_allclose(result["final_signed_deg"], (3.0, 1.0, 0.0))


class _State:
    manipulability = 0.5


class _Kinematics:
    def evaluate(self, q, **kwargs):
        return _State()


def test_phase_metrics_keep_derivatives_across_stage_boundary() -> None:
    plan = np.array(((0.0,), (1.0,), (3.0,)))
    phases = (
        ManipulationPhase.PREGRASP,
        ManipulationPhase.GRASP,
        ManipulationPhase.POSTGRASP,
    )

    result = _continuous_phase_metrics(_Kinematics(), plan, phases)

    assert result["pregrasp"].mean_joint_velocity_rad_s == 0.0
    assert result["postgrasp"].mean_joint_velocity_rad_s == 20.0
    assert result["postgrasp"].mean_joint_acceleration_rad_s2 == 100.0
    assert result["overall"].mean_joint_velocity_rad_s == 15.0
    assert result["overall"].mean_joint_acceleration_rad_s2 == 100.0
    assert result["overall"].mean_joint_jerk_rad_s3 == 0.0
