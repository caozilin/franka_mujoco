from __future__ import annotations

from dataclasses import asdict

import numpy as np

from benchmark_upright_cylinder_pre_tolerance_greedy_velocity import (
    reduce_largest_bound,
    velocity_only_objective,
)


def test_reduce_largest_bound_uses_stable_tie_break_and_one_degree_step() -> None:
    update = reduce_largest_bound(np.array((2.0, 3.0, 3.0, 0.0, 1.0, 0.0)))

    assert update is not None
    bounds, index = update
    assert index == 1
    np.testing.assert_allclose(bounds, (2.0, 2.0, 3.0, 0.0, 1.0, 0.0))


def test_reduce_largest_bound_clamps_to_zero() -> None:
    bounds, index = reduce_largest_bound(
        np.array((0.4, 0.0, 0.0, 0.0, 0.0, 0.0)),
    )

    assert index == 0
    np.testing.assert_allclose(bounds, np.zeros(6))
    assert reduce_largest_bound(bounds) is None


def test_velocity_only_objective_zeroes_every_other_soft_loss() -> None:
    weights = asdict(velocity_only_objective())

    assert weights.pop("velocity_weight") == 1.0
    conditioning = weights.pop("conditioning")
    weights.pop("sigma_min_length_scale_m")
    weights.pop("sigma_min_loss_kind")
    weights.pop("sigma_min_warning_threshold")
    weights.pop("sigma_min_reciprocal_epsilon")
    weights.pop("release_loss_power")
    assert not conditioning["enabled"]
    assert all(value == 0.0 for value in weights.values())
