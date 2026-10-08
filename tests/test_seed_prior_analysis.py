from copy import deepcopy

import numpy as np

from analyze_seed_pre_grid_prior import mixed_weights, normalized_caps, prior_scores, replay, sampled_order
from benchmark_seed_pre_grid_prior import TASK_IDS


def make_case(seed, best_index):
    points = [{"point_key": f"p{i}", "pre_caps_deg": [5 * i, 0, 0, 0, 0, 0],
               "success": True, "velocity_rad_s": 1.0 if i == best_index else 2.0}
              for i in range(7)]
    return {"task_id": TASK_IDS[0], "seed": seed, "points": points,
            "aligned_maximum_deg": [30, 0, 0, 0, 0, 0],
            "x": normalized_caps(points, [30, 0, 0, 0, 0, 0]),
            "active": np.array([True, False, False, False, False, False]),
            "near_optimal_keys": {"0.05": [f"p{best_index}"]}, "best": points[best_index]}


def test_prior_does_not_read_test_outcomes_or_test_optimum():
    test, donor = make_case(0, 0), make_case(1, 6)
    j, i, n = prior_scores(test, [donor])
    changed = deepcopy(test)
    changed["best"] = changed["points"][3]
    changed["near_optimal_keys"] = {"0.05": ["p3"]}
    for point in changed["points"]:
        point["success"] = False
        point["velocity_rad_s"] = None
    j2, i2, n2 = prior_scores(changed, [donor])
    np.testing.assert_allclose(j, j2)
    np.testing.assert_allclose(i, i2)
    assert n == n2 == 1
    assert np.argmax(j) == 6


def test_mixture_has_uniform_floor_and_samples_without_replacement():
    weights = mixed_weights(np.array([1.0, 0.0, 0.0]))
    assert weights.sum() == 1
    assert weights.min() >= 0.2 / 3
    order = sampled_order(weights, np.random.default_rng(0))
    assert sorted(order) == [0, 1, 2]


def test_leave_one_out_excludes_own_seed_and_exhausts_small_grid():
    result = replay([make_case(0, 0), make_case(1, 6)], repeats=5)
    for row in result["per_seed"]:
        assert row["donor_seed_count"] == 1
        if row["budget"] >= 7:
            assert row["actual_budget"] == 7
            assert row["hit_1pct_probability"] == 1
            assert row["conditional_mean_relative_regret"] == 0
