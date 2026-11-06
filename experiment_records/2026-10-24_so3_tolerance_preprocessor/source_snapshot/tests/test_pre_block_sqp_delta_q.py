from __future__ import annotations

import numpy as np

from benchmark_pre_block_sqp_delta_q import _mean_metric_ratios
from benchmark_single_sqp_delta_q import _conditions


def test_block_ablation_uses_the_same_two_objective_profiles() -> None:
    conditions = {condition.name: condition.objective for condition in _conditions()}

    assert conditions["original_release_loss_0"].release_loss_weight == 0.0
    nonzero = {
        name: value
        for name, value in vars(conditions["delta_q_squared_only"]).items()
        if name.endswith("_weight") and value != 0.0
    }
    assert nonzero == {"squared_delta_q_weight": 1.0}


def test_mean_metric_ratios_uses_final_guarded_plan() -> None:
    records = [
        {
            "final_ratio_to_warm_start": {
                "metric_ratios": {
                    "mean_joint_velocity_rad_s": 0.8,
                    "mean_joint_acceleration_rad_s2": 0.9,
                    "mean_joint_jerk_rad_s3": 1.1,
                    "mean_manipulability": 1.2,
                },
            },
        },
        {
            "final_ratio_to_warm_start": {
                "metric_ratios": {
                    "mean_joint_velocity_rad_s": 1.0,
                    "mean_joint_acceleration_rad_s2": 1.1,
                    "mean_joint_jerk_rad_s3": 0.9,
                    "mean_manipulability": 0.8,
                },
            },
        },
    ]

    ratios = _mean_metric_ratios(records)

    assert ratios is not None
    np.testing.assert_allclose(tuple(ratios.values()), (0.9, 1.0, 1.0, 1.0))
