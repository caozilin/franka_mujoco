from itertools import product
from unittest.mock import patch

import pytest

from benchmark_custom_layout_pre_grid import (
    compact, fit_slices, grid_levels, point_key, point_requests, run_trial, slice_requests,
)


def test_grid_rounds_each_direction_down_and_keeps_zero():
    levels = grid_levels([26.14, 0, 9.9, 29.999999, 0.01, 4.9], 5)
    assert [x[-1] for x in levels] == [25, 0, 5, 30, 0, 0]
    assert levels[0] == [0, 5, 10, 15, 20, 25]
    assert len(list(product(*levels))) == 84
    with pytest.raises(ValueError):
        grid_levels([float("nan")] * 6, 5)


def test_high_background_uses_30_not_measured_max_and_preserves_anchor():
    config = {"levels_deg": [[0, 5]] * 6, "pre_mask": [1, 1, 1]}
    curves = slice_requests(config)
    assert curves["30"][0]["points"][0]["pre_caps_deg"] == [0, 30, 30, 30, 30, 30]
    requests = point_requests(config)
    assert point_key([30] * 6) in requests
    assert point_key([0] * 6) in requests


def test_fit_does_not_use_grid_success_to_select_predicted_minimum():
    config = {"levels_deg": [[0, 5], [0, 5], [0], [0], [0], [0]], "pre_mask": [1, 0, 0]}
    points = {}
    for key, caps in point_requests(config).items():
        points[key] = {"point_key": key, "pre_caps_deg": caps, "success": True,
                       "reason": "success", "runtime_error": False,
                       "velocity_rad_s": 10 - (caps[0] + caps[1]) / 10}
    failed_key = point_key([5, 5, 0, 0, 0, 0])
    points[failed_key].update(success=False, reason="optimizer_failure", velocity_rad_s=None)
    grid = [compact(points[point_key(caps)]) for caps in product(*config["levels_deg"])]
    results = fit_slices(config, grid, slice_requests(config), points)
    prediction = results["zero_background"]["predicted_best"]
    assert prediction["point_key"] == failed_key
    assert prediction["success"] is False
    assert results["zero_background"]["speed_regret_rad_s"] is None


def test_failed_full30_keeps_pre_release_statistics_and_null_metric(tmp_path):
    case = {"scene_id": "scene", "runtime_scene": "scene", "task_id": "task",
            "runtime_task": "task", "instruction": "task", "seed": 0, "robot": "panda"}
    config = {"case": case, "root": str(tmp_path), "snapshot": str(tmp_path / "layout.json"),
              "config_sha256": "test", "clearance_m": 0.005}
    payload = {"task_success": False, "optimizer_rejected_frames": 1,
               "termination_reason": "task_failed", "standard_metrics": {"velocity_rad_s": 0.1},
               "release_statistics": {"pregrasp": {"peak_directional_deg": [0, 5, 0, 0, 0, 0]}}}
    with patch("benchmark_custom_layout_pre_grid._run_condition", return_value=payload) as backend:
        row = run_trial(config, None)
        assert run_trial(config, None) == row
    assert backend.call_count == 1
    assert backend.call_args.kwargs["custom_layout_path"] == config["snapshot"]
    assert backend.call_args.kwargs["robot_table_clearance_failure_m"] == 0.005
    assert row["reason"] == "optimizer_failure"
    assert row["velocity_rad_s"] is None
    assert row["rollout"]["release_statistics"]["pregrasp"]["peak_directional_deg"][1] == 5
