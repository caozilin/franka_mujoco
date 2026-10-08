import json
from pathlib import Path
from unittest.mock import patch

import pytest

from benchmark_coupled_layout_pre_grid import point_worker, save_summary


@pytest.mark.parametrize("rejected", [0, 1])
def test_grid_varies_only_selected_sides_and_matches_annotation_backend(tmp_path, rejected):
    config = {
        "root": str(tmp_path), "direction_indices": [2, 1],
        "initial_pre_bounds_deg": [5.47, 24.14, 30, 0, 0, 0],
        "caps_deg": [[30, 28, 0], [24, 22, 0]],
        "post_bounds_deg": [2, 30, 0, 0, 0, 0],
        "nominal_velocity_rad_s": 1.0, "custom_layout_path": "layout.json",
        "frame_mode": "realtime_nominal",
        "source_config": {"scene_id": "s", "runtime_scene": "S", "task_id": "t",
                          "runtime_task": "T", "instruction": "do", "seed": 0, "robot": "panda"},
    }
    def run(*args, **kw):
        assert kw["robot_table_clearance_failure_m"] == 0.005
        assert kw["objective_settings_override"].ema_release_loss_weight == 0
        assert kw["ipopt_settings"].max_cpu_time_s == 1e6
        return {"task_success": True, "optimizer_rejected_frames": rejected,
                "termination_reason": "success",
                "trajectory_metric_domains": {"optimized_10hz": {"mean_joint_movement_rad": 0.05}}}
    with patch("benchmark_coupled_layout_pre_grid._run_condition", side_effect=run):
        result = point_worker(config, 1, 2)
    assert result["pre_bounds_deg"] == [5.47, 0, 28, 0, 0, 0]
    assert result["success"] == (not rejected)
    assert result["velocity_change_rad_s"] == pytest.approx(-0.5)
    save_summary(config, [result])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert (summary["best_successful_point"] is not None) == (not rejected)
