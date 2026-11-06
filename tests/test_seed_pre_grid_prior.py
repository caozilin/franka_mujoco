import json
from unittest.mock import patch

from tasktol.data.annotation_io import write_json
from benchmark_custom_layout_pre_grid import run_trial
from benchmark_seed_pre_grid_prior import TASK_IDS, finish_case, select_seeds


def test_selection_keeps_degraded_seeds_before_failure_fill():
    pairs = [{"task_id": task, "seed": s, "outcome": "worse" if s < 3 else "release_failed",
              "release_success": s < 3, "relative_change_vs_strict": 0.1 if s < 3 else None}
             for task in TASK_IDS for s in range(100)]
    selected = select_seeds(pairs)
    assert selected == select_seeds(list(reversed(pairs)))
    for rows in selected.values():
        assert len(rows) == 50
        assert len({r["seed"] for r in rows}) == 50
        assert {0, 1, 2} <= {r["seed"] for r in rows}
        assert sum(r["selection_category"] == "historical_full30_failed" for r in rows) == 47


def test_strict_reference_and_runtime_retry_preserve_old_outputs(tmp_path):
    case = {"scene_id": "s", "runtime_scene": "s", "task_id": "t", "runtime_task": "t",
            "instruction": "t", "seed": 0, "robot": "panda"}
    config = {"case": case, "root": str(tmp_path), "snapshot": None,
              "config_sha256": "test", "clearance_m": 0.005}
    payload = {"task_success": True, "optimizer_rejected_frames": 0,
               "termination_reason": "success", "standard_metrics": {"velocity_rad_s": 0.2}}
    with patch("benchmark_custom_layout_pre_grid._run_condition", side_effect=RuntimeError("interrupted")):
        assert run_trial(config, None, strict=True)["runtime_error"]
    (tmp_path / "runtime" / "nominal_strict").mkdir(parents=True)
    with patch("benchmark_custom_layout_pre_grid._run_condition", return_value=payload) as backend:
        row = run_trial(config, None, strict=True, retry_runtime_errors=True)
    assert row["success"]
    assert backend.call_args.args[6] == "strict"
    assert backend.call_args.args[7].name == "nominal_strict_attempt_001"
    assert backend.call_args.kwargs["oracle_stage_tolerance_limits_rad"] is None
    assert backend.call_args.kwargs["oracle_stage_tolerance_bounds_rad"] is None
    assert (tmp_path / "trials" / "nominal_strict_runtime_error_001.json").exists()


def test_empty_feasible_domain_has_no_best_or_failed_metric(tmp_path):
    config = {"root": str(tmp_path), "config_sha256": "test", "case": {"task_id": "t", "seed": 1},
              "levels_deg": [[0]] * 6, "aligned_maximum_deg": [0] * 6,
              "measured_peak_directional_deg": [0] * 6, "baseline_success": False,
              "baseline_reason": "optimizer_failure"}
    row = {"config_sha256": "test", "point_key": "pre_0_0_0_0_0_0", "pre_caps_deg": [0] * 6,
           "runtime_error": False, "success": False, "reason": "optimizer_failure", "velocity_rad_s": None}
    write_json(tmp_path / "trials" / "pre_0_0_0_0_0_0.json", row)
    write_json(tmp_path / "trials" / "nominal_strict.json", {**row, "point_key": "nominal_strict",
               "success": True, "velocity_rad_s": 0.2})
    write_json(tmp_path / "trials" / "baseline_30.json", {**row, "rollout": {}})
    result = finish_case(config)
    assert result["best"] is None
    assert result["nominal"]["success"]
    assert result["near_optimal_keys"] == {"0.01": [], "0.05": [], "0.1": []}
    assert json.loads((tmp_path / "grid_points.json").read_text())["points"][0]["velocity_rad_s"] is None
