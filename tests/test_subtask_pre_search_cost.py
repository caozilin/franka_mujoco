from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from benchmark_subtask_pre_search_cost import aggregate_costs, cost_from_statistics, long_tasks
from benchmark_full_tolerance_success import run_seed, task_config
from tasktol.benchmark.environment import BenchmarkEnvironmentConfig, MuJoCoVLABenchmarkEnvironment
from tasktol.tasks.phases import ManipulationPhase


def test_selected_subtask_bounds_are_isolated_without_mutating_plan(tmp_path):
    bounds = np.radians([30] * 6)
    stage = SimpleNamespace(rotation=SimpleNamespace(
        target_rotation_vector_base_rad=np.zeros(3), rotation_tolerance_bounds_rad=bounds),
        target_position_m=np.zeros(3))
    env = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=tmp_path, oracle_release_subtask_index=1))
    env._ground_truth_stage_plan = SimpleNamespace(subtasks=[object()], stable_stage=lambda phase, index: stage)
    for index in (0, 1, 2):
        env._active_subtask_index = index
        for phase in (ManipulationPhase.PREGRASP, ManipulationPhase.POSTGRASP):
            record = env._task_tolerance_ground_truth_record(phase)
            np.testing.assert_allclose(record["rotation_tolerance_rad"], bounds if index == 1 else np.zeros(6))
    np.testing.assert_allclose(bounds, np.radians([30] * 6))
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match="nonnegative integer"):
            BenchmarkEnvironmentConfig(output_dir=tmp_path, oracle_release_subtask_index=bad)


def test_cost_masks_strict_axes_and_counts_add_across_subtasks():
    a = cost_from_statistics({"samples": 5, "peak_directional_deg": [10, 15, 30, 10, 15, 30]}, [0, 1, 1])
    b = cost_from_statistics({"samples": 5, "peak_directional_deg": [10, 0, 0, 0, 0, 0]}, [1, 1, 1])
    assert a["grid_point_count"] == 7 * 3 * 4 * 7
    assert a["effective_dimensions"] == 4
    assert b["grid_point_count"] == 3
    result = aggregate_costs([a, b])
    assert result["grid_point_count_complete"] == a["grid_point_count"] + b["grid_point_count"]
    missing = cost_from_statistics(None, [1, 1, 1])
    result = aggregate_costs([a, missing])
    assert result["grid_point_count_complete"] is None
    assert result["unobserved"] == 1


def test_empty_pre_is_unknown_not_one_zero_grid_point():
    assert cost_from_statistics({"samples": 0, "peak_directional_deg": [0] * 6}, [1, 1, 1])["grid_point_count"] is None
    assert cost_from_statistics({"samples": 1, "peak_directional_deg": [0] * 6}, [1, 1, 1])["grid_point_count"] == 1
    assert sum(map(len, long_tasks().values())) == 7


def test_trial_selector_is_passed_to_existing_backend(tmp_path):
    task = task_config("round_handle_pot_pear_sequence")
    config = {"robot": "panda", "tolerance_frame_mode": "realtime_nominal", "oracle_release_subtask_index": 2}
    with patch("benchmark_full_tolerance_success._run_condition", return_value={
        "task_success": True, "optimizer_rejected_frames": 0, "termination_reason": "success", "frames": 1,
    }) as backend:
        run_seed(task, 48, str(tmp_path), config)
    assert backend.call_args.kwargs["oracle_release_subtask_index"] == 2
    assert backend.call_args.kwargs["robot_table_clearance_failure_m"] == 0
