from unittest.mock import patch

import pytest

from benchmark_full_tolerance_success import (
    TASK_IDS, classify, run_seed, selected_task_ids, summary, task_config,
)
from tasktol.data.task_sets import training_tasks


@pytest.mark.parametrize("task_success,rejected,expected", [(True, 0, True), (True, 1, False), (False, 0, False)])
def test_success_requires_task_and_optimizer(task_success, rejected, expected):
    success, reason = classify({"task_success": task_success, "optimizer_rejected_frames": rejected,
                                "termination_reason": "task_failed"})
    assert success is expected
    if rejected:
        assert reason == "optimizer_failure"


def test_runs_one_shared_rollout_without_search_or_5mm(tmp_path):
    config = {"robot": "panda", "tolerance_frame_mode": "realtime_nominal"}
    task = task_config(TASK_IDS[0])

    def fake(*args, **kwargs):
        assert args[5] == 42
        assert kwargs["oracle_stage_tolerance_limits_rad"][0] == pytest.approx(0.5235987756)
        assert kwargs["oracle_stage_tolerance_limits_rad"][1] == kwargs["oracle_stage_tolerance_limits_rad"][0]
        assert kwargs["robot_table_clearance_failure_m"] == 0
        assert kwargs["objective_settings_override"].ema_release_loss_weight == 0
        assert kwargs["preset_horizon"] == 1
        return {"task_success": True, "optimizer_rejected_frames": 0, "termination_reason": "success", "frames": 150}

    with patch("benchmark_full_tolerance_success._run_condition", side_effect=fake) as backend:
        row = run_seed(task, 42, str(tmp_path), config)
        assert run_seed(task, 42, str(tmp_path), config) == row
    assert backend.call_count == 1
    totals = summary([row], 100)
    assert totals["completed"] == 1
    assert totals["success"] == 1
    assert totals["expected"] == 300
    with pytest.raises(ValueError, match="Duplicate"):
        summary([row, row], 100)


def test_strict_uses_same_rollout_with_tolerance_disabled(tmp_path):
    config = {"robot": "panda", "tolerance_frame_mode": "realtime_nominal",
              "condition": "strict", "pre_post_limit_deg": 0}

    def fake(*args, **kwargs):
        assert args[6] == "strict"
        assert kwargs["oracle_stage_tolerance_limits_rad"] is None
        assert kwargs["objective_settings_override"].ema_release_loss_weight == 0
        assert kwargs["robot_table_clearance_failure_m"] == 0
        assert kwargs["preset_horizon"] == 1
        return {"task_success": True, "optimizer_rejected_frames": 0,
                "termination_reason": "success", "frames": 150}

    with patch("benchmark_full_tolerance_success._run_condition", side_effect=fake) as backend:
        row = run_seed(task_config(TASK_IDS[0]), 42, str(tmp_path), config)
    assert row["success"]
    assert backend.call_count == 1


def test_runtime_errors_are_recorded_separately(tmp_path):
    with patch("benchmark_full_tolerance_success._run_condition", side_effect=RuntimeError("test")):
        row = run_seed(task_config(TASK_IDS[2]), 0, str(tmp_path),
                       {"robot": "panda", "tolerance_frame_mode": "realtime_nominal"})
    assert row["runtime_error"] and not row["success"]
    assert summary([row], 100)["tasks"][2]["runtime_errors"] == 1


def test_retry_preserves_runtime_errors_and_uses_new_runtime_directory(tmp_path):
    task = task_config(TASK_IDS[0])
    config = {"robot": "panda", "tolerance_frame_mode": "realtime_nominal"}
    root = tmp_path / task["task_id"] / "seed_000"
    (root / "runtime").mkdir(parents=True)
    with patch("benchmark_full_tolerance_success._run_condition", side_effect=RuntimeError("interrupted")):
        failed = run_seed(task, 0, str(tmp_path), config)
    with patch("benchmark_full_tolerance_success._run_condition", return_value={
        "task_success": True, "optimizer_rejected_frames": 0, "termination_reason": "success", "frames": 1,
    }) as backend:
        assert run_seed(task, 0, str(tmp_path), config) == failed
        assert backend.call_count == 0
        retried = run_seed(task, 0, str(tmp_path), config, retry_runtime_errors=True)
    assert retried["success"]
    assert (root / "runtime_error_001.json").exists()
    assert backend.call_args.args[7] == root / "runtime_attempt_001"
    assert (root / "runtime").exists()


def test_remaining_covers_every_other_training_task_once():
    remaining = selected_task_ids("remaining")
    registered = {task.task_id for _, task in training_tasks()}
    assert not set(remaining).intersection(TASK_IDS)
    assert set(remaining) | set(TASK_IDS) == registered
    assert len(set(remaining)) == len(remaining)
    assert selected_task_ids("original") == TASK_IDS
    assert set(selected_task_ids("all")) == registered
    assert all(task_config(task_id)["task_id"] == task_id for task_id in remaining)


def test_selected_summary_includes_empty_tasks_and_correct_expected_count():
    selected = selected_task_ids("remaining")
    totals = summary([], 100, selected)
    assert totals["expected"] == len(selected) * 100
    assert totals["completed"] == 0
    assert tuple(task["task_id"] for task in totals["tasks"]) == selected
    with pytest.raises(ValueError, match="outside selected"):
        summary([{"task_id": TASK_IDS[0]}], 100, selected)
