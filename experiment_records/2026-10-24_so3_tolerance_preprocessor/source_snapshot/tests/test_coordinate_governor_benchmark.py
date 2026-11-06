"""Regression checks for the official-backend empty-workspace experiment."""

import json

import numpy as np
import pytest

from benchmark_tolerance_boundary_governor import audit_episode, run_empty
from tasktol.benchmark.environment import BenchmarkEnvironmentConfig


@pytest.mark.parametrize("budget", [0., -1., np.nan, np.inf, np.pi])
def test_benchmark_rejects_invalid_coordinate_budget(budget, tmp_path):
    with pytest.raises(ValueError, match="budget"):
        BenchmarkEnvironmentConfig(output_dir=tmp_path, maximum_release_coordinate_step_rad=budget)


def test_coordinate_governor_rejects_block_configuration(tmp_path):
    with pytest.raises(ValueError, match="single-step"):
        BenchmarkEnvironmentConfig(
            output_dir=tmp_path, maximum_release_coordinate_step_rad=np.radians(4.5), preset_horizon=2,
        )


def test_empty_closed_loop_recovers_zero_without_unlocking_strict_axes(tmp_path):
    result = run_empty("zero_z", "governed", 0, tmp_path, 4.5)
    assert result["finished"]
    assert result["frame_mode"] == "realtime_nominal"
    assert result["task_success"] is None
    assert result["active_scene_bodies"] == []
    assert not result["table_present"]
    assert result["accepted_frames"] == 24
    assert result["rejected_frames"] == 0
    assert result["accepted_violation_frames"] == 0
    assert result["mask_changes"] == 0
    assert result["accepted_max_extra_deg"] == pytest.approx(4.5, abs=1.e-4)
    assert result["strict_max_error_deg"] < .01
    assert result["corrected_boundary_frames"] > 0
    assert result["latest_requirement_satisfied_frames"] > 0
    # A real rollout is written by the maintained backend, rather than a
    # standalone geometric simulation masquerading as a closed-loop result.
    rollout = tmp_path / "empty" / "zero_z" / "governed" / "seed_00" / "rollout.json"
    audited = audit_episode(json.loads(rollout.read_text())["rollout"])
    assert audited["all_rejected_frames"] == 0
    assert audited["frame_error_deg"] < 1.e-6
    assert audited["carry_error_deg"] < 1.e-6
    assert audited["boundary_error_deg"] < 1.e-6
