from pathlib import Path

import numpy as np
import pytest

from benchmark_ipopt_single_step_speed import compare_pair, require_available_variant, run_one, write_json


def save_case(folder, variant, *, success=True, frames=1):
    target = folder / variant
    row = dict(task_id="test", seed=0, condition="strict", budget="production",
        initial_qpos=[0.], initial_qvel=[0.], statuses=["ok"] * frames,
        phases=["pregrasp"] * frames, subtasks=[0] * frames,
        positive_ema_cost_frames=0,
        physics_state_digest=dict(steps=100 * frames, sha256="same"),
        controller_wall_ms=dict(p50=1., p95=2.),
        ema_scalar_profile=dict(fraction_of_controller_time=0.),
        result=dict(task_success=success, frames=frames, executor_finished=True,
            optimizer_rejected_frames=0, trajectory_metric_domains=dict(actual_1khz={}),
            task_evaluation=dict(success=success)))
    write_json(target / "result.json", row)
    np.savez_compressed(target / "trace.npz", q_command=np.zeros((frames, 7)))


@pytest.mark.parametrize("relative", (False, True))
def test_pair_comparison_accepts_relative_and_external_output_paths(tmp_path, monkeypatch, relative):
    folder = tmp_path / "case"
    save_case(folder, "baseline")
    save_case(folder, "optimized")
    if relative:
        monkeypatch.chdir(tmp_path)
        folder = Path("case")
    pair = compare_pair(folder)
    assert Path(pair["folder"]).is_absolute()
    assert pair["same_initial_state"]
    assert pair["same_physics_digest"]
    assert pair["physics_steps"] == [100, 100]
    assert pair["max_absolute_difference"]["q_command"] == 0.


def test_pair_comparison_preserves_failure_and_truncation(tmp_path):
    save_case(tmp_path, "baseline", frames=2)
    save_case(tmp_path, "optimized", success=False)
    pair = compare_pair(tmp_path)
    assert pair["success"] == [True, False]
    assert pair["frames"] == [2, 1]
    assert not pair["same_success"]
    assert not pair["same_phases"]
    assert not pair["same_physics_digest"]
    assert pair["max_absolute_difference"]["q_command"] is None


def test_withdrawn_candidate_cannot_be_silently_replaced_by_current_code(tmp_path):
    write_json(tmp_path / "WITHDRAWN.json", {"status": "withdrawn"})
    output = tmp_path / "new_run"
    with pytest.raises(RuntimeError, match="withdrawn"):
        run_one(None, None, 0, "strict", "optimized", "production", output,
                baseline_record=tmp_path)
    assert not output.exists()
    require_available_variant("restored", tmp_path)
