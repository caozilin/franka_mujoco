import json

import pytest

from benchmark_acceleration_objective_sweep import METRICS, TASK_IDS, WEIGHTS, _base_spec, summarize


def test_sweep_protocol_uses_seeded_fk_and_finite_30_degree_release():
    for task in TASK_IDS:
        spec = _base_spec(task, 7)
        assert spec.execution_mode == "kinematic"
        assert spec.seed == spec.environment_seed == 7
        assert spec.environment_randomization_probability == 1
        assert spec.sqp_loss_weights == (1, 0, 1)
        assert spec.sqp_symmetric_limits_deg == (30, 30, 30)
        assert not spec.sqp_unbounded_rotation
        assert not spec.kinematic_check_table_collisions
        assert spec.sqp_max_time_s == 0


def test_summary_excludes_failed_prefix_and_pairs_same_complete_cohort(tmp_path):
    for seed in (0, 1):
        folder = tmp_path / "raw" / TASK_IDS[0] / f"seed_{seed:02d}"
        folder.mkdir(parents=True)
        for weight in WEIGHTS:
            complete = not (seed == 1 and weight == 100)
            record = {
                "task_id": TASK_IDS[0], "seed": seed, "acceleration_weight": weight,
                "trajectory_complete": complete, "failure_kind": None if complete else "optimizer_or_backend_failure",
                "result": {"trajectory_kinematics": {name: 2 + seed*10 + weight for name in METRICS}, "evaluation": {"executed_frames": 5}},
            }
            (folder/f"acc_{weight:g}.json").write_text(json.dumps(record))
    assert summarize(tmp_path) == {"records": 10, "complete": 9, "failures": 1}
    payload = json.loads((tmp_path/"summary.json").read_text())
    rows = {r["acceleration_weight"]: r for r in payload["statistics"] if r["task_id"] == "overall"}
    assert rows[0][METRICS[0]+"_mean"] == 7
    assert rows[100][METRICS[0]+"_mean"] == 102
    paired = [r for r in payload["paired_common_cohort"] if r["task_id"] == "overall" and r["acceleration_weight"] == 100][0]
    assert paired["common_complete_seeds"] == 1
    assert paired[METRICS[0]+"_change_percent"] == pytest.approx(5000)
    failures = json.loads((tmp_path/"failures.json").read_text())
    assert failures[0]["prefix_metrics"][METRICS[0]] == 112
