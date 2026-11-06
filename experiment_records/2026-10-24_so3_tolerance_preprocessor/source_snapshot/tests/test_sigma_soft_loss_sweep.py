import json

import pytest

from benchmark_sigma_soft_loss_sweep import (
    CONDITIONS, METRICS, SOURCE, WEIGHTS, base_spec, condition_name,
    condition_spec, dump, load_points, read, summarize,
)


def test_sigma_sweep_preserves_the_selected_cohort_and_varies_only_sigma_objective():
    points = read(SOURCE)["points"]
    assert len(points) == 50
    assert (points[0]["task_id"],points[0]["seed"]) == ("geometry_region_cylinder_upright",127)
    assert len(CONDITIONS) == 11
    assert len({condition_name(k,w) for k,w in CONDITIONS}) == 11
    assert WEIGHTS == (0.0001,0.001,0.01,0.1,1)
    for point in points:
        spec = base_spec(point)
        assert spec.execution_mode == "kinematic"
        assert spec.seed == spec.environment_seed == point["seed"]
        assert spec.environment_randomization_probability == 1
        assert spec.kinematic_continue_after_table_contact
        for kind, weight in CONDITIONS:
            candidate = condition_spec(spec,kind,weight)
            assert candidate.sqp_loss_weights == (1,weight,0)
            assert candidate.sqp_squared_acceleration_weight == 0
            assert candidate.sqp_sigma_min_warning_threshold == 1
            assert candidate.sqp_sigma_min_reciprocal_epsilon == 0.001
            assert candidate.sqp_subtask_stage_negative_limits_deg == spec.sqp_subtask_stage_negative_limits_deg
            assert candidate.sqp_subtask_stage_positive_limits_deg == spec.sqp_subtask_stage_positive_limits_deg
            assert candidate.ipopt_max_iterations == 20
            assert candidate.sqp_max_time_s == 0


def test_sigma_summary_keeps_failures_out_of_means_and_pairs_the_actual_baseline(tmp_path):
    points = [dict(task_id="example",seed=s) for s in (1,2)]
    dump(tmp_path/"manifest.json",dict(points=points))
    for point in points:
        for kind, weight in CONDITIONS:
            complete = not (point["seed"] == 2 and kind == "B" and weight == 1)
            value = point["seed"]*10 + weight
            dump(tmp_path/"raw"/"example"/f"seed_{point['seed']:05d}"/(condition_name(kind,weight)+".json"),
                 dict(**point,rank=point["seed"],kind=kind,sigma_weight=weight,
                      trajectory_complete=complete,failure_kind=None if complete else "optimizer_or_backend_failure",
                      result=dict(trajectory_kinematics={m:value for m in METRICS},evaluation={})))
    result = summarize(tmp_path)
    assert result == dict(records=22,complete=21,failed=1)
    summary = read(tmp_path/"summary.json")
    assert summary["common_complete_cases"] == 1
    rows = [r for r in summary["paired"] if r["task_id"] == "overall" and r["kind"] == "B" and r["sigma_weight"] == 1]
    assert all(r["paired_cases"] == 1 for r in rows)
    assert all(r[METRICS[0]+"_baseline_mean"] == 10 for r in rows)
    assert all(r[METRICS[0]+"_change_percent"] == pytest.approx(10) for r in rows)
    assert len(read(tmp_path/"failures.json")) == 1


def test_standard_five_task_cohort_reuses_original_seeds_bounds_and_ema():
    points, source = load_points("standard_five_tasks")
    assert source.name == "manifest.json"
    assert len(points) == 250
    tasks = {p["task_id"] for p in points}
    assert tasks == {"geometry_plate_ball","geometry_plate_cylinder_upright_stable",
                     "geometry_plate_cylinder_lying_stable","cylinder_to_narrow_box","box_to_narrow_box"}
    for task in tasks:
        assert {p["seed"] for p in points if p["task_id"] == task} == set(range(50))
    for point in points:
        spec = base_spec(point)
        assert spec.sqp_loss_weights == (1,0,1)
        assert not spec.kinematic_check_table_collisions
        assert spec.sqp_symmetric_limits_deg == [30,30,30]
        for kind in ("A","B"):
            for weight in (.01,.1,1):
                candidate = condition_spec(spec,kind,weight)
                assert candidate.sqp_loss_weights == (1,weight,1)
                assert candidate.sqp_stage_rotation_masks == spec.sqp_stage_rotation_masks
                assert candidate.sqp_squared_acceleration_weight == 0


def test_summary_uses_manifest_conditions_instead_of_default_five_weight_grid(tmp_path):
    conditions = [("baseline",0),*((k,w) for w in (.01,.1,1) for k in ("A","B"))]
    dump(tmp_path/"manifest.json",dict(points=[dict(task_id="example",seed=0)],
         conditions=conditions,weights=[.01,.1,1],cohort="standard_five_tasks",ema_weight=1))
    for kind, weight in conditions:
        dump(tmp_path/"raw"/"example"/"seed_00000"/(condition_name(kind,weight)+".json"),
             dict(task_id="example",seed=0,rank=1,kind=kind,sigma_weight=weight,
                  trajectory_complete=True,failure_kind=None,
                  result=dict(trajectory_kinematics={m:1 for m in METRICS},evaluation={})))
    assert summarize(tmp_path) == dict(records=7,complete=7,failed=0)
    summary = read(tmp_path/"summary.json")
    assert summary["expected"] == 7 and summary["common_complete_cases"] == 1
    assert len([r for r in summary["statistics"] if r["task_id"] == "overall"]) == 7
    assert "+ 1 J_EMA" in (tmp_path/"report.md").read_text()
