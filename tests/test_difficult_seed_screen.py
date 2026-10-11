from unittest.mock import patch

import pytest

from benchmark_difficult_seed_screen import (
    TASKS, classify_pair, make_config, prepare, run_pair, task_summary, next_seed, import_source_pairs,
)


def trial(success=True, speed=.2, runtime_error=False):
    return dict(success=success, velocity_rad_s=speed if success else None, runtime_error=runtime_error)


def test_difficulty_selection_and_incomparable_nominal():
    assert classify_pair(trial(speed=.21), trial()) == (True, "full30_velocity_worse")
    assert classify_pair(trial(speed=.19), trial()) == (False, "full30_velocity_better_or_equal")
    assert not classify_pair(trial(speed=.2+5e-13), trial())[0]
    assert classify_pair(trial(False), trial())[0]
    assert classify_pair(trial(False), trial(False))[0]
    assert classify_pair(trial(), trial(False)) == (False, "nominal_failed_full30_passed_uncomparable")
    with pytest.raises(RuntimeError):
        classify_pair(trial(runtime_error=True), trial())
    with pytest.raises(ValueError):
        classify_pair(trial(speed=float("nan")), trial())


def test_all_ten_tasks_use_authored_masks_and_resume_identity(tmp_path):
    m = prepare(tmp_path, list(TASKS), 25, 5000)
    assert len(m["tasks"]) == 10
    assert m["environment_randomization_probability"] == 1.0
    assert m == prepare(tmp_path, list(TASKS), 25, 5000)
    for task in m["tasks"]:
        cfg = make_config(task, 0, tmp_path, m["backend_code_sha256"])
        assert cfg["execution_mode"] == "kinematic"
        assert cfg["clearance_m"] == .005
        assert cfg["environment_seed"] == 0
        assert cfg["environment_randomization_probability"] == 1.0
        for stage, mask in zip((cfg["full30_pre_caps_deg"], cfg["full30_post_caps_deg"]), task["declared_masks"]):
            assert stage == [30.0 if mask[i//2] else 0.0 for i in range(6)]
    with pytest.raises(ValueError):
        prepare(tmp_path, list(TASKS), 26, 5000)
    with pytest.raises(ValueError):
        prepare(tmp_path, list(TASKS), 25, 5000, False)


def test_inverse_sampling_and_baseline_failures_are_separate():
    rows = [dict(seed=i, selected=i in (2,4), category="full30_failed" if i == 2 else
        "full30_velocity_worse" if i == 4 else "full30_velocity_better_or_equal",
        comparable=i != 2, both_failed=i == 2,
        full30=dict(success=i != 2, reason="robot_table_clearance" if i == 2 else "success"),
        nominal=dict(success=i != 2)) for i in range(5)]
    s = task_summary(next(iter(TASKS)), rows, 2, 10)
    assert s["selected_seeds"] == [2,4]
    assert s["observed_difficulty_fraction"] == .4
    assert s["inverse_sampling_unbiased_probability"] == .25
    assert s["logical_backend_calls"] == 10
    assert s["both_failed"] == 1
    assert s["nominal_failed"] == 1
    assert s["full30_velocity_worse"] == 1
    assert s["observed_degradation_fraction_among_comparable"] == .25


def test_pair_reuses_existing_trial_backend_and_strict_switch(tmp_path):
    m = prepare(tmp_path, ["geometry_region_box_upright"], 2, 10)
    task = m["tasks"][0]
    # Use run_trial's actual configuration/bounds logic, mock only formal replay.
    payload = dict(task_success=True, optimizer_rejected_frames=0, termination_reason="success",
        executor_finished=True, frames=2, trajectory_metric_domains={"optimized_10hz":{"samples":2}},
        standard_metrics={"velocity_rad_s":.2},
        robot_table_clearance={"distribution":{"minimum_m":.006}},
        execution_mode="kinematic", physics_steps=0,
        declared_stage_rotation_masks=task["declared_masks"], release_statistics={})
    with patch("benchmark_custom_layout_pre_grid._run_kinematic_condition", return_value=payload) as backend:
        result = run_pair(task, 0, str(tmp_path), m["backend_code_sha256"])
        assert backend.call_count == 2
        assert backend.call_args_list[0].args[1:] == ([0,0,30,30,0,0], [0]*6)
        assert backend.call_args_list[1].args[1:] == ([0]*6, [0]*6)
        again = run_pair(task, 0, str(tmp_path), m["backend_code_sha256"])
        assert backend.call_count == 2
    assert result["new_backend_calls"] == 2
    assert again["new_backend_calls"] == 0
    assert result["row"] == again["row"]


def test_clearance_only_failed_full30_is_selected_without_partial_speed(tmp_path):
    m = prepare(tmp_path, ["geometry_region_box_upright"], 2, 10)
    task = m["tasks"][0]
    def replay(config, pre, post):
        return dict(task_success=True, optimizer_rejected_frames=0, termination_reason="success",
            executor_finished=True, frames=2, trajectory_metric_domains={"optimized_10hz":{"samples":2}},
            standard_metrics={"velocity_rad_s":.2}, execution_mode="kinematic", physics_steps=0,
            declared_stage_rotation_masks=task["declared_masks"], release_statistics={},
            robot_table_clearance={"distribution":{"minimum_m":.003 if any(pre) else .006}})
    with patch("benchmark_custom_layout_pre_grid._run_kinematic_condition", side_effect=replay):
        result = run_pair(task, 0, str(tmp_path), m["backend_code_sha256"])["row"]
    assert result["selected"] and result["category"] == "full30_failed"
    assert result["full30"]["reason"] == "robot_table_clearance"
    assert result["full30"]["velocity_rad_s"] is None
    assert result["velocity_difference_rad_s"] is None


def test_inverse_interval_inverts_stopping_distribution():
    from analyze_difficult_seed_screen import inverse_sampling_interval
    from scipy.stats import nbinom
    lower, upper = inverse_sampling_interval(25, 100)
    assert nbinom.cdf(75, 25, lower) == pytest.approx(.025)
    assert nbinom.sf(74, 25, upper) == pytest.approx(.025)
    assert inverse_sampling_interval(25,25)[1] == 1
    with pytest.raises(ValueError):
        inverse_sampling_interval(25,24)


@pytest.mark.parametrize("randomized", [False, True])
def test_shared_fk_entry_forwards_environment_seed_to_formal_backend(tmp_path, randomized):
    from benchmark_custom_layout_pre_grid import _run_kinematic_condition
    m = prepare(tmp_path, ["geometry_region_box_upright"], 2, 10, randomized)
    config = make_config(m["tasks"][0], 7, tmp_path, m["backend_code_sha256"], randomized)
    with patch("benchmark_custom_layout_pre_grid.run_counterfactual_trial", side_effect=RuntimeError("stop")) as backend:
        with pytest.raises(RuntimeError, match="stop"):
            _run_kinematic_condition(config, config["full30_pre_caps_deg"], config["full30_post_caps_deg"])
    spec = backend.call_args.args[0]
    assert spec.environment_seed == (7 if randomized else -1)
    assert spec.environment_randomization_probability == (1.0 if randomized else 0.0)
    assert spec.seed == 7


def test_explicit_exclusion_keeps_valid_denominator_and_skips_only_that_seed():
    rows = [dict(seed=s, selected=s in (2,4), category="full30_velocity_worse" if s in (2,4) else
        "full30_velocity_better_or_equal", comparable=True, both_failed=False,
        full30=dict(success=True,reason="success"), nominal=dict(success=True)) for s in (0,1,2,4)]
    assert next_seed(rows[:3], {3}, 10) == 4
    assert next_seed(rows, {3}, 10) == 5
    summary = task_summary(next(iter(TASKS)), rows, 2, 10, {3})
    assert summary["tested_seeds"] == 4
    assert summary["traversed_seed_indices"] == 5
    assert summary["excluded_seeds"] == [3]
    assert summary["observed_difficulty_fraction"] == .5
    assert summary["logical_backend_calls"] == 8


def test_import_reuses_raw_pairs_with_verified_provenance(tmp_path):
    source, output = tmp_path/"source", tmp_path/"output"
    m = prepare(source, ["geometry_region_box_upright"], 2, 10)
    task = m["tasks"][0]
    payload = dict(task_success=True, optimizer_rejected_frames=0, termination_reason="success",
        executor_finished=True, frames=2, trajectory_metric_domains={"optimized_10hz":{"samples":2}},
        standard_metrics={"velocity_rad_s":.2}, execution_mode="kinematic", physics_steps=0,
        declared_stage_rotation_masks=task["declared_masks"], release_statistics={},
        robot_table_clearance={"distribution":{"minimum_m":.006}})
    with patch("benchmark_custom_layout_pre_grid._run_kinematic_condition", return_value=payload):
        old = run_pair(task, 0, str(source), m["backend_code_sha256"])["row"]
    new = prepare(output, ["geometry_region_box_upright"], 2, 10, True,
                  [dict(task_id=task["task_id"],seed=3,reason="user exclusion")], source)
    assert import_source_pairs(output,new) == 1
    assert import_source_pairs(output,new) == 1
    import json
    row = json.loads((output/task["task_id"]/"seed_00000/pair.json").read_text())
    assert row["raw_trial_paths"] == old["raw_trial_paths"]
    assert row["config_sha256"] != old["config_sha256"]
    assert row["source_config_sha256"] == old["config_sha256"]
    assert (output/task["task_id"]/"seed_00003/excluded.json").exists()


@pytest.mark.parametrize("task_id", ["geometry_region_cylinder_lying", "geometry_region_box_lying"])
def test_domain_randomized_setup_records_exhausted_planning_without_exception(tmp_path, task_id):
    from tasktol.tasks.planning.types import PlanningInfeasibleError
    m = prepare(tmp_path, [task_id], 2, 10)
    # Seed 3 formerly had an off-table white target; after containment is
    # fixed it is no longer evidence of planning infeasibility. Inject only
    # the exhausted-branch outcome while retaining the real DR setup.
    with patch("tasktol.counterfactual.runner.PresetTaskExecutor.start",
               side_effect=PlanningInfeasibleError("No feasible branch")):
        result = run_pair(m["tasks"][0], 3, str(tmp_path), m["backend_code_sha256"])["row"]
    assert result["selected"] and result["both_failed"]
    assert result["category"] == "full30_failed"
    for stage in ("full30", "nominal"):
        r = result[stage]
        assert r["reason"] == "planning_infeasible"
        assert not r["trajectory_complete"] and not r["success"]
        assert r["velocity_rad_s"] is None
        assert r["minimum_table_clearance_m"] is None
        assert r["physics_steps"] == 0
        assert all(s["samples"] == 0 for s in r["release_statistics"].values())


def test_unexpected_backend_exception_keeps_original_error_not_missing_statistics(tmp_path):
    from types import SimpleNamespace
    from benchmark_custom_layout_pre_grid import run_trial
    m = prepare(tmp_path, ["geometry_region_box_upright"], 2, 10)
    cfg = make_config(m["tasks"][0], 0, tmp_path, m["backend_code_sha256"])
    failure = SimpleNamespace(termination_reason="runner_error:ValueError",
                              evaluation={"error":"unexpected programming error"})
    with patch("benchmark_custom_layout_pre_grid.run_counterfactual_trial", return_value=failure):
        r = run_trial(cfg,None)
    assert r["runtime_error"] and r["reason"] == "runtime_error"
    assert "unexpected programming error" in r["error"]
    assert "sqp_subtask_stage_release_extrema_deg" not in r["error"]


def test_formal_runner_distinguishes_planning_infeasibility_from_unknown_exception():
    from tasktol.counterfactual.runner import CounterfactualTrialSpec, run_counterfactual_trial
    from tasktol.tasks.planning.types import PlanningInfeasibleError
    spec = CounterfactualTrialSpec(scene="Geometry Region - Lying Cylinder",
        task="Place the object on the paper region",execution_mode="kinematic",angle_deg=0)
    expected = PlanningInfeasibleError("No feasible lying-object grasp/placement branch")
    expected.context = dict(declared_subtask_stage_rotation_masks=[[[1,1,0],[1,0,0]]],
                            domain_randomization={"test":"preserved"})
    with patch("tasktol.counterfactual.runner._setup_trial",side_effect=expected):
        r = run_counterfactual_trial(spec)
    assert r.termination_reason == "planning_infeasible"
    assert r.domain_randomization == {"test":"preserved"}
    assert r.evaluation["executed_frames"] == 0
    assert r.trajectory_kinematics["mean_joint_velocity_rad_s"] is None
    with patch("tasktol.counterfactual.runner._setup_trial",side_effect=ValueError("bug")):
        r = run_counterfactual_trial(spec)
    assert r.termination_reason == "runner_error:ValueError"
    assert r.evaluation["error"] == "bug"
