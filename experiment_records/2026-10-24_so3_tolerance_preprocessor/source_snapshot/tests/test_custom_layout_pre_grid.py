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
    assert backend.call_args.kwargs["record_robot_table_clearance"] is False
    assert row["reason"] == "optimizer_failure"
    assert row["velocity_rad_s"] is None
    assert row["rollout"]["release_statistics"]["pregrasp"]["peak_directional_deg"][1] == 5


def test_optional_clearance_recording_uses_the_same_backend(tmp_path):
    case = {"scene_id": "scene", "runtime_scene": "scene", "task_id": "task",
            "runtime_task": "task", "instruction": "task", "seed": 0, "robot": "panda"}
    config = {"case": case, "root": str(tmp_path), "snapshot": None,
              "config_sha256": "clearance", "clearance_m": 0.005,
              "record_robot_table_clearance": True}
    payload = {"task_success": True, "optimizer_rejected_frames": 0,
               "termination_reason": "success", "standard_metrics": {"velocity_rad_s": 0.1}}
    with patch("benchmark_custom_layout_pre_grid._run_condition", return_value=payload) as backend:
        run_trial(config, None)
    assert backend.call_args.kwargs["record_robot_table_clearance"] is True
    assert backend.call_args.kwargs["robot_table_clearance_failure_m"] == 0.005


@pytest.mark.parametrize("samples,complete", [(10, True), (3, False)])
def test_annotation_clearance_is_final_constraint_not_physics_abort(tmp_path, samples, complete):
    case = {"scene_id": "scene", "runtime_scene": "scene", "task_id": "task",
            "runtime_task": "task", "instruction": "task", "seed": 0, "robot": "panda"}
    config = {"case": case, "root": str(tmp_path), "snapshot": None,
              "config_sha256": "constraint_only", "clearance_m": 0.005,
              "record_robot_table_clearance": True, "constraint_only_clearance_recording": True}
    payload = {"task_success": True, "optimizer_rejected_frames": 0, "frames": 10,
               "executor_finished": True, "termination_reason": "success",
               "standard_metrics": {"velocity_rad_s": 0.3},
               "trajectory_metric_domains": {"optimized_10hz": {"samples": samples}},
               "robot_table_clearance": {"distribution": {"minimum_m": 0.003}}}
    with patch("benchmark_custom_layout_pre_grid._run_condition", return_value=payload) as backend:
        row = run_trial(config, None)
    assert backend.call_args.kwargs["robot_table_clearance_failure_m"] == 0.0
    assert backend.call_args.kwargs["record_robot_table_clearance"] is True
    assert row["annotation_clearance_pass"] is False
    assert row["trajectory_complete"] is complete
    assert row["success"] is False
    assert row["velocity_rad_s"] is None
    assert row["rollout"]["standard_metrics"]["velocity_rad_s"] == 0.3


@pytest.mark.parametrize('normalized_sigma', [None, .123])
def test_kinematic_bounds_and_peaks_are_isolated_per_semantic_subtask(normalized_sigma):
    from benchmark_custom_layout_pre_grid import _run_kinematic_condition
    from tasktol.counterfactual.runner import CounterfactualTrialResult
    cfg=dict(case=dict(runtime_scene='scene',runtime_task='task',robot='panda',seed=7),
        snapshot=None,ipopt_max_iterations=20,semantic_subtask_index=1,semantic_subtask_count=3)
    def backend(spec):
        zero=((0,0,0),(0,0,0))
        assert spec.sqp_subtask_stage_rotation_masks==(zero,((1,1,0),(0,0,1)),zero)
        assert spec.sqp_subtask_stage_negative_limits_deg==(zero,((10,5,0),(0,0,20)),zero)
        assert spec.sqp_subtask_stage_positive_limits_deg==(zero,((0,0,0),(0,0,0)),zero)
        evaluation=dict(backend='kinematic_collision_checked',physics_steps=0,trajectory_complete=True,
            executed_frames=10,optimizer_feasible=True,
            sqp_subtask_stage_release_extrema_deg=[{stage:dict(negative=[i,i,i],positive=[0,0,0])
                for stage in ('pregrasp','postgrasp')} for i in range(3)],
            sqp_subtask_stage_release_sample_counts=[dict(pregrasp=i,postgrasp=i) for i in range(3)],
            declared_subtask_stage_rotation_masks=[[[0]*3]*2,[[1,1,0],[0,0,1]],[[0]*3]*2])
        return CounterfactualTrialResult(spec=spec,success=True,task_success=True,target_reached=True,
            termination_reason='kinematic_success',target_rotation_error_deg=0,
            nominal_target_rotation_vector_base_rad=(0,0,0),counterfactual_target_rotation_vector_base_rad=(0,0,0),
            tolerance_frame_rotation_vector_base_rad=(0,0,0),evaluation=evaluation,
            trajectory_kinematics=dict(mean_joint_velocity_rad_s=.3,mean_joint_acceleration_rad_s2=.4,mean_manipulability=.5,
                minimum_sigma_min_full=.01,minimum_sigma_min_velocity_normalized=normalized_sigma))
    with patch('benchmark_custom_layout_pre_grid.run_counterfactual_trial',side_effect=backend) as mock:
        payload=_run_kinematic_condition(cfg,[10,0,5,0,0,0],[0,0,0,0,20,0])
    assert mock.call_count==1
    assert payload['release_statistics']['pregrasp']['peak_directional_deg']==[1,0,1,0,1,0]
    assert payload['semantic_subtask_index']==1
    assert payload['release_statistics']['pregrasp']['samples']==1
    assert payload['standard_metrics']['sigma_min']==normalized_sigma
