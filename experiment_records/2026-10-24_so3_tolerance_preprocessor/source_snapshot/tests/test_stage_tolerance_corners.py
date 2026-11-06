from itertools import product
from unittest.mock import patch

import numpy as np
import pytest

from benchmark_custom_layout_pre_grid import run_trial
from benchmark_paper_cbo import SpearmintGridSearch, pack, unpack
from prepare_spearmint_reference import DEFAULT_CACHE
from benchmark_stage_tolerance_corners import initial_design, stage_config, STAGE_ORDER
from tasktol.tolerance.grid import upward_aligned_maxima, box_corner_initial_caps


def test_upward_alignment_and_hard_ceiling():
    peaks = [26.14, 0, 9.9, 30.000001, 0.01, 45.51]
    assert upward_aligned_maxima(peaks) == (30, 0, 10, 30, 5, 30)
    assert upward_aligned_maxima([1e-7, 5.000001, 5.00002]) == (0, 5, 10)
    for peaks, step in (([float("nan")], 5), ([-1], 5), ([0], 0), ([5], 7)):
        with pytest.raises(ValueError):
            upward_aligned_maxima(peaks, step)


@pytest.mark.parametrize("k,count", [(0,1), (1,2), (2,4), (3,8), (4,10), (5,12), (6,14)])
def test_corner_counts_and_deterministic_order(k, count):
    maximum = [5]*(k)+[0]*(6-k)
    points = box_corner_initial_caps(maximum)
    assert len(points) == count
    assert points[0] == (0,)*6
    if k:
        assert points[1] == tuple(maximum)
    assert points == box_corner_initial_caps(maximum)
    assert all(all(v in (0, maximum[i]) for i,v in enumerate(p)) for p in points)


def test_design_signed_dimensions_and_authored_mask():
    design = initial_design([2, 8, 25, 3, 0, 0], [1, 0, 0])
    assert design["aligned_maximum_deg"] == [5, 10, 0, 0, 0, 0]
    assert design["effective_dimensions"] == 2
    assert design["theoretical_initial_count"] == 6
    assert design["unique_initial_count"] == 4
    assert design["initial_caps_deg"] == [[0]*6, [5,10,0,0,0,0], [5,0,0,0,0,0], [0,10,0,0,0,0]]


def test_post_first_and_pre_keeps_selected_post(tmp_path):
    base = {"pre_mask":[1,1,0], "post_mask":[1,0,0]}
    assert STAGE_ORDER == ("postgrasp", "pregrasp")
    post = stage_config(base, "postgrasp", tmp_path)
    assert post["fixed_pre_caps_deg"] == [0]*6
    pre = stage_config(base, "pregrasp", tmp_path, fixed_post=[5,10,0,0,0,0])
    assert pre["fixed_post_caps_deg"] == [5,10,0,0,0,0]
    with pytest.raises(ValueError):
        stage_config(base, "postgrasp", tmp_path, fixed_pre=[5]*6)
    with pytest.raises(ValueError):
        stage_config(base, "pregrasp", tmp_path, fixed_post=[35]*6)


def test_explicit_corners_drive_shared_search_and_checkpoint_validation():
    caps = [list(p) for p in product((0,5,10), repeat=3)]
    initials = box_corner_initial_caps([10]*3)
    kwargs = dict(initial_caps=initials, objective_normalization="initial_feasible")
    full = SpearmintGridSearch(caps, 3, **kwargs)
    for point in initials:
        i = full.ask()
        assert tuple(caps[i]) == point
        full.tell(i, True, 1+sum(point)/100)
    assert full.initial_points == 8
    state = unpack(pack(full.state))
    resumed = SpearmintGridSearch(caps, 3, state=state, **kwargs)
    assert resumed.state["initial_design"] == full.state["initial_design"]
    with pytest.raises(ValueError):
        SpearmintGridSearch(caps, 3, state=unpack(pack(state)))
    with pytest.raises(ValueError):
        SpearmintGridSearch(caps, 3, state=unpack(pack(state)), initial_caps=initials[::-1],
                            objective_normalization="initial_feasible")


@pytest.mark.skipif(not (DEFAULT_CACHE/"provenance.json").exists(), reason="Author implementation not prepared")
def test_corner_cbo_fresh_and_mid_initial_resume_are_identical():
    caps = [list(p) for p in product((0,5,10), repeat=3)]
    kwargs = dict(initial_caps=box_corner_initial_caps([10]*3),
                  objective_normalization="initial_feasible", burnin=2, mcmc_iters=2)
    def advance(search, steps):
        for _ in range(steps):
            i = search.ask()
            success = sum(caps[i]) <= 20
            search.tell(i, success, 1+sum((v-5)**2 for v in caps[i])/100 if success else None)
    full = SpearmintGridSearch(caps, 31, **kwargs)
    advance(full, 11)
    partial = SpearmintGridSearch(caps, 31, **kwargs)
    advance(partial, 3)
    resumed = SpearmintGridSearch(caps, 31, state=unpack(pack(partial.state)), **kwargs)
    advance(resumed, 8)
    assert pack(full.state) == pack(resumed.state)


@pytest.mark.parametrize("stage", ["postgrasp", "pregrasp"])
def test_trial_uses_explicit_stage_bounds_and_shared_backend(tmp_path, stage):
    case = dict(scene_id="scene", runtime_scene="scene", task_id="task", runtime_task="task",
                instruction="task", seed=0, robot="panda")
    base = dict(case=case, snapshot=None, config_sha256="test", clearance_m=0.005,
                pre_mask=[1,1,0], post_mask=[1,0,0])
    config = stage_config(base, stage, tmp_path, fixed_post=[10,5,0,0,0,0] if stage=="pregrasp" else None)
    payload = dict(task_success=True, optimizer_rejected_frames=0, termination_reason="success",
                   standard_metrics={"velocity_rad_s":0.1})
    with patch("benchmark_custom_layout_pre_grid._run_condition", return_value=payload) as backend:
        baseline = run_trial(config, None)
        zero = run_trial(config, [0]*6)
        selected = 0 if stage=="pregrasp" else 1
        bounds = backend.call_args_list[0].kwargs["oracle_stage_tolerance_bounds_rad"]
        expected = [30,30,30,30,0,0] if stage=="pregrasp" else [30,30,0,0,0,0]
        np.testing.assert_allclose(np.degrees(bounds[selected]), expected)
        assert backend.call_args_list[0].kwargs["oracle_stage_tolerance_limits_rad"] is None
        np.testing.assert_allclose(backend.call_args_list[1].kwargs["oracle_stage_tolerance_bounds_rad"][selected], 0)
    assert zero["selected_caps_deg"] == [0]*6
    if stage=="postgrasp":
        assert baseline["pre_caps_deg"] == [0]*6
        assert zero["pre_caps_deg"] == [0]*6
    else:
        assert baseline["post_caps_deg"] == [10,5,0,0,0,0]
        assert zero["post_caps_deg"] == [10,5,0,0,0,0]


def test_solver_failure_without_clearance_is_not_runtime_error(tmp_path):
    case = dict(scene_id="scene", runtime_scene="scene", task_id="task", runtime_task="task",
                instruction="task", seed=0, robot="panda")
    config = stage_config(dict(case=case, snapshot=None, config_sha256="failure", clearance_m=0.005,
                record_robot_table_clearance=True, constraint_only_clearance_recording=True,
                pre_mask=[1,0,0], post_mask=[1,0,0]), "postgrasp", tmp_path)
    payload = dict(task_success=False, optimizer_rejected_frames=1, executor_finished=False, frames=0,
            trajectory_metric_domains={"optimized_10hz":{"samples":0}}, termination_reason="optimizer_failure",
            standard_metrics={"velocity_rad_s":None}, robot_table_clearance={"distribution":{"minimum_m":None}})
    with patch("benchmark_custom_layout_pre_grid._run_condition", return_value=payload):
        row = run_trial(config, None)
    assert not row["runtime_error"]
    assert not row["success"]
    assert row["reason"] == "optimizer_failure"
    assert row["velocity_rad_s"] is None


def test_reverse_post_passes_nonzero_pre_to_shared_backend(tmp_path):
    case = dict(scene_id="scene", runtime_scene="scene", task_id="task", runtime_task="task",
                instruction="task", seed=0, robot="panda")
    fixed = [5,10,15,20,0,0]
    config = stage_config(dict(case=case, snapshot=None, config_sha256="reverse",
        clearance_m=.005, pre_mask=[1,1,0], post_mask=[0,0,1]), "postgrasp", tmp_path,
        fixed_pre=fixed, allow_nonzero_fixed_pre=True)
    payload = dict(task_success=True, optimizer_rejected_frames=0, termination_reason="success",
                   standard_metrics={"velocity_rad_s":.2})
    with patch("benchmark_custom_layout_pre_grid._run_condition", return_value=payload) as backend:
        row = run_trial(config, [0,0,0,0,20,25])
    assert row["pre_caps_deg"] == fixed
    bounds = backend.call_args.kwargs["oracle_stage_tolerance_bounds_rad"]
    np.testing.assert_allclose(np.degrees(bounds[0]), fixed)
    np.testing.assert_allclose(np.degrees(bounds[1]), [0,0,0,0,20,25])


def test_pure_trial_uses_existing_kinematic_backend_and_final_annotation_gate(tmp_path):
    from tasktol.counterfactual.runner import CounterfactualTrialResult, CounterfactualTrialSpec
    case = dict(scene_id="scene", runtime_scene="scene", task_id="task", runtime_task="task",
                instruction="task", seed=34, robot="panda")
    config = stage_config(dict(case=case, snapshot="original-layout.json", config_sha256="kinematic",
                execution_mode="kinematic", clearance_m=0.005, ipopt_max_iterations=20,
                record_robot_table_clearance=True, constraint_only_clearance_recording=True,
                pre_mask=[1,1,0], post_mask=[1,1,0]), "postgrasp", tmp_path)
    metrics = dict(samples=10, mean_joint_velocity_rad_s=0.3, mean_joint_acceleration_rad_s2=1,
                   mean_manipulability=0.1)
    evaluation = dict(backend="kinematic_collision_checked", physics_steps=0,
        trajectory_complete=True, executed_frames=10, optimizer_feasible=True,
        sqp_subtask_stage_release_extrema_deg=[dict(subtask_index=0,
            pregrasp=dict(negative=[0]*3, positive=[0]*3),
            postgrasp=dict(negative=[1,3,0], positive=[2,4,0]))],
        sqp_subtask_stage_release_sample_counts=[dict(subtask_index=0,pregrasp=4,postgrasp=6)],
        declared_subtask_stage_rotation_masks=[[[1,1,0],[1,1,0]]],
        robot_table_clearance=dict(distribution=dict(minimum_m=0.003)),
        clearance_domain="solved_joint_positions_10hz_fk; no physics/interpolation")
    result = CounterfactualTrialResult(CounterfactualTrialSpec(), True, True, True,
        "kinematic_success", 0, (0,0,0), (0,0,0), (0,0,0), evaluation,
        trajectory_kinematics=metrics)
    with patch("benchmark_custom_layout_pre_grid._run_condition", side_effect=AssertionError("physics backend called")), \
         patch("benchmark_custom_layout_pre_grid.run_counterfactual_trial", return_value=result) as backend:
        row = run_trial(config, [5,10,15,20,0,0])
    spec = backend.call_args.args[0]
    assert spec.execution_mode == "kinematic"
    assert spec.custom_layout_path == "original-layout.json"
    assert spec.sqp_subtask_stage_negative_limits_deg == (((0,0,0),(5,15,0)),)
    assert spec.sqp_subtask_stage_positive_limits_deg == (((0,0,0),(10,20,0)),)
    assert spec.sqp_loss_weights == (1,0,0)
    assert row["trajectory_complete"]
    assert row["task_success"]  # FK feasible, not physical placement.
    assert not row["success"]
    assert row["reason"] == "robot_table_clearance"
    assert row["velocity_rad_s"] is None
    assert row["rollout"]["standard_metrics"]["velocity_rad_s"] == 0.3
    assert row["rollout"]["release_statistics"]["postgrasp"]["peak_directional_deg"] == [1,2,3,4,0,0]
