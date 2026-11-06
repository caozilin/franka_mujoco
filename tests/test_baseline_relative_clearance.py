from copy import deepcopy
import pytest
import numpy as np
from tasktol.tolerance.clearance_policy import make_baseline, relative_feedback, BaselineUnavailable
from benchmark_joint_pre_post_t1_60 import result_outcome


def result(distances, complete=True):
    return dict(termination_reason='kinematic_success' if complete else 'optimizer_infeasible',
        evaluation=dict(physics_steps=0, trajectory_complete=complete,
            kinematic_feasible_without_table=complete,
            robot_table_clearance=dict(distribution=dict(minimum_m=min(distances)),
                samples=[dict(frame_index=i, distance_m=v) for i, v in enumerate(distances)])),
        trajectory_kinematics=dict(mean_joint_velocity_rad_s=1.))


def test_negative_zero_baseline_is_qualified_without_faking_absolute_clearance():
    raw = result([-.004, .020])
    policy = make_baseline(raw, [10, 11])
    row = relative_feedback(result_outcome(raw), raw, policy)
    assert policy['required_clearance_m'] == [-.004, .005]
    assert row['success'] and row['baseline_relative_g_m'] == 0
    assert row['minimum_clearance_m'] == -.004
    assert row['clearance_margin_m'] == 1e-6


def test_framewise_requirement_cannot_be_replaced_by_difference_of_minima():
    policy = make_baseline(result([-.004, .020]), [0, 1])
    raw = result([-.003, 0.])
    row = relative_feedback(result_outcome(raw), raw, policy)
    assert min([-.003, 0.]) > min(policy['required_clearance_m'])
    assert row['baseline_relative_g_m'] == -.005
    assert not row['success'] and row['clearance_bottleneck_source_frame'] == 1


@pytest.mark.parametrize('loss, accepted', [(0., True), (5e-7, True), (2e-6, False)])
def test_epsilon_only_allows_numerical_scale_degradation(loss, accepted):
    policy = make_baseline(result([-.004, .02]), [0, 1])
    raw = result([-.004-loss, .02])
    row = relative_feedback(result_outcome(raw), raw, policy)
    assert row['success'] is accepted


def test_missing_baseline_and_incomplete_candidate_are_not_fabricated():
    with pytest.raises(BaselineUnavailable):
        make_baseline(result([.01], False), [0])
    policy = make_baseline(result([.01, .01]), [0, 1])
    raw = result([.01], False)
    row = relative_feedback(result_outcome(raw), raw, policy)
    assert not row['success'] and row['clearance_margin_m'] is None
    assert row['observed_velocity_rad_s'] is None
    raw = result([.01])
    with pytest.raises(ValueError, match='aligned'):
        relative_feedback(result_outcome(raw), raw, policy)


def test_relative_gp_uses_margin_not_absolute_clearance_and_resumes():
    import torch
    from literature_botorch_search import LiteratureJointSearch
    torch.set_num_threads(1)
    history = []
    policy = make_baseline(result([-.004, .02]), [0, 1])
    for x, distances in [(0., [-.004, .02]), (30., [-.003, 0.])]:
        raw = result(distances)
        row = relative_feedback(result_outcome(raw), raw, policy)
        row.update(actual_pre_caps_deg=[x]+[0.]*5, actual_post_caps_deg=[0.]*6)
        history.append(row)
    kwargs = dict(constraint_metric='clearance_margin_m', clearance_m=0.,
                  fit_maxiter=8, sobol_points=16, restarts=1, optimizer_maxiter=8)
    search = LiteratureJointSearch([30.]+[0.]*11, 123, history, **kwargs)
    assert search.state['normalization']['clearance_offset_mm'] == pytest.approx(np.mean([.001, -4.999]))
    point = search.ask()
    restored = LiteratureJointSearch([30.]+[0.]*11, 123, history, state=deepcopy(search.state), **kwargs)
    assert restored.ask() == point
    assert search.pending_diagnostic['clearance_indices'] == [0, 1]
    with pytest.raises(ValueError):
        LiteratureJointSearch([30.]+[0.]*11, 123, history, clearance_m=0.)
