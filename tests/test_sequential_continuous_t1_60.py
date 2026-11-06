from copy import deepcopy

import pytest

from tasktol.data.annotation_io import write_json
from benchmark_sequential_continuous_t1_60 import (
    audit_stage, pair_coordinates, peak_annotation, stage_design,
)
from benchmark_stage_joint_search import sha


def test_stage_bounds_are_full30_and_initialization_stably_deduplicated():
    design = stage_design([30, 30, 0, 0, 0, 0])
    assert design['initial_caps_deg'] == [
        [0.]*6, [30., 30., 0., 0., 0., 0.],
        [30., 0., 0., 0., 0., 0.], [0., 30., 0., 0., 0., 0.]]
    assert stage_design([30.]*6)['unique_initial_count'] == 14
    assert stage_design([0.]*6)['unique_initial_count'] == 1
    with pytest.raises(ValueError, match='not measured peaks'):
        stage_design([10.]*6)


def test_pre_uses_exact_continuous_selected_post_search_box():
    selected_post = [12.3456789, 0., 29.98765, 0., 0., 0.]
    caps = [3.14159, 0., 0., 0., 0., 0.]
    assert pair_coordinates('postgrasp', caps, None) == [0.]*6 + caps
    assert pair_coordinates('pregrasp', caps, selected_post) == caps + selected_post
    assert selected_post[0] == 12.3456789
    with pytest.raises(ValueError, match='exact selected POST'):
        pair_coordinates('pregrasp', caps, None)


def test_labels_use_selected_caps_and_keep_same_rollout_peaks_as_diagnostics(tmp_path):
    extrema = [dict(pregrasp=dict(negative=[1., 2., 3.], positive=[4., 5., 6.]),
                    postgrasp=dict(negative=[.1, .2, .3], positive=[.4, .5, .6]))]
    row = dict(pre_caps_deg=[10.]*6, post_caps_deg=[20.]*6, success=True,
               trajectory_complete=True, velocity_rad_s=.2)
    raw = dict(row=dict(actual_pre_caps_deg=row['pre_caps_deg'],
                        actual_post_caps_deg=row['post_caps_deg'], velocity_rad_s=.2),
               result=dict(evaluation=dict(sqp_subtask_stage_release_extrema_deg=extrema)))
    path = tmp_path/'trial.json'
    write_json(path, raw)
    row.update(raw_trial_path=str(path), raw_trial_sha256=sha(path))
    label = peak_annotation(row)
    assert label['pre_caps_deg'] == [10.]*6
    assert label['post_caps_deg'] == [20.]*6
    assert label['actual_pre_release_peaks_deg'] == [1., 4., 2., 5., 3., 6.]
    assert label['actual_post_release_peaks_deg'] == [.1, .4, .2, .5, .3, .6]
    assert label['search_pre_caps_deg'] == [10.]*6
    assert label['search_post_caps_deg'] == [20.]*6
    assert peak_annotation(None) is None
    failed = dict(row, success=False)
    with pytest.raises(ValueError, match='qualified'):
        peak_annotation(failed)


def test_audit_rejects_post_changed_during_pre(tmp_path):
    path = tmp_path/'trial.json'
    write_json(path, {})
    design = stage_design([0.]*6)
    fixed = [12.345, 0., 0., 0., 0., 0.]
    row = dict(index=0, pre_caps_deg=[0.]*6, actual_pre_caps_deg=[0.]*6,
        actual_post_caps_deg=fixed, success=True, trajectory_complete=True,
        minimum_clearance_m=.006, raw_trial_path=str(path), raw_trial_sha256=sha(path))
    state = dict(observations=[row], continuous_points=[[0.]*6], diagnostics=[])
    audit_stage(state, design, 'pregrasp', fixed, 16)
    bad = deepcopy(state)
    bad['observations'][0]['actual_post_caps_deg'][0] = 12.34
    with pytest.raises(ValueError, match='fixed box'):
        audit_stage(bad, design, 'pregrasp', fixed, 16)
