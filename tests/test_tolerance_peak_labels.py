from copy import deepcopy
import hashlib
import json

import pytest

from benchmark_post_then_pre_clearance import best_observation
from tasktol.tolerance.labeling import (
    SEARCH_SOLUTION_LABEL_POLICY, label_from_observation, release_peak_label,
    search_solution_label,
)


def trial():
    return dict(success=True, trajectory_complete=True, velocity_rad_s=.2,
        pre_caps_deg=[20., 0., 30., 0., 0., 0.], post_caps_deg=[0., 30., 0., 0., 0., 0.],
        rollout=dict(release_statistics={
            'pregrasp':dict(samples=10, peak_directional_deg=[10.123456789, 0., 0., 0., 0., 0.]),
            'postgrasp':dict(samples=10, peak_directional_deg=[0., 7.125, 0., 0., 0., 0.])}))


def test_labels_are_unrounded_running_peaks_not_selected_upper_bounds():
    raw = trial()
    before = deepcopy(raw)
    label = release_peak_label(raw)
    assert label['pre_caps_deg']==[10.123456789, 0., 0., 0., 0., 0.]
    assert label['post_caps_deg']==[0., 7.125, 0., 0., 0., 0.]
    assert label['search_pre_caps_deg']==raw['pre_caps_deg']
    assert label['search_post_caps_deg']==raw['post_caps_deg']
    assert raw==before


def test_no_cross_candidate_peak_aggregation_and_no_j_or_release_selection(tmp_path):
    raw = trial()
    path = tmp_path/'raw.json'
    content = json.dumps(raw).encode()
    path.write_bytes(content)
    row = dict(raw, index=1, joint_score=100., raw_trial_path=str(path),
               raw_trial_sha256=hashlib.sha256(content).hexdigest())
    rows = [dict(index=0,success=True,velocity_rad_s=.3,joint_score=0.), row,
            dict(index=2,success=False,velocity_rad_s=.1)]
    label = label_from_observation(best_observation(rows))
    assert label['velocity_rad_s']==.2
    assert label['pre_caps_deg']==raw['pre_caps_deg']
    assert label['actual_pre_release_peaks_deg'][0]==10.123456789
    path.write_text('{}')
    with pytest.raises(ValueError, match='changed'):
        label_from_observation(row)


def test_search_labels_preserve_unused_and_unrounded_selected_caps():
    raw = trial()
    raw['pre_caps_deg'][0] = 20.123456789
    before = deepcopy(raw)
    label = search_solution_label(raw)
    assert label['label_policy'] == SEARCH_SOLUTION_LABEL_POLICY
    assert label['pre_caps_deg'] == raw['pre_caps_deg']
    assert label['post_caps_deg'] == raw['post_caps_deg']
    # This direction was never used, but its selected upper bound is still 30.
    assert label['pre_caps_deg'][2] == 30.
    assert label['actual_pre_release_peaks_deg'][2] == 0.
    assert raw == before


def test_search_labels_do_not_require_release_statistics():
    raw = trial()
    raw.pop('rollout')
    label = search_solution_label(raw)
    assert label['pre_caps_deg'] == raw['pre_caps_deg']
    assert 'actual_pre_release_peaks_deg' not in label


@pytest.mark.parametrize('value', [-1., 30.001, float('nan'), float('inf')])
def test_search_caps_must_remain_in_declared_domain(value):
    raw = trial()
    raw['pre_caps_deg'][0] = value
    with pytest.raises(ValueError, match='caps'):
        search_solution_label(raw)


def test_search_labels_do_not_fabricate_other_subtask_caps():
    raw = trial()
    raw['rollout']['semantic_subtask_index'] = 1
    raw['rollout']['subtask_release_statistics'] = [
        {stage: dict(negative=[1., 3., 5.], positive=[2., 4., 6.])
         for stage in ('pregrasp', 'postgrasp')} for _ in range(2)]
    label = search_solution_label(raw)
    assert label['subtask_tolerance_labels_deg'] == [dict(
        subtask_index=1, pregrasp=raw['pre_caps_deg'], postgrasp=raw['post_caps_deg'])]
    assert len(label['subtask_release_peaks_deg']) == 2


@pytest.mark.parametrize('key', ['success', 'trajectory_complete'])
def test_failed_or_partial_trajectories_cannot_supply_labels(key):
    raw = trial()
    raw[key] = False
    with pytest.raises(ValueError, match='complete'):
        release_peak_label(raw)
    with pytest.raises(ValueError, match='complete'):
        search_solution_label(raw)


def test_missing_zero_sample_or_invalid_peaks_do_not_silently_become_zero():
    raw = trial()
    del raw['rollout']['release_statistics']
    with pytest.raises(KeyError):
        release_peak_label(raw)
    raw = trial()
    raw['rollout']['release_statistics']['postgrasp']['samples'] = 0
    with pytest.raises(ValueError, match='samples'):
        release_peak_label(raw)
    for value in (float('nan'), float('inf'), -1.):
        raw = trial()
        raw['rollout']['release_statistics']['pregrasp']['peak_directional_deg'][0] = value
        with pytest.raises(ValueError, match='finite'):
            release_peak_label(raw)


def test_long_task_subtasks_and_signed_directions_remain_separate():
    raw = trial()
    raw['rollout']['semantic_subtask_index'] = 1
    raw['rollout']['subtask_release_statistics'] = [
        {stage:dict(negative=[1.+i, 3., 5.],positive=[2., 4., 6.])
         for stage in ('pregrasp','postgrasp')}
        for i in range(2)]
    result = release_peak_label(raw)
    assert len(result['subtask_release_labels_deg'])==2
    assert result['pre_caps_deg']==[2., 2., 3., 4., 5., 6.]
    assert result['subtask_release_labels_deg'][0]['pregrasp'][0]==1.


def test_post_gp_coordinate_is_not_misread_as_physical_pre(tmp_path):
    raw = trial()
    path = tmp_path/'raw.json'
    content = json.dumps(raw).encode()
    path.write_bytes(content)
    row = dict(index=0, pre_caps_deg=raw['post_caps_deg'],
        actual_pre_caps_deg=raw['pre_caps_deg'], actual_post_caps_deg=raw['post_caps_deg'],
        success=True, velocity_rad_s=.2, raw_trial_path=str(path),
        raw_trial_sha256=hashlib.sha256(content).hexdigest())
    assert label_from_observation(row)['search_pre_caps_deg']==raw['pre_caps_deg']
    row['actual_pre_caps_deg']=[0]*6
    with pytest.raises(ValueError, match='physical box'):
        label_from_observation(row)
