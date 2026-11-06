import copy

import pytest

import build_franka_mixed20 as mixed


def history():
    rows=[dict(index=i,success=True,velocity_rad_s=100.-i) for i in range(35)]
    return dict(complete=True,design={'unique_initial_count':3},observations=rows)


def test_prefix_cannot_select_a_later_better_point():
    report=history()
    chosen,n=mixed.choose_prefix(report)
    assert n==3 and chosen['index']==18
    assert report['observations'][-1]['velocity_rad_s']<chosen['velocity_rad_s']


def test_prefix_requires_qualified_observation_and_complete_budget():
    report=history()
    for row in report['observations'][:19]: row['success']=False
    with pytest.raises(ValueError,match='No qualified'):
        mixed.choose_prefix(report)
    report=history();report['observations']=report['observations'][:18]
    with pytest.raises(ValueError,match='complete structured'):
        mixed.choose_prefix(report)


def test_ranking_uses_so3_stage_peaks_and_adds_semantic_segments():
    angular=dict(trajectory_complete=True,sampling_stride=1,subtasks=[
        dict(pregrasp=dict(samples=3,peak_angle_deg=12.),postgrasp=dict(samples=2,peak_angle_deg=23.)),
        dict(pregrasp=dict(samples=1,peak_angle_deg=4.),postgrasp=dict(samples=0,peak_angle_deg=None))])
    result=dict(evaluation={'sqp_rotation_release':angular})
    score,peaks=mixed.release_score(result)
    assert score==39. and peaks==[[12.,23.],[4.,0.]]
    incomplete=copy.deepcopy(result)
    incomplete['evaluation']['sqp_rotation_release']['sampling_stride']=2
    with pytest.raises(ValueError,match='complete dense'):
        mixed.release_score(incomplete)


def test_batch_delegates_to_existing_collector():
    from pathlib import Path
    text=Path(mixed.__file__).read_text()
    assert 'collector._collect_episode(' in text
    assert 'mujoco.mj_step(' not in text
    assert 'inverse_kinematics(' not in text
