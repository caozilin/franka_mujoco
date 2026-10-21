from copy import deepcopy

import pytest

from benchmark_joint_single30 import best_known_joint, summarize_extension
from benchmark_t1_restore30_examples import restoration_requests


def point(score, success=True):
    return dict(success=success,trajectory_complete=True,joint_score=score if success else None,
        observed_joint_score=score,rotation_release_deg=10.,velocity_rad_s=.2,
        actual_pre_peak_deg=[12.,0.,0.,0.,0.,0.])


def test_baseline_is_best_known_feasible_J_not_only_t2_or_best_velocity():
    report=dict(arms=dict(t1=dict(best_joint=point(.9)),t2=dict(best_joint=point(1.))))
    before=deepcopy(report)
    arm,row=best_known_joint(report)
    assert arm=='t1' and row['joint_score']==.9
    assert report==before
    report['arms']['t2']['best_joint']=point(.8)
    assert best_known_joint(report)[0]=='t2'
    report['arms']['t2']['best_joint']=point(.7,False)
    with pytest.raises(ValueError):best_known_joint(report)


def test_single30_includes_initially_zero_directions_but_not_semantic_strict_axes():
    caps=[0.,5.,0.,0.,0.,0.]
    requests=restoration_requests(caps,[1,1,0])
    assert len(requests)==4
    for request in requests:
        assert request['caps'][request['direction_index']]==30.
        assert sum(a!=b for a,b in zip(caps,request['caps']))==1
    assert caps==[0.,5.,0.,0.,0.,0.]


def test_failed_complete_J_is_observed_but_cannot_count_as_improvement():
    baseline=point(1.)
    request=restoration_requests([5.,0.,0.,0.,0.,0.],[1,0,0])[0]
    result=summarize_extension(point(.8,False),baseline,request,[10.,0.,0.,0.,0.,0.],True,.001)
    assert result['observed_J_improvement_pct']==pytest.approx(20.)
    assert result['qualified_J_improvement_pct'] is None
    assert not result['qualified_improves_J']
    assert result['expanded_direction_exceeds_original_peak']
    assert result['exceeded_original_peaks'][0]['excess_deg']==2.


def test_incomplete_J_is_missing_and_original_prefix_is_identified():
    row=dict(point(.8,False),trajectory_complete=False,observed_joint_score=None)
    request=restoration_requests([5.,0.,0.,0.,0.,0.],[1,0,0])[0]
    result=summarize_extension(row,point(1.),request,[10.,0.,0.,0.,0.,0.],False,.001)
    assert result['observed_J_improvement_pct'] is None
    assert result['original_peak_scope']=='incomplete full30 prefix'


def test_full_success_uses_fixed_J_for_comparison():
    request=restoration_requests([5.,0.,0.,0.,0.,0.],[1,0,0])[0]
    result=summarize_extension(point(.99),point(1.),request,[10.,0.,0.,0.,0.,0.],True,.001)
    assert result['qualified_improves_J']
    assert result['qualified_J_improvement_pct']==pytest.approx(1.)
