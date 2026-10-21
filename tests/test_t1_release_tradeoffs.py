import pytest

from analyze_t1_release_tradeoffs import candidate_pair,extract_point


def point(index,velocity,pre,post=(0,0,0,0,0,0)):
    return dict(index=index,velocity_rad_s=velocity,pre_peak_deg=list(pre),
        post_peak_deg=list(post),pre_plus_post_peak_deg=list(pre)+list(post),
        pre_release_deg=sum(pre),pre_plus_post_release_deg=sum(pre)+sum(post))


def test_compare_only_actual_release_and_select_lowest_release_within_speed_budget():
    points=[point(0,.2,[10,0,0,0,0,0]),point(1,.2001,[7,0,0,0,0,0]),
            point(2,.2002,[6,0,0,0,0,0]),point(3,.205,[0,0,0,0,0,0])]
    result=candidate_pair(points,'pre',.5,20)
    assert result['best']['index']==0 and result['alternative']['index']==2
    assert result['release_saved_deg']==4
    assert result['all_direction_peaks_nonincreasing']


def test_tiny_absolute_or_numeric_differences_do_not_create_positive_cases():
    assert candidate_pair([point(0,.2,[.8,0,0,0,0,0]),point(1,.2001,[0]*6)],'pre',.5,20) is None
    assert candidate_pair([point(0,.2,[10,0,0,0,0,0]),point(1,.2000000001,[0]*6)],'pre',.5,20) is None
    assert candidate_pair([point(0,.2,[0]*6)],'pre',.5,20) is None


def test_post_compensation_and_componentwise_increases_are_recorded():
    points=[point(0,.2,[10,0,0,0,0,0]),point(1,.2001,[0,7,0,0,0,0],[5,0,0,0,0,0])]
    result=candidate_pair(points,'pre',.5,20)
    assert result is not None and not result['all_direction_peaks_nonincreasing']
    assert candidate_pair(points,'pre_plus_post',.5,20) is None


@pytest.mark.parametrize('minimum',[None,float('nan'),.0049])
def test_unsafe_or_missing_clearance_cannot_be_a_successful_candidate(minimum):
    row=dict(index=0,success=True,pre_caps_deg=[0]*6,post_caps_deg=[0]*6,velocity_rad_s=.2)
    raw=dict(row,trajectory_complete=True,rollout=dict(execution_mode='kinematic',physics_steps=0,
        counterfactual_result=dict(evaluation=dict(trajectory_complete=True,
            kinematic_feasible_without_table=True)),
        robot_table_clearance=dict(distribution=dict(minimum_m=minimum))))
    with pytest.raises(ValueError,match='Unqualified successful observation'):extract_point(row,raw)
