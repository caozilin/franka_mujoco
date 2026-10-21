import pytest
from copy import deepcopy

from benchmark_full30_low_sigma import classify_clearance, rank_complete
from benchmark_full30_low_sigma import verify_original_replay


def row(seed, sigma, complete=True, clearance='pass_5mm'):
    return dict(task_id='task', seed=seed, sigma_min=sigma,
                trajectory_complete=complete, clearance_status=clearance)


def test_only_full_trajectories_rank_and_clearance_failures_remain_eligible():
    rows = [row(1,.12), row(2,.02,clearance='table_contact_or_penetration'),
            row(3,None,False), row(4,.04,clearance='below_5mm_without_contact')]
    ranked = rank_complete(rows)
    assert [r['seed'] for r in ranked] == [2,4,1]
    assert [r['rank'] for r in ranked] == [1,2,3]


def test_ties_are_deterministic_and_missing_is_not_zero():
    rows = [row(2,.02), row(1,.02)]
    assert rank_complete(rows,1)[0]['seed'] == 1
    with pytest.raises(ValueError,match='Missing'):
        rank_complete([row(1,None)])
    with pytest.raises(ValueError,match='Duplicate'):
        rank_complete([row(1,.02),row(1,.03)])


@pytest.mark.parametrize('distance,expected', [(.005,'pass_5mm'),
    (.0049,'below_5mm_without_contact'), (0,'table_contact_or_penetration'),
    (-.001,'table_contact_or_penetration')])
def test_table_acceptance_is_separate_from_kinematic_completion(distance,expected):
    assert classify_clearance(distance) == expected


def test_normalization_only_replay_preserves_old_trajectory_and_raw_minimum():
    old = dict(success=True,task_success=True,trajectory_complete=True,reason='kinematic_success',
        pre_caps_deg=[30.]*6,post_caps_deg=[30.]*6,velocity_rad_s=.2,
        rollout=dict(frames=10,solver_completed=True,optimizer_rejected_frames=0,
            robot_table_clearance={'minimum_m':.01},release_statistics={},rotation_release={},
            standard_metrics=dict(velocity_rad_s=.2,acceleration_rad_s2=.3,mY=.1,sigma_min=.02),
            trajectory_metric_domains={'optimized_10hz':{'minimum_sigma_min_full':.02,'samples':10}},
            counterfactual_result={'domain_randomization':{'seed':1}}))
    new = deepcopy(old)
    new['rollout']['standard_metrics']['sigma_min'] = .24
    new['rollout']['trajectory_metric_domains']['optimized_10hz']['minimum_sigma_min_velocity_normalized'] = .24
    verify_original_replay(old,new)
    new['rollout']['trajectory_metric_domains']['optimized_10hz']['minimum_sigma_min_full'] = .03
    with pytest.raises(ValueError,match='Trajectory changed'):
        verify_original_replay(old,new)
