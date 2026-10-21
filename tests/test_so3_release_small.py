import pytest

from benchmark_so3_release_small import choose_cases,select_score,summarize,WEIGHTS


def point(index,v,release,envelope=None,success=True):
    return dict(index=index,velocity_rad_s=v,release_deg=release,
        envelope_release_deg=release if envelope is None else envelope,
        success=success,trajectory_complete=True)


def test_joint_selection_trades_small_speed_gain_for_less_actual_angle_and_excludes_failure():
    points=[point(0,.2,10),point(1,.2005,2),point(2,.19,0,success=False)]
    assert select_score(points,0,.2)['index']==0
    assert select_score(points,.03,.2)['index']==1
    assert select_score(points,.03,.2)['release_deg']==2


def test_metric_can_change_selection_without_changing_speed_or_success():
    points=[point(0,.2,10,10),point(1,.2001,8,16)]
    assert select_score(points,.03,.2)['index']==1
    assert select_score(points,.03,.2,'envelope_release_deg')['index']==0


def test_seed_selection_is_task_balanced_and_deterministic():
    cases=[];tradeoffs=[]
    for task in range(10):
        for seed in range(2):
            name=f'task{task}/seed{seed}'
            cases.append(dict(case=name,task_id=f'task{task}',design=dict(effective_dimensions=seed+1,grid_point_count=10)))
            tradeoffs.append(dict(case=name,comparisons=dict(pre_plus_post={
                'gap_0.5pct_reduction_20pct':None if seed==0 else dict(release_saved_deg=2,release_reduction_pct=20)})))
    selected=choose_cases(cases,tradeoffs)
    assert len(selected)==10 and all(c['case'].endswith('seed1') for c in selected)
    assert selected==choose_cases(list(reversed(cases)),list(reversed(tradeoffs)))
