import pytest

from benchmark_t1_restore30_examples import (
    contracted_indices,restoration_requests,select_three,summarize_raw,
)


def test_contraction_uses_actual_peak_and_ignores_numeric_noise():
    assert contracted_indices([4,0,0,30,0,0],[5,.002,0,30.000001,0,0])==[0,1]


def test_restorations_are_independent_and_include_zero_peak_directions():
    caps=[4,0,8,30,0,0]
    rows=restoration_requests(caps,[1,1,0])
    assert [r['direction_index'] for r in rows]==[0,1,2]
    for row in rows:
        i=row['direction_index']
        assert row['caps'][i]==30
        assert all(row['caps'][j]==caps[j] for j in range(6) if j!=i)
    assert caps==[4,0,8,30,0,0]


def test_selection_requires_complete_reference_and_distinct_tasks():
    cases=[];selections={}
    for name,task,complete in [('a','A',True),('b','A',True),('c','B',True),
                               ('d','C',True),('e','D',False)]:
        cases.append(dict(case=name,task_id=task,design=dict(
            baseline_complete=complete,measured_peak_directional_deg=[10,10,10,0,0,0])))
        selections[name]=dict(pre_caps_deg=[0,0,0,0,0,0])
    assert [c['case'] for c in select_three(cases,selections)]==['a','c','d']
    with pytest.raises(ValueError):select_three(cases[:3],selections)


def raw_fixture(complete=True,success=False):
    return dict(trajectory_complete=complete,success=success,reason='table_clearance',rollout=dict(
        execution_mode='kinematic',physics_steps=0,
        counterfactual_result=dict(evaluation=dict(trajectory_complete=complete,
            kinematic_feasible_without_table=complete)),
        robot_table_clearance=dict(distribution=dict(minimum_m=.003)),
        standard_metrics=dict(velocity_rad_s=.2,acceleration_rad_s2=.3,mY=.1),
        release_statistics=dict(pregrasp=dict(peak_directional_deg=[2,0,0,0,0,0]))))


def test_complete_clearance_failure_keeps_metrics_but_not_qualified():
    row=summarize_raw(raw_fixture(),[1,0,0,0,0,0],.001)
    assert not row['success'] and not row['clearance_pass']
    assert row['metrics']['velocity_rad_s']==.2
    assert row['missing_metrics']==['sigma_min']
    assert row['exceeded_original_peaks'][0]['excess_deg']==1


def test_incomplete_metrics_never_become_global_metrics():
    row=summarize_raw(raw_fixture(complete=False),[1,0,0,0,0,0],.001)
    assert all(v is None for v in row['metrics'].values())
    assert row['prefix_metrics']['velocity_rad_s']==.2
    assert row['actual_pre_peak_scope']=='executed prefix only'
    with pytest.raises(ValueError):summarize_raw(raw_fixture(success=True),[0]*6,.001)
