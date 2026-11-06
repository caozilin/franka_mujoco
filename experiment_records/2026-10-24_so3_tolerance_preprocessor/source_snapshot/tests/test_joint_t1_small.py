from copy import deepcopy

import pytest

from benchmark_joint_t1_small import add_joint_score,select_cases


def test_small_cohort_is_task_balanced_excludes_calibration_and_ignores_source_order():
    rows=[];excluded=set()
    for task in range(10):
        for seed in range(6):
            name=f'task{task}/seed{seed}'
            rows.append(dict(case=name,task_id=f'task{task}',design=dict(
                effective_dimensions=seed+1,grid_point_count=seed+1)))
            if seed==5:excluded.add(name)
    selected=select_cases(rows,excluded)
    assert len(selected)==10
    assert all(r['case'].endswith('seed4') for r in selected)
    assert selected==select_cases(list(reversed(rows)),excluded)
    assert len(select_cases(rows,excluded,'all60'))==60


def test_full_clearance_failure_supplies_joint_gp_value_but_not_incumbent():
    row=dict(trajectory_complete=True,observed_velocity_rad_s=.2,rotation_release_deg=10,success=False)
    answer=add_joint_score(row,.2,.03)
    assert answer['observed_joint_score']==pytest.approx(1.01)
    assert answer['joint_score'] is None
    assert 'observed_joint_score' not in row


def test_partial_row_never_receives_a_full_joint_objective():
    row=dict(trajectory_complete=False,observed_velocity_rad_s=None,rotation_release_deg=None,success=False)
    answer=add_joint_score(row,.2,.03)
    assert answer['observed_joint_score'] is None and answer['joint_score'] is None
