from copy import deepcopy

import pytest

from benchmark_scbo_warm_joint_60 import equivalent_feedback


def feedback():
    return dict(success=True,trajectory_complete=True,solver_pass=True,other_pass=True,
        clearance_pass=True,velocity_rad_s=.2,observed_velocity_rad_s=.2,minimum_clearance_m=.006,
        executed_release_extrema_deg={stage:{d:[0.,1.,2.] for d in ('negative','positive')}
            for stage in ('pregrasp','postgrasp')})


def test_history_oracle_audit_rejects_changed_speed_clearance_or_release():
    expected=feedback()
    equivalent_feedback(expected,deepcopy(expected))
    for key,value in [('velocity_rad_s',.21),('minimum_clearance_m',.004),('success',False)]:
        other=dict(expected,**{key:value})
        with pytest.raises(ValueError,match='differs'):equivalent_feedback(expected,other)
    other=deepcopy(expected)
    other['executed_release_extrema_deg']['pregrasp']['positive'][0]=.01
    with pytest.raises(ValueError,match='peaks'):equivalent_feedback(expected,other)


def test_backend_and_old_experiments_are_only_reused_not_reimplemented():
    from pathlib import Path
    text=Path('benchmark_scbo_warm_joint_60.py').read_text()
    assert 'from benchmark_joint_pre_post_t1_60 import best_row, evaluate' in text
    assert 'mujoco.mj_step' in text and 'Physics forbidden' in text
    assert 'run_counterfactual_trial(' not in text
