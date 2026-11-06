from copy import deepcopy

import pytest

from benchmark_paper_cbo import pack
from continue_joint_t1_case import best_joint_at_budget, seed_checkpoint, validate_prefix


def test_seed_keeps_exact_state_rng_and_timing_without_mutating_source():
    original=dict(state=pack(dict(observations=[dict(index=0)],model_rng={'x':[1,2,3]},
        objective_normalization={'scale':1.})),query_timings=[{'fit_seconds':3.}])
    before=deepcopy(original)
    new=seed_checkpoint(original,{'budget':32})
    assert new['state']==original['state'] and new['query_timings']==original['query_timings']
    validate_prefix(new,original)
    new['query_timings'][0]['fit_seconds']=4.
    assert original==before
    with pytest.raises(ValueError,match='timing prefix'):validate_prefix(new,original)


def test_prefix_rejects_changed_observations_or_frozen_normalization():
    original=dict(state=pack(dict(observations=[{'joint_score':1.}],clearance_normalization={'scale':1.})),
        query_timings=[])
    current=seed_checkpoint(original,{})
    current['state']=pack(dict(observations=[{'joint_score':.9}],clearance_normalization={'scale':1.}))
    with pytest.raises(ValueError,match='observation prefix'):validate_prefix(current,original)
    current['state']=pack(dict(observations=[{'joint_score':1.}],clearance_normalization={'scale':2.}))
    with pytest.raises(ValueError,match='frozen model'):validate_prefix(current,original)


def test_curve_uses_only_feedback_prefix_and_qualified_J_not_future_or_partial():
    rows=[dict(success=True,joint_score=1.,rotation_release_deg=0.,index=0),
          dict(success=True,joint_score=.9,rotation_release_deg=1.,index=1),
          dict(success=False,joint_score=None,rotation_release_deg=None,index=2),
          dict(success=True,joint_score=.8,rotation_release_deg=2.,index=3)]
    assert best_joint_at_budget(rows,1,1)['joint_score']==.9
    assert best_joint_at_budget(rows,1,2)['joint_score']==.9
    assert best_joint_at_budget(rows,1,3)['joint_score']==.8
