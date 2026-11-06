from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from benchmark_paper_cbo import pack, unpack
from benchmark_three_model_cbo import ThreeModelSearch, solver_outcome, trace_score
from prepare_spearmint_reference import DEFAULT_CACHE


def outcome(kind='good', velocity=.3, minimum=.006):
    complete=kind in ('good','clearance')
    good=kind=='good'
    return dict(success=good,velocity_rad_s=velocity if good else None,
        trajectory_complete=complete,clearance_pass=good if complete else None,
        other_pass=True if complete else None,observed_velocity_rad_s=velocity if complete else None,
        minimum_clearance_m=(.003 if kind=='clearance' else minimum) if complete else None,
        completion_provenance='explicit_executor_state',
        solver_pass=True if complete else False if kind=='solver' else None,
        solver_provenance=kind,censored_clearance_upper_bound_m=-.001 if kind=='contact' else None)


def feed(search,index,row):
    search.pending=(index,dict(acquisition=None,probability_feasible=None))
    search.tell_outcome(index,row)


def test_contact_prefix_is_not_a_solver_success_or_an_exact_clearance():
    row=outcome('contact')
    row['reason']='robot_table_collision'
    raw=dict(rollout=dict(execution_mode='kinematic',physics_steps=0,
        counterfactual_result=dict(evaluation=dict(optimizer_feasible=True,trajectory_complete=False)),
        robot_table_clearance=dict(distribution=dict(minimum_m=-.002))))
    value=solver_outcome(row,raw)
    assert value['solver_pass'] is None
    assert value['minimum_clearance_m'] is None
    assert value['observed_velocity_rad_s'] is None
    assert value['censored_clearance_upper_bound_m']==-.002
    raw['rollout']['physics_steps']=1
    with pytest.raises(ValueError,match='pure-FK'):
        solver_outcome(row,raw)


def test_clearance_failure_labels_solver_success():
    row=outcome('clearance')
    raw=dict(rollout=dict(execution_mode='kinematic',physics_steps=0,
        counterfactual_result=dict(evaluation=dict(optimizer_feasible=True,trajectory_complete=True))))
    assert solver_outcome(row,raw)['solver_pass'] is True
    row['other_pass']=False
    with pytest.raises(ValueError,match='Additional acceptance'):
        solver_outcome(row,raw)


def test_solver_failure_is_negative_not_a_distance_observation():
    row=outcome('solver')
    row['reason']='optimizer_failure'
    raw=dict(rollout=dict(execution_mode='kinematic',physics_steps=0,
        counterfactual_result=dict(evaluation=dict(optimizer_feasible=False))))
    value=solver_outcome(row,raw)
    assert value['solver_pass'] is False
    assert value['minimum_clearance_m'] is None


def test_self_collision_is_kinematic_failure_without_prefix_metrics():
    row = dict(outcome('solver'), reason='robot_self_collision')
    evaluation = dict(optimizer_feasible=True, trajectory_complete=False,
        kinematic_feasible_without_table=False,
        motion_failure_reasons=['robot_self_collision'])
    raw = dict(rollout=dict(execution_mode='kinematic', physics_steps=0,
        counterfactual_result=dict(evaluation=evaluation),
        robot_table_clearance=dict(distribution=dict(minimum_m=.05))))
    value = solver_outcome(row, raw)
    assert value['solver_pass'] is False
    assert value['solver_provenance'] == 'explicit_robot_self_collision'
    assert all(value[k] is None for k in ('observed_velocity_rad_s',
        'minimum_clearance_m', 'censored_clearance_upper_bound_m'))
    for key, bad in [('trajectory_complete', True), ('optimizer_feasible', False),
                     ('kinematic_feasible_without_table', True), ('motion_failure_reasons', [])]:
        changed = deepcopy(raw)
        changed['rollout']['counterfactual_result']['evaluation'][key] = bad
        with pytest.raises(ValueError, match='explicit backend evidence'):
            solver_outcome(row, changed)


def test_self_collision_does_not_accept_partial_velocity():
    row = dict(outcome('solver'), reason='robot_self_collision', observed_velocity_rad_s=.2)
    with pytest.raises(ValueError, match='Partial trajectories'):
        solver_outcome(row, {})


def test_common_frozen_normalizations_and_checkpoint_validation():
    caps=[[i] for i in range(8)]
    a,b=(ThreeModelSearch(caps,9,retain=r) for r in (False,True))
    for s in (a,b):
        for i,row in enumerate((outcome(velocity=.2),outcome('clearance',velocity=100),
                                outcome(velocity=.4,minimum=.008),outcome('contact'))):
            feed(s,i,row)
    assert a.state['objective_normalization']==b.state['objective_normalization']
    assert a.state['clearance_normalization']==b.state['clearance_normalization']
    assert a.state['clearance_normalization']['indices']==[0,1,2]
    assert a.state['clearance_normalization']['offset_mm']==pytest.approx(17/3)
    anchor=deepcopy(a.state['clearance_normalization'])
    feed(a,4,outcome(minimum=1.,velocity=20))
    assert a.state['clearance_normalization']==anchor
    with pytest.raises(ValueError,match='configuration'):
        ThreeModelSearch(caps,9,retain=True,state=unpack(pack(a.state)))
    changed=unpack(pack(a.state))
    changed['clearance_normalization']['scale_mm']*=2
    with pytest.raises(ValueError,match='normalization'):
        ThreeModelSearch(caps,9,state=changed,retain=False)


def test_nearly_constant_clearance_uses_one_mm_floor():
    s=ThreeModelSearch([[i] for i in range(6)],1)
    for i in range(4):
        feed(s,i,outcome(minimum=.006+i*1e-13))
    assert s.state['clearance_normalization']['scale_mm']==1.


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Pinned author unavailable')
def test_three_model_training_indices_and_pairing():
    caps=[[i] for i in range(10)]
    searches=[ThreeModelSearch(caps,7,retain=r,burnin=2,mcmc_iters=2) for r in (False,True)]
    for s in searches:
        for i,row in enumerate((outcome(velocity=.2),outcome('clearance',velocity=.1),
                                outcome('solver'),outcome('contact'))):
            feed(s,i,row)
        before=pack(np.random.get_state())
        index=s.ask()
        assert index not in range(4)
        assert pack(np.random.get_state())==before
        d=s.state['diagnostics'][-1]
        assert d['solver_indices']==[0,1,2]
        assert d['clearance_indices']==[0,1]
        assert d['contact_unknown_indices']==[3]
        assert np.all(np.array(d['probability_feasible'])>=0)
    da,db=(s.state['diagnostics'][-1] for s in searches)
    assert da['probability_solver']==db['probability_solver']
    assert da['probability_clearance']==db['probability_clearance']
    assert da['objective_indices']==[0]
    assert db['objective_indices']==[0,1]


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Pinned author unavailable')
def test_full_run_equals_resumed_run():
    caps=[list(c) for c in product(range(3),range(3))]
    kwargs=dict(retain=True,burnin=2,mcmc_iters=2,initial_caps=[caps[0],caps[-1]])
    def run(s,n):
        while len(s.state['observations'])<n:
            i=s.ask()
            feed(s,i,outcome('clearance' if i%3==0 else 'good',velocity=.1+i*.03,minimum=.006+i*.0001))
        return s
    whole=run(ThreeModelSearch(caps,123,**kwargs),7)
    part=run(ThreeModelSearch(caps,123,**kwargs),4)
    resumed=run(ThreeModelSearch(caps,123,state=unpack(pack(part.state)),**kwargs),7)
    assert pack(whole.state)==pack(resumed.state)


def test_scoring_does_not_treat_failed_objective_as_incumbent():
    score=trace_score([outcome('clearance',velocity=.01),outcome(velocity=.2)],.2)
    assert score['first_exact']==2
    assert score['best_velocity_rad_s']==.2


def test_divergence_diagnosis_uses_only_complete_holdout_velocities():
    from analyze_three_model_cbo import paired_divergence
    truth=[dict(outcome(),pre_caps_deg=[0]),dict(outcome('contact'),pre_caps_deg=[1]),
           dict(outcome('good',velocity=.2),pre_caps_deg=[2])]
    diagnostic=dict(after_queries=1,candidate_indices=[1,2],probability_solver=[.8,.9],
        probability_clearance=[.4,.8],probability_feasible=[.32,.72],
        predicted_velocity_rad_s=[100,.21],predicted_clearance_mm=[2,6],ei_rad_s=[.1,.2])
    a=dict(observations=[dict(index=0),dict(index=1)],diagnostics=[diagnostic])
    b=deepcopy(a)
    b['observations'][1]['index']=2
    b['diagnostics'][0]['predicted_velocity_rad_s']=[-100,.201]
    result=paired_divergence(a,b,truth)
    assert result['first_different_query']==2
    assert result['t0']['complete_holdout_velocity_rmse']==pytest.approx(.01)
    assert result['t1']['complete_holdout_velocity_rmse']==pytest.approx(.001)
    b['diagnostics'][0]['probability_solver'][0]=.5
    with pytest.raises(ValueError,match='contaminated'):
        paired_divergence(a,b,truth)
