import numpy as np
import pytest

from benchmark_paper_cbo import pack,unpack
from continuous_joint_t1_search import ContinuousJointT1Search
from tests.test_continuous_t1_search import INITIAL,MAXIMUM,observe,search as velocity_search
from prepare_spearmint_reference import DEFAULT_CACHE


def joint_search(state=None,weight=.03):
    return ContinuousJointT1Search(MAXIMUM,123,initial_caps=INITIAL,state=state,
        velocity_reference_rad_s=.3,release_weight=weight,
        burnin=2,mcmc_iters=2,sobol_points=32,restarts=2,optimizer_maxiter=20)


def feedback(caps):
    row=observe(caps)
    row['rotation_release_deg']=float(np.linalg.norm(caps[:2])) if row['trajectory_complete'] else None
    return row


def run(search,count):
    while len(search.state['observations'])<count:
        caps=search.ask();search.tell_outcome(caps,feedback(caps))
    return search


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Author unavailable')
def test_joint_resume_seed_and_order_are_identical_and_global_rng_is_untouched():
    before=pack(np.random.get_state())
    whole=run(joint_search(),6);partial=run(joint_search(),5)
    resumed=run(joint_search(unpack(pack(partial.state))),6)
    assert pack(whole.state)==pack(resumed.state)
    assert pack(np.random.get_state())==before
    with pytest.raises(ValueError,match='Changed joint'):
        joint_search(unpack(pack(partial.state)),weight=.04)


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Author unavailable')
def test_zero_weight_matches_velocity_cei_and_joint_gradient_is_correct():
    joint=run(joint_search(weight=0),4);velocity=velocity_search()
    for _ in INITIAL:
        caps=velocity.ask();velocity.tell_outcome(caps,feedback(caps))
    a,diag=joint.fit_acquisition();b,_=velocity.fit_acquisition()
    np.testing.assert_allclose(a([[.2,.3],[.5,.6]]),b([[.2,.3],[.5,.6]]),rtol=1e-9,atol=1e-12)
    assert diag['objective_name']=='joint_score'
    weighted=run(joint_search(),4);evaluate,_=weighted.fit_acquisition()
    x=np.array([.31,.47]);h=1e-6
    _,gradient=evaluate(x,True)
    numerical=[(evaluate(x+np.eye(2)[i]*h)[0]-evaluate(x-np.eye(2)[i]*h)[0])/(2*h) for i in range(2)]
    np.testing.assert_allclose(gradient[0],numerical,rtol=3e-4,atol=1e-6)


def test_table_failures_keep_joint_observations_but_not_incumbents_and_partial_release_is_rejected():
    search=joint_search()
    for _ in INITIAL:
        caps=search.ask();search.tell_outcome(caps,feedback(caps))
    failed=[r for r in search.state['observations'] if not r['success']]
    assert failed and all(r['observed_joint_score'] is not None and r['joint_score'] is None for r in failed)
    assert search.state['joint_objective_normalization']['units']=='dimensionless'
    assert search.state['joint_objective_normalization']['qualified_anchor_indices']==[
        r['index'] for r in search.state['observations'] if r['success']]
    row=dict(feedback(INITIAL[0]),trajectory_complete=False,rotation_release_deg=1)
    with pytest.raises(ValueError,match='Partial trajectory'):search.score_outcome(row)
    row=dict(feedback(INITIAL[0]),rotation_release_deg=None)
    with pytest.raises(ValueError,match='Full joint'):search.score_outcome(row)
