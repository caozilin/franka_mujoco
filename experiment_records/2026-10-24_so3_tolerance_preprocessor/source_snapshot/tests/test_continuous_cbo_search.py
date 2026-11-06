from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from benchmark_paper_cbo import pack,unpack
from benchmark_paper_cbo_clearance_only import ClearanceOnlySearch
from continuous_cbo_search import ContinuousCBOSearch
from continuous_t1_search import CONTINUOUS_CACHE
from tests.test_continuous_t1_search import INITIAL,MAXIMUM,observe


def create(state=None):
    return ContinuousCBOSearch(MAXIMUM,123,initial_caps=INITIAL,state=state,
        burnin=2,mcmc_iters=2,sobol_points=32,restarts=2,optimizer_maxiter=20)


def run(s,count,mutate_failure=False):
    while len(s.state['observations'])<count:
        caps=s.ask();row=observe(caps)
        if mutate_failure and not row['success']:
            row['minimum_clearance_m']=.00001
            row['observed_velocity_rad_s']=999.
        s.tell_outcome(caps,row)
    return s


@pytest.mark.skipif(not (CONTINUOUS_CACHE/'provenance.json').exists(),reason='Author unavailable')
def test_ordinary_matches_grid_cei_gradient_and_ignores_failure_speed_distance():
    a=run(create(),4);b=run(create(),4,True)
    grid=[list(p)+[0]*4 for p in product((0,5,10),repeat=2)]
    discrete=ClearanceOnlySearch(grid,123,initial_caps=INITIAL,retain=False,reburn=False,
        objective_normalization='initial_feasible',burnin=2,mcmc_iters=2,cache=CONTINUOUS_CACHE)
    for _ in INITIAL:
        index=discrete.ask();discrete.tell_outcome(index,observe(grid[index]))
    candidates=[grid.index([5,5,0,0,0,0]),grid.index([5,10,0,0,0,0])]
    expected,_=discrete._acquisition(candidates)
    evaluate,diagnostic=a.fit_acquisition();changed,_=b.fit_acquisition()
    np.testing.assert_allclose(evaluate(discrete.x[candidates]),expected,rtol=1e-10,atol=1e-12)
    np.testing.assert_array_equal(evaluate(discrete.x[candidates]),changed(discrete.x[candidates]))
    assert diagnostic['clearance_indices']==diagnostic['solver_indices']==diagnostic['added_clearance_indices']==[]
    assert a.state.get('clearance_hypers') is None
    for key in ('constraint_hypers','objective_hypers','model_rng'):
        assert pack(a.state[key])==pack(discrete.state[key])==pack(b.state[key])
    point=np.array([.31,.47]);value,gradient=evaluate(point,True);h=1e-6
    numeric=[(evaluate(point+np.eye(2)[j]*h)[0]-evaluate(point-np.eye(2)[j]*h)[0])/(2*h) for j in range(2)]
    np.testing.assert_allclose(value,evaluate(point),rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(gradient[0],numeric,rtol=2e-4,atol=1e-6)


@pytest.mark.skipif(not (CONTINUOUS_CACHE/'provenance.json').exists(),reason='Author unavailable')
def test_ordinary_resume_is_deterministic_and_no_failure_metrics_change_sampling():
    before=pack(np.random.get_state())
    whole=run(create(),6);partial=run(create(),5)
    resumed=run(create(unpack(pack(partial.state))),6)
    changed=run(create(),6,True)
    assert pack(whole.state)==pack(resumed.state)
    assert [o['pre_caps_deg'] for o in whole.state['observations']]==[o['pre_caps_deg'] for o in changed.state['observations']]
    assert pack(np.random.get_state())==before

