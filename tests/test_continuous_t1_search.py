from itertools import product

import numpy as np
import pytest

from benchmark_paper_cbo import pack,unpack
from benchmark_three_model_uncensored import FullTableThreeModelSearch
from continuous_t1_search import ContinuousT1Search
from prepare_spearmint_reference import DEFAULT_CACHE
from tests.test_three_model_cbo import outcome

INITIAL = [[0,0,0,0,0,0],[10,10,0,0,0,0],[10,0,0,0,0,0],[0,10,0,0,0,0]]
MAXIMUM = [10,10,0,0,0,0]


def observe(caps):
    minimum = .012-.0005*sum(caps)
    speed = .25+((caps[0]-4)**2+(caps[1]-6)**2)/1000
    row = outcome('good' if minimum>=.005 else 'clearance',velocity=speed,minimum=minimum)
    row['minimum_clearance_m'] = minimum
    row['reason'] = 'kinematic_success' if row['success'] else 'robot_table_clearance'
    return row


def search(state=None):
    return ContinuousT1Search(MAXIMUM,123,initial_caps=INITIAL,state=state,
        burnin=2,mcmc_iters=2,sobol_points=32,restarts=2,optimizer_maxiter=20)


def run(s,count):
    while len(s.state['observations'])<count:
        caps = s.ask()
        s.tell_outcome(caps,observe(caps))
    return s


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Author unavailable')
def test_continuous_cei_matches_discrete_at_identical_inputs_and_checks_gradient():
    continuous = run(search(),4)
    grid = [list(p)+[0]*4 for p in product((0,5,10),repeat=2)]
    discrete = FullTableThreeModelSearch(grid,123,initial_caps=INITIAL,retain=True,reburn=False,
        objective_normalization='initial_feasible',burnin=2,mcmc_iters=2)
    for _ in INITIAL:
        index = discrete.ask()
        discrete.tell_outcome(index,observe(grid[index]))
    candidates = [grid.index([5,5,0,0,0,0]),grid.index([5,10,0,0,0,0])]
    expected,_ = discrete._acquisition(candidates)
    evaluate,_ = continuous.fit_acquisition()
    actual = evaluate(discrete.x[candidates])
    np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-12)
    for key in ('constraint_hypers','clearance_hypers','objective_hypers','model_rng'):
        assert pack(continuous.state[key])==pack(discrete.state[key])
    point = np.array([.31,.47])
    value,gradient = evaluate(point,True)
    h = 1e-6
    numeric = [(evaluate(point+np.eye(2)[j]*h)[0]-evaluate(point-np.eye(2)[j]*h)[0])/(2*h)
               for j in range(2)]
    np.testing.assert_allclose(value,evaluate(point),rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(gradient[0],numeric,rtol=2e-4,atol=1e-6)
    frozen_rng = pack(continuous.state['model_rng'])
    evaluate([[.4,.6]])
    assert pack(continuous.state['model_rng'])==frozen_rng


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Author unavailable')
def test_continuous_resume_sampling_and_global_rng_are_identical():
    before = pack(np.random.get_state())
    whole = run(search(),6)
    partial = run(search(),5)
    resumed = run(search(unpack(pack(partial.state))),6)
    assert pack(whole.state)==pack(resumed.state)
    assert pack(np.random.get_state())==before
    assert any(abs(v/5-round(v/5))>1e-8 for o in whole.state['observations'][4:] for v in o['pre_caps_deg'])
    with pytest.raises(ValueError,match='Changed continuous configuration'):
        ContinuousT1Search(MAXIMUM,123,initial_caps=INITIAL,state=unpack(pack(partial.state)),
            burnin=2,mcmc_iters=2,sobol_points=64,restarts=2,optimizer_maxiter=20)


def test_continuous_pending_coordinate_and_fixed_bounds_are_checked():
    s = search()
    caps = s.ask()
    with pytest.raises(RuntimeError,match='tell_outcome'):
        s.ask()
    with pytest.raises(ValueError,match='requested continuous coordinate'):
        s.tell_outcome([1,0,0,0,0,0],observe(caps))
    with pytest.raises(ValueError,match='endpoints'):
        ContinuousT1Search(MAXIMUM,1,initial_caps=INITIAL[1:])
    with pytest.raises(ValueError,match='0..30'):
        ContinuousT1Search([31,0,0,0,0,0],1,initial_caps=INITIAL)
