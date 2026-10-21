from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import qmc

from benchmark_paper_cbo import pack,unpack
from cold_start_joint_t1_search import ColdStartJointT1Search,prior_first_caps
from continuous_t1_search import CONTINUOUS_CACHE,ContinuousT1Search
from tests.test_three_model_cbo import outcome

MAXIMUM=[30,30,0,0,0,0,0,0,0,0,30,30]


def make(state=None):
    return ColdStartJointT1Search(MAXIMUM,123,state=state,burnin=2,mcmc_iters=2,
        sobol_points=16,restarts=1,optimizer_maxiter=10)


def test_no_preobservations_no_endpoint_design_and_first_query_counts():
    search=make();first,seed=prior_first_caps(MAXIMUM,123)
    assert not search.state['observations'] and not search.state['diagnostics']
    assert search.initial_points==1 and len(search.caps)==1
    assert search.state['cold_start_configuration']['structured_initial_queries']==0
    assert search.state['cold_start_configuration']['bootstrap_counts_in_total_budget']
    expected=qmc.Sobol(4,scramble=True,seed=seed).random_base2(4)[0]
    np.testing.assert_array_equal(np.array(first)[np.array(MAXIMUM)>0]/30,expected)
    assert all(0<v<30 for v in np.array(first)[np.array(MAXIMUM)>0])
    assert search.ask()==first
    search.tell_outcome(first,outcome(velocity=.3,minimum=.01))
    assert len(search.state['observations'])==1
    assert search.state['objective_normalization']['offset_rad_s']==.3
    assert search.state['objective_normalization']['scale_rad_s']==1.
    assert search.state['clearance_normalization']['scale_mm']==1.
    assert ColdStartJointT1Search.fit_acquisition is ContinuousT1Search.fit_acquisition
    with pytest.raises(ValueError,match='no external'):
        ColdStartJointT1Search(MAXIMUM,123,initial_caps=[[0]*12])


def test_first_failure_uses_existing_fixed_normalization_not_hidden_data():
    s=make();point=s.ask();s.tell_outcome(point,outcome('solver'))
    assert s.state['observations'][0]['observed_velocity_rad_s'] is None
    assert s.state['objective_normalization']['offset_rad_s']==0.
    assert s.state['objective_normalization']['scale_rad_s']==1.
    assert s.state['clearance_normalization']['offset_mm']==5.
    assert s.state['clearance_normalization']['scale_mm']==1.
    assert prior_first_caps(MAXIMUM,123)==prior_first_caps(MAXIMUM,123)
    with pytest.raises(ValueError):prior_first_caps([0]*12,123)


@pytest.mark.skipif(not (CONTINUOUS_CACHE/'provenance.json').exists(),reason='Author unavailable')
def test_cold_start_resume_same_candidates_and_global_rng_untouched():
    def feed(s,count):
        while len(s.state['observations'])<count:
            point=s.ask();i=len(s.state['observations'])
            row=outcome('solver') if i==0 else outcome(velocity=.2+sum((v-12)**2 for v in point)/100000,minimum=.01)
            s.tell_outcome(point,row)
            s.state['observations'][-1].update(actual_pre_caps_deg=point[:6],actual_post_caps_deg=point[6:])
        return s
    rng=pack(np.random.get_state());whole=feed(make(),4);part=feed(make(),2)
    resumed=feed(make(unpack(pack(deepcopy(part.state)))),4)
    assert pack(whole.state)==pack(resumed.state)
    assert pack(np.random.get_state())==rng
    assert [d['after_queries'] for d in whole.state['diagnostics']]==[1,2,3]
    assert whole.state['objective_normalization']['anchor_indices']==[0]


def test_experiment_reuses_official_evaluator_without_private_rollout():
    text=Path('benchmark_cold_start_joint_t1_60.py').read_text()
    assert 'audit_search, best_row, evaluate' in text
    assert 'run_counterfactual_trial(' not in text
