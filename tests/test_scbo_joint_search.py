from copy import deepcopy

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from benchmark_paper_cbo import pack, unpack
from scbo_joint_search import (ExactGP, SCBOJointSearch, bilog, gaussian_copula,
    matern52, select_constrained)


def row(x,v=.3,clearance=.01,complete=True):
    return dict(actual_pre_caps_deg=[x]+[0.]*5,actual_post_caps_deg=[0.]*6,
        pre_caps_deg=[x]+[0.]*11,trajectory_complete=complete,solver_pass=complete,
        observed_velocity_rad_s=v if complete else None,
        velocity_rad_s=v if complete and clearance>=.005 else None,
        minimum_clearance_m=clearance if complete else None,
        success=complete and clearance>=.005,other_pass=True if complete else None)


def make(state=None):
    return SCBOJointSearch([30.]+[0.]*11,123,[row(0,.3),row(30,.5),row(20,complete=False)],
        state=state,gp_maxiter=15)


def test_transforms_preserve_order_ties_and_constraint_zero():
    assert np.all(np.diff(gaussian_copula([1.,2.,3.]))>0)
    assert gaussian_copula([1.,1.,3.])[0]==gaussian_copula([1.,1.,3.])[1]
    np.testing.assert_array_equal(np.sign(bilog([-10.,0.,2.])),[-1,0,1])


def test_gp_likelihood_gradient_matches_finite_difference():
    x=np.array([[0.,0.],[.2,.7],[.8,.1],[1.,1.]])
    gp=ExactGP(x,[.1,.4,-.2,.5],maxiter=10)
    theta=np.r_[np.log([.3,.7]),.1,np.log(1e-4),.2]
    numerical=approx_derivative(lambda t:gp.nll(t)[0],theta,method='3-point').ravel()
    np.testing.assert_allclose(gp.nll(theta)[1],numerical,rtol=2e-4,atol=1e-5)


def test_exact_joint_posterior_covariance_not_independent_marginals():
    gp=ExactGP([[0.],[1.]],[.2,.8],maxiter=5)
    mean,cov=gp.posterior([[.4],[.40001]])
    assert cov[0,1]>.99*np.sqrt(cov[0,0]*cov[1,1])
    assert np.linalg.eigvalsh(cov).min()>-1e-9
    a,jitter=gp.sample([[.4],[.40001]],np.random.default_rng(3))
    b,_=gp.sample([[.4],[.40001]],np.random.default_rng(3))
    np.testing.assert_array_equal(a,b)
    assert jitter>0 and np.isfinite(mean).all()


def test_selection_prefers_feasibility_then_objective_and_minimum_violation():
    assert select_constrained([.01,.3,.2],[[1,-1],[-1,-1],[-1,-1]])==(2,2)
    assert select_constrained([.01,.3,.2],[[2,-1],[1,-1],[1,-1]])==(2,0)


def test_missing_metrics_excluded_complete_clearance_failure_retained():
    s=make()
    s.state['observations'].append(dict(row(12,.1,.003),index=3,query_index=3))
    caps=s.ask();d=s.pending_diagnostic
    assert d['solver_indices']==[0,1,2,3]
    assert d['objective_indices']==d['clearance_indices']==[0,1,3]
    assert d['center_index']==0  # Lower V at unsafe point cannot be incumbent.
    assert 0<=caps[0]<=12 and not any(caps[1:])
    assert d['candidate_count']==200 and d['length']==.8
    with pytest.raises(ValueError,match='fabricate'):
        make()._validate_rows([dict(row(1,complete=False),observed_velocity_rad_s=.1)])


def test_search_sequence_and_rng_are_exact_after_resume():
    outside=pack(np.random.get_state())
    whole=make();first=whole.ask();whole.tell(first,row(first[0],.25))
    saved=unpack(pack(deepcopy(whole.state)))
    second=whole.ask()
    resumed=make(saved)
    assert resumed.ask()==second
    assert pack(resumed.pending_diagnostic)==pack(whole.pending_diagnostic)
    assert pack(np.random.get_state())==outside


def test_trust_region_shrinks_after_paper_failure_tolerance():
    s=make();s.configuration['candidate_count']=16
    caps=s.ask();s.tell(caps,row(caps[0],.9))
    assert s.state['length']==.4 and s.state['failure_counter']==0
    assert s.state['observations'][0]['observed_velocity_rad_s']==.3


def test_restart_keeps_incumbent_but_discards_old_region_training():
    s=make();s.configuration['candidate_count']=16;s.state['length']=2**-7
    caps=s.ask();s.tell(caps,row(caps[0],.9))
    assert s.state['region']==1 and s.state['restart_remaining']==2
    assert s.state['region_start']==4
    for _ in range(2):
        caps=s.ask();s.tell(caps,row(caps[0],.8))
    s.ask()
    assert min(s.pending_diagnostic['objective_indices'])==4
    assert s.state['observations'][0]['velocity_rad_s']==.3


def test_closed_loop_search_improves_known_smooth_constrained_objective():
    history=[row(0,.3),row(30,.6),row(25,complete=False)]
    s=SCBOJointSearch([30.]+[0.]*11,99,history,gp_maxiter=40)
    for _ in range(12):
        caps=s.ask();x=caps[0]
        s.tell(caps,row(x,.2+(x-10.)**2/1000.,clearance=.01 if x<20 else .003))
    best=min(r['velocity_rad_s'] for r in s.state['observations'] if r['success'])
    assert best<.205  # Known feasible optimum .2, initial incumbent .3.
