from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from benchmark_joint_pre_post_t1_60 import joint_initial_design
from benchmark_paper_cbo import pack, unpack
from benchmark_reduced_joint_init_t1_60 import reduced_initial_design
from benchmark_zero_anchor_joint_init_t1_60 import runner_manifest, zero_anchor_design
from continuous_t1_search import CONTINUOUS_CACHE, ContinuousPrePostT1Search
from tests.test_three_model_cbo import outcome


@pytest.mark.parametrize('kp,kq,count',[(2,0,4),(2,2,8),(4,2,10),(4,4,12),(4,6,14),(6,6,16)])
def test_zero_and_full_anchor_are_equal_count_complementary_designs(kp,kq,count):
    pre,post=[30.]*kp+[0.]*(6-kp),[30.]*kq+[0.]*(6-kq)
    zero=zero_anchor_design(pre,post);full=reduced_initial_design(pre,post)
    maximum=np.array(pre+post)
    points=zero['initial_caps_deg']
    assert zero==zero_anchor_design(pre,post)
    assert zero['unique_initial_count']==count==full['unique_initial_count']
    assert points[:2]==[[0.]*12,pre+post]
    assert set(map(tuple,points))=={tuple(maximum-np.array(p)) for p in full['initial_caps_deg']}
    assert set(map(tuple,points))<=set(map(tuple,joint_initial_design(pre,post)['initial_caps_deg']))
    for i,value in enumerate(maximum):
        if value:
            point=[0.]*12;point[i]=float(value)
            assert point in points


def test_low_dimensional_order_matches_original_and_forbidden_dimensions_stay_zero():
    pre,post=[0,0,30,30,0,0],[0]*6
    d=zero_anchor_design(pre,post)
    assert d['initial_caps_deg']==joint_initial_design(pre,post)['initial_caps_deg']
    assert all(not any(p[i] for i in (0,1,4,5,6,7,8,9,10,11)) for p in d['initial_caps_deg'])
    assert zero_anchor_design([0]*6,[0]*6)['initial_caps_deg']==[[0.]*12]
    with pytest.raises(ValueError,match='0/30'):zero_anchor_design([15]*6,[30]*6)


def test_worker_configuration_keeps_both_protocols_without_mutating_manifest():
    original=dict(protocol_sha256='new',shared_runner_protocol_sha256='old',
        code_sha256={'new-protocol':'new','old-protocol':'old'})
    copy=deepcopy(original);worker=runner_manifest(original)
    assert original==copy
    assert worker['protocol_sha256']=='old'
    assert worker['code_sha256']==original['code_sha256']


@pytest.mark.skipif(not (CONTINUOUS_CACHE/'provenance.json').exists(),reason='Author unavailable')
def test_zero_anchor_fresh_model_has_deterministic_resume():
    design=zero_anchor_design([30,30,0,0,0,0],[0,0,0,0,30,30])
    def make(state=None):
        return ContinuousPrePostT1Search(design['maximum_caps_deg'],20261019,
            initial_caps=design['initial_caps_deg'],state=state,burnin=2,mcmc_iters=2,
            sobol_points=16,restarts=1,optimizer_maxiter=10)
    def feed(s,n):
        while len(s.state['observations'])<n:
            point=s.ask();row=outcome(velocity=.2+sum((v-12)**2 for v in point)/100000,minimum=.01)
            s.tell_outcome(point,row)
            s.state['observations'][-1].update(actual_pre_caps_deg=point[:6],actual_post_caps_deg=point[6:])
        return s
    n0=design['unique_initial_count'];fresh=make();rng=pack(np.random.get_state())
    assert not fresh.state['observations'] and not fresh.state['diagnostics']
    whole=feed(fresh,n0+2);partial=feed(make(),n0+1)
    resumed=feed(make(unpack(pack(deepcopy(partial.state)))),n0+2)
    assert pack(whole.state)==pack(resumed.state)
    assert pack(np.random.get_state())==rng


def test_experiment_reuses_frozen_worker_not_a_private_rollout():
    text=Path('benchmark_zero_anchor_joint_init_t1_60.py').read_text()
    assert 'shared.run_case(' in text
    assert 'run_counterfactual_trial(' not in text and 'mj_step(' not in text
