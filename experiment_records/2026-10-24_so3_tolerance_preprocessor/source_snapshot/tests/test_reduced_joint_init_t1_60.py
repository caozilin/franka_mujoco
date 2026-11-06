from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from benchmark_joint_pre_post_t1_60 import joint_initial_design
from benchmark_paper_cbo import pack, unpack
from benchmark_reduced_joint_init_t1_60 import (
    gain_summary, reduced_initial_design, source_prefix, speed_gain,
)
from continuous_t1_search import CONTINUOUS_CACHE, ContinuousPrePostT1Search
from tests.test_three_model_cbo import outcome


@pytest.mark.parametrize('kp,kq,old_count,new_count',[
    (2,0,4,4),(2,2,12,8),(4,2,24,10),(4,4,36,12),(4,6,44,14),(6,6,52,16)])
def test_reduced_design_keeps_endpoints_and_each_full_single_zero(kp,kq,old_count,new_count):
    pre,post=[30.]*kp+[0.]*(6-kp),[30.]*kq+[0.]*(6-kq)
    d=reduced_initial_design(pre,post);old=joint_initial_design(pre,post)
    assert d==reduced_initial_design(pre,post)
    assert old['unique_initial_count']==old_count
    assert d['unique_initial_count']==new_count
    assert len(set(map(tuple,d['initial_caps_deg'])))==new_count
    assert set(map(tuple,d['initial_caps_deg']))<=set(map(tuple,old['initial_caps_deg']))
    assert d['initial_caps_deg'][:2]==[[0.]*12,pre+post]
    for a in ([0.]*6,pre):
        for b in ([0.]*6,post):assert a+b in d['initial_caps_deg']
    for i,v in enumerate(pre+post):
        if v:
            point=pre+post;point[i]=0.
            assert point in d['initial_caps_deg']


def test_cohort_expected_counts_and_low_dimensional_exception():
    groups=[(4,2,18),(4,4,12),(2,0,12),(2,2,6),(6,6,6),(4,6,6)]
    total=0
    for kp,kq,count in groups:
        total+=count*reduced_initial_design([30]*kp+[0]*(6-kp),[30]*kq+[0]*(6-kq))['unique_initial_count']
    assert total==600
    assert reduced_initial_design([0]*6,[0]*6)['initial_caps_deg']==[[0.]*12]
    with pytest.raises(ValueError,match='0/30'):
        reduced_initial_design([15]*6,[30]*6)


def test_control_is_chronological_prefix_not_final_best(monkeypatch):
    import benchmark_reduced_joint_init_t1_60 as m
    rows=[dict(index=i,success=True,velocity_rad_s=.4-.01*i) for i in range(6)]
    state=dict(observations=rows,diagnostics=[dict(after_queries=i) for i in (2,3,4,5)])
    saved=dict(state=pack(state),query_timings=[dict(query=i) for i in range(1,7)])
    seen=[]
    monkeypatch.setattr(m,'audit_search',lambda s,d,b:seen.append(s))
    prefix,timing=source_prefix(saved,dict(unique_initial_count=2),2)
    assert prefix==rows[:4] and timing==saved['query_timings'][:4]
    assert [d['after_queries'] for d in seen[0]['diagnostics']]==[2,3]
    assert min(r['velocity_rad_s'] for r in prefix)>min(r['velocity_rad_s'] for r in rows)
    with pytest.raises(ValueError,match='complete requested prefix'):
        source_prefix(saved,dict(unique_initial_count=2),5)


def test_report_gain_sign_and_missing_feasible_result():
    old=dict(velocity_rad_s=.2);new=dict(velocity_rad_s=.18)
    assert speed_gain(old,new)==pytest.approx(10.)
    assert speed_gain(old,None) is None
    summary=gain_summary([10.,-.2,0.,None])
    assert summary['paired_cases']==3
    assert summary['better_over_point1']==1 and summary['worse_over_point1']==1


@pytest.mark.skipif(not (CONTINUOUS_CACHE/'provenance.json').exists(),reason='Author unavailable')
def test_reduced_t1_fresh_and_resume_are_deterministic():
    d=reduced_initial_design([30,30,0,0,0,0],[0,0,0,0,30,30])
    def make(state=None):
        return ContinuousPrePostT1Search(d['maximum_caps_deg'],20261019,
            initial_caps=d['initial_caps_deg'],state=state,burnin=2,mcmc_iters=2,
            sobol_points=16,restarts=1,optimizer_maxiter=10)
    def feed(s,count):
        while len(s.state['observations'])<count:
            caps=s.ask()
            row=outcome(velocity=.2+sum((v-12.)**2 for v in caps)/100000,minimum=.01)
            s.tell_outcome(caps,row)
            s.state['observations'][-1].update(actual_pre_caps_deg=caps[:6],actual_post_caps_deg=caps[6:])
        return s
    n0=d['unique_initial_count'];fresh=make()
    assert not fresh.state['observations'] and not fresh.state['diagnostics']
    rng=pack(np.random.get_state())
    whole=feed(fresh,n0+2);part=feed(make(),n0+1)
    resumed=feed(make(unpack(pack(deepcopy(part.state)))),n0+2)
    assert pack(whole.state)==pack(resumed.state)
    assert rng==pack(np.random.get_state())
    assert all(r['pre_caps_deg'] in d['initial_caps_deg'] for r in whole.state['observations'][:n0])


def test_experiment_has_no_private_rollout():
    text=Path('benchmark_reduced_joint_init_t1_60.py').read_text()
    assert 'run_counterfactual_trial(' not in text
    assert 'audit_search, best_row, evaluate, joint_initial_design' in text
