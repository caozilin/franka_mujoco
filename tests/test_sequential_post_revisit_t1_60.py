from copy import deepcopy

import numpy as np
import pytest

from tasktol.data.annotation_io import write_json
from benchmark_sequential_post_revisit_t1_60 import audit_revisit, locked_pair, revisit_design
from benchmark_stage_joint_search import sha
from continuous_t1_search import ContinuousT1Search
from tests.test_three_model_cbo import outcome


def test_reinitialization_is_full_domain_and_preserves_old_post_once():
    previous=[12.345,20.123,0,0,0,0]
    design=revisit_design([30,30,0,0,0,0],previous)
    assert design['corner_initial_count']==4
    assert design['initial_caps_deg'][:2]==[[0.]*6,[30.,30.,0.,0.,0.,0.]]
    assert design['initial_caps_deg'][-1]==previous
    assert design['unique_initial_count']==5 and design['previous_post_added']
    assert len({tuple(p) for p in design['initial_caps_deg']})==5
    assert revisit_design([30,30,0,0,0,0],[30,30,0,0,0,0])['unique_initial_count']==4
    with pytest.raises(ValueError,match='outside'):revisit_design([30,0,0,0,0,0],previous)


def test_fixed_pre_is_the_search_box_not_release_label():
    pre=[0,12.345,30,0,0,0];post=[0,0,0,0,15.678,0]
    assert locked_pair(pre,post)==pre+post
    assert pre[1]==12.345 and post[4]==15.678
    with pytest.raises(ValueError):locked_pair(pre,post[:5])


def test_audit_rejects_any_changed_locked_pre(tmp_path):
    path=tmp_path/'trial.json';write_json(path,{})
    design=revisit_design([0.]*6,[0.]*6);fixed=[0,12.345,0,0,0,0]
    row=dict(index=0,pre_caps_deg=[0.]*6,actual_pre_caps_deg=fixed,
        actual_post_caps_deg=[0.]*6,success=True,trajectory_complete=True,
        minimum_clearance_m=.006,raw_trial_path=str(path),raw_trial_sha256=sha(path))
    state=dict(observations=[row],continuous_points=[[0.]*6],diagnostics=[])
    audit_revisit(state,design,fixed,16)
    bad=deepcopy(state);bad['observations'][0]['actual_pre_caps_deg'][1]=12.34
    with pytest.raises(ValueError,match='locked PRE'):audit_revisit(bad,design,fixed,16)


def test_fresh_model_initialization_uses_only_the_current_fixed_pre_feedback():
    design=revisit_design([30,30,0,0,0,0],[12.34,20.56,0,0,0,0])
    s=ContinuousT1Search(design['maximum_caps_deg'],123,initial_caps=design['initial_caps_deg'],
        burnin=2,mcmc_iters=2,sobol_points=16,restarts=1,optimizer_maxiter=5)
    assert not s.state['observations'] and not s.state['diagnostics']
    for point in design['initial_caps_deg']:
        assert s.ask()==point
        s.tell_outcome(point,outcome(velocity=.3+sum(point)/1000,minimum=.01))
    assert len(s.state['observations'])==5
    assert s.initial_points==5
    assert s.state['objective_normalization']['offset_rad_s']==pytest.approx(
        np.mean([o['velocity_rad_s'] for o in s.state['observations']]))


def test_benchmark_reuses_public_evaluator():
    from pathlib import Path
    text=Path('benchmark_sequential_post_revisit_t1_60.py').read_text()
    assert 'from benchmark_joint_pre_post_t1_60 import best_row, evaluate' in text
    assert 'run_counterfactual_trial(' not in text
