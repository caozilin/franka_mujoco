"""Authored bounds must survive semantic parsing, BO sampling and sample selection."""
from dataclasses import replace
from copy import deepcopy
import numpy as np
import pytest
from tasktol.data.libero_annotation.segmentation import authored_masks, authored_tolerances
from tasktol.data.libero_annotation.source import EpisodeSource, select_first_successful_per_task
from label_franka_nominal_dsp import search_maximum_caps
from benchmark_reduced_joint_init_t1_60 import reduced_initial_design

def table(app=None):
    return dict(tasks=[dict(suite='libero_spatial',task_id=4,subtasks=[dict(label='bowl',APP=[0,5,0] if app is None else app,EXEC=[15,15,5])])])

def test_authored_degrees_are_retained_and_binary_masks_remain_separate():
    assert authored_tolerances(table(),'libero_spatial',4)==[dict(label='bowl',APP=(0.,5.,0.),EXEC=(15.,15.,5.))]
    assert authored_masks(table(),'libero_spatial',4)==[dict(label='bowl',APP=(0,1,0),EXEC=(1,1,1))]
    assert authored_tolerances(table('010'),'libero_spatial',4)[0]['APP']==(0.,30.,0.)

@pytest.mark.parametrize('bad',[[0,31,0],[0,-1,0],[0,float('nan'),0],[False,5,0]])
def test_bad_authored_caps_rejected(bad):
    with pytest.raises(ValueError):authored_tolerances(table(bad),'libero_spatial',4)

def test_signed_search_domain_and_initial_design_keep_5_and_15_degree_limits():
    masks=((0,1,0),(1,1,1));maximum=[0,0,5,5,0,0,15,15,15,15,5,5]
    assert search_maximum_caps(masks,dict(maximum_caps_deg=maximum))==maximum
    assert search_maximum_caps(masks,{})==[0,0,30,30,0,0,30,30,30,30,30,30]
    design=reduced_initial_design(maximum[:6],maximum[6:])
    assert design['maximum_caps_deg']==maximum
    assert all(np.all(np.asarray(p)<=maximum) for p in design['initial_caps_deg'])
    bad=maximum.copy();bad[0]=5
    with pytest.raises(ValueError,match='strict axes'):search_maximum_caps(masks,dict(maximum_caps_deg=bad))

def test_bayesian_query_and_resume_never_exceed_small_authored_domain():
    import torch
    from literature_botorch_search import LiteratureJointSearch
    from tests.test_scbo_joint_search import row
    torch.set_num_threads(1)
    maximum=[5.,15.]+[0.]*10
    history=[row(0,.3),row(5,.2)]
    history[1]['actual_pre_caps_deg'][1]=15.
    settings=dict(fit_maxiter=8,sobol_points=16,restarts=1,optimizer_maxiter=8)
    search=LiteratureJointSearch(maximum,123,history,**settings)
    point=search.ask()
    assert np.all(np.asarray(point)<=maximum) and point[2:]==[0.]*10
    assert np.all(np.asarray(point)>=0)
    restored=LiteratureJointSearch(maximum,123,history,state=deepcopy(search.state),**settings)
    np.testing.assert_allclose(restored.ask(),point,atol=0,rtol=0)
    with pytest.raises(ValueError,match='coordinates'):
        search._validate_rows([dict(history[1],actual_pre_caps_deg=[5.1,15.,0,0,0,0])])

def test_selection_uses_original_demo_id_and_keeps_exactly5_per_task(tmp_path):
    sources=[]
    for suite in ['libero_spatial','libero_object','libero_goal','libero_10']:
        for task in range(10):
            for demo in [10,2,0,6,5,3]:
                sources.append(EpisodeSource(len(sources),suite,task,f'demo_{demo}',20,tmp_path,'sha'))
    selected=select_first_successful_per_task(sources,5)
    assert len(selected)==200
    assert [s.demo for s in selected[:5]]==['demo_0','demo_2','demo_3','demo_5','demo_6']
    with pytest.raises(ValueError,match='all40'):select_first_successful_per_task(sources[:6],5)
