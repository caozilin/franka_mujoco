from itertools import product

import pytest

from visualize_pre_search_4d import compact_observations, flat_grid_index, grid_axes


def test_grid_contains_exact_best_anchor_without_rounding():
    anchor=[0.,23.84818127297478,.9499910819808278,30.]
    axes=grid_axes(anchor)
    assert all(v in a for v,a in zip(anchor,axes))
    assert all(a[0]==0. and a[-1]==30. for a in axes)
    points=list(product(*axes))
    shape=[len(a) for a in axes]
    where=[a.index(v) for a,v in zip(axes,anchor)]
    assert points[flat_grid_index(where,shape)]==tuple(anchor)


def test_incomplete_solves_have_no_speed_and_table_failures_stay_unqualified():
    def row(complete,speed,success,minimum):
        return dict(actual_pre_caps_deg=[1.,2.,3.,4.,0.,0.],actual_post_caps_deg=[10.]+[0.]*5,
            observed_velocity_rad_s=speed,trajectory_complete=complete,success=success,
            minimum_clearance_m=minimum,reason='kinematic_success' if success else 'failure')
    result=compact_observations([row(True,.2,False,.003),row(False,None,False,None)],list(range(4)),1)
    assert result[0]['speed']==.2 and not result[0]['qualified']
    assert result[0]['clearance_mm']==3.
    assert result[1]['speed'] is None and result[1]['clearance_mm'] is None
    with pytest.raises(ValueError,match='Partial trajectories'):
        compact_observations([row(False,.1,False,None)],list(range(4)),1)


def test_visualization_does_not_depend_on_or_call_a_rollout_backend():
    from pathlib import Path
    source=Path('visualize_pre_search_4d.py').read_text()
    assert 'run_counterfactual_trial(' not in source
    assert 'run_trial(' not in source


def test_constraint_predictions_separate_solver_from_clearance_and_keep_mm_units(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    import visualize_pre_search_4d as module
    class Model:
        def __init__(self,mean,var):self.mean,self.var=mean,var
        def predict(self,x,compute_grad=False):return np.full(len(x),self.mean),np.full(len(x),self.var)
    solver=SimpleNamespace(pi=lambda x,compute_grad=False:np.full(len(x),.8))
    monkeypatch.setattr(module,'load_gradient_author',lambda cache:(None,None,lambda models,fn:fn(),None))
    search=SimpleNamespace(captured_models=dict(objective=Model(1,4),constraint=solver,clearance=Model(2,9)),
        cache=None,maximum=np.array([30.]*6),active=[0,1],
        state=dict(observations=[],clearance_normalization=dict(offset_mm=20.,scale_mm=2.)),
        selected_objective_rows=lambda rows:[],objective_standardization=lambda values:(.1,.01))
    points=np.array([[0.,30.]])
    old=module.make_predictor(search,refit=False)(points)
    result=module.make_predictor(search,refit=False,include_constraints=True)(points)
    assert old.shape==(1,3) and result.shape==(1,7)
    assert np.allclose(old,result[:,:3])
    assert result[0,0]==pytest.approx(.11) and result[0,1]==pytest.approx(.02)
    assert result[0,3]==pytest.approx(.8)
    assert result[0,4]==pytest.approx(24.) and result[0,5]==pytest.approx(6.)
    assert result[0,2]==pytest.approx(result[0,3]*result[0,6])
