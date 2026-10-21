import pytest

from benchmark_custom_pre_truth_grid import grid_box, grid_levels, sample_frozen_model


def test_exact_grid_has_121_points_no_extra_optimum_coordinate():
    levels=grid_levels(3.)
    assert levels==[float(i) for i in range(0,31,3)] and len(levels)**2==121
    fixed=[0,0,1.011686494955,30,1.53586367926,30]
    assert grid_box(fixed,[2,5],[levels,levels],(2,4))==[0,0,6.,30,1.53586367926,12.]
    with pytest.raises(ValueError):grid_levels(7.)


def test_frozen_gp_extraction_is_exact_and_not_trained_on_truth():
    frame=dict(axes=[[0.,1.5,3.],[0.,1.5,3.]],trained=26,
        **{k:list(range(9)) for k in ('mean','solver_probability','clearance_mean_mm','clearance_sd_mm')})
    result=sample_frozen_model(frame,[[0.,3.],[0.,3.]])
    assert result['mean']==[0,2,6,8] and result['trained']==26
    assert frame['mean']==list(range(9))


def test_truth_mesh_never_invents_partial_speeds_or_bridges_a_failed_corner():
    from render_custom_pre_truth_comparison import surface_item
    item=surface_item('measured',[[0,3],[0,3]],[.2,.3,.4,None],[True,True,True,False],.3,['x','y'],'fixed')
    assert not item['mesh']['i']
    assert item['points'][-1]['v'] is None and item['points'][-1]['z'] is None
    assert len(item['metrics'][0]['points'])==3


def test_complete_clearance_rejected_speed_is_not_a_feasible_best():
    from render_custom_pre_truth_comparison import surface_item
    item=surface_item('measured',[[0,3],[0,3]],[.1,.2,.3,None],
        [True,True,True,False],.4,['x','y'],'fixed',[False,True,True,False])
    assert len(item['metrics'][0]['points'])==3
    assert item['metrics'][0]['best']['v']==.2
    assert not item['points'][0]['qualified']
