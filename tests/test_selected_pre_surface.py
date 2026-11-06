from copy import deepcopy

import pytest

from benchmark_selected_pre_surface import axis_values, panel_payload, release_peaks


def test_axis_preserves_30_and_exact_original_optimum():
    values=axis_values(2.,23.88091483119724)
    assert len(values)==17 and values[0]==0. and values[-1]==30.
    assert 23.88091483119724 in values
    with pytest.raises(ValueError):axis_values(0.,3.)


def test_release_statistics_are_signed_not_axis_sums():
    row=dict(executed_release_extrema_deg=dict(pregrasp=dict(negative=[1,2,3],positive=[4,5,6])))
    assert release_peaks(row)==[1,4,2,5,3,6]


def test_mesh_never_bridges_failed_points_and_ignores_their_speed(tmp_path):
    from tasktol.data.annotation_io import write_json
    path=tmp_path/'nominal.json'
    metrics=dict(mean_joint_velocity_rad_s=.3,mean_joint_acceleration_rad_s2=1.,
        mean_manipulability=.1,minimum_sigma_min_velocity_normalized=2.)
    write_json(path,dict(result=dict(trajectory_kinematics=metrics)))
    manifest=dict(selected=dict(main=[1,2],small=[0,3]),grid_shape=[2,2],axes=[[0.,30.],[0.,30.]],
        fixed_pre_caps_deg=[30.,20.,20.,6.9,0.,0.],nominal=dict(raw_trial_path=str(path)))
    points=[]
    for i in range(2):
        for j in range(2):
            points.append(dict(grid_index=[i,j],pre_caps_deg=[30.,30.*i,30.*j,6.9,0.,0.],
                velocity_rad_s=.2,success=True,reason='kinematic_success',metrics=dict(metrics,mean_joint_velocity_rad_s=.2)))
    good=panel_payload(manifest,points)
    assert len(good['mesh']['i'])==2
    assert good['metrics'][0]['nominal']==.3
    bad=deepcopy(points);bad[-1].update(success=False,velocity_rad_s=-999,metrics={})
    result=panel_payload(manifest,bad)
    assert not result['mesh']['i']
    assert result['points'][-1]['z'] is None and result['points'][-1]['v'] is None
    assert all(len(m['points'])==3 for m in result['metrics'])
