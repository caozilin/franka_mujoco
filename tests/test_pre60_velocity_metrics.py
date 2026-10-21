import pytest

from analyze_pre60_velocity_metrics import comparisons, improvements, successful_rows


def point(i,v,a,my,sigma):
    return dict(index=i,pre_caps_deg=[float(i)]*6,
                metrics=dict(velocity_rad_s=v,acceleration_rad_s2=a,mY=my,sigma_min=sigma))


def test_directions_and_zero_denominator():
    diff = improvements(point(1,.9,1.2,.9,0),point(0,1,1,1,0))
    assert diff['velocity_rad_s'] == pytest.approx(10)
    assert diff['acceleration_rad_s2'] == pytest.approx(-20)
    assert diff['mY'] == pytest.approx(-10)
    assert diff['sigma_min'] is None


def test_speed_only_selection_and_all_pair_witnesses():
    points = [point(0,1.,1.,1.,.1),point(1,.8,1.2,.7,.08),point(2,.801,1.,1.,.1)]
    report = comparisons(points)
    assert report['best']['index']==1 and report['second']['index']==2
    assert report['best_vs_zero']['acceleration_rad_s2']==pytest.approx(-20)
    assert report['pair_tradeoffs'][1]['pairs']==2
    assert set(report['pair_tradeoffs'][1]['witnesses'][0]['degraded_metrics'])=={'acceleration_rad_s2','mY','sigma_min'}


def test_success_validation_dedup_and_failure_exclusion():
    row = dict(index=0,pre_caps_deg=[0.]*6,success=True,trajectory_complete=True,minimum_clearance_m=.005)
    rows = successful_rows([row,dict(row,index=1),dict(row,index=2,success=False)])
    assert len(rows)==1
    with pytest.raises(ValueError,match='incomplete'):
        successful_rows([dict(row,minimum_clearance_m=.0049)])
