import pytest

from continuous_tolerance_design import continuous_initial_design,match_initial_observations


def test_raw_peak_endpoints_preserve_seed40_precision_without_alignment():
    peaks=[.3609592888856925,14.058040393863466,29.999999536542298,0,0,0]
    design=continuous_initial_design(peaks,[1,1,0])
    assert design['maximum_caps_deg']==peaks
    assert design['aligned_maximum_deg']==peaks
    assert design['bounds_policy']=='raw_peak_cap30_no_rounding'
    assert design['initial_caps_deg'][1]==peaks
    assert design['effective_dimensions']==3 and design['unique_initial_count']==8
    assert design['grid_point_count'] is None
    for point in design['initial_caps_deg']:
        assert all(v in (0,m) for v,m in zip(point,peaks))


def test_raw_peaks_cap30_mask_zero_and_keep_positive_subdegree_dimensions():
    design=continuous_initial_design([31.,1e-9,15.2,2.7,0,0],[1,0,1])
    assert design['maximum_caps_deg']==[30.,1e-9,0,0,0,0]
    zero=continuous_initial_design([1,2,3,4,5,6],[0,0,0])
    assert zero['initial_caps_deg']==[[0]*6]
    with pytest.raises(ValueError):continuous_initial_design([float('nan')]*6,[1,1,1])
    with pytest.raises(ValueError):continuous_initial_design([-1,0,0,0,0,0],[1,1,1])


def test_changed_corners_never_relabel_old_rounded_evaluations():
    design=continuous_initial_design([.36,14.05,30,0,0,0],[1,1,0])
    old=[dict(pre_caps_deg=[0]*6),dict(pre_caps_deg=[5,15,30,0,0,0]),
         dict(pre_caps_deg=[0,0,30,0,0,0])]
    timings=[dict(seconds=i) for i in range(3)]
    observations,costs=match_initial_observations(design,old,timings)
    assert observations[0]==old[0] and observations[1] is None
    assert observations[4]==old[2]
    assert costs[1] is None
