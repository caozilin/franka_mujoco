import pytest

from analyze_reduced_joint_scbo_sobol_60 import prefix_at_time


def test_time_prefix_never_uses_a_future_feedback_or_unexecuted_point():
    rows = [dict(index=i, query_index=i, actual_pre_caps_deg=[0.]*6,
        actual_post_caps_deg=[0.]*6, success=True, velocity_rad_s=v)
        for i, v in enumerate([.5, .4, .3, .2])]
    times = [dict(fit_seconds=1., acquisition_seconds=2., feedback_seconds=3.)]*2
    result = prefix_at_time(rows, times, 2, 10., 15.9)
    assert result['extra_queries'] == 0 and result['best']['velocity_rad_s'] == .4
    result = prefix_at_time(rows, times, 2, 10., 16.)
    assert result['extra_queries'] == 1 and result['best']['velocity_rad_s'] == .3
    assert prefix_at_time(rows, times, 2, 10., 100.)['extra_queries'] == 2
    with pytest.raises(ValueError):
        prefix_at_time(rows, times, 2, 10., 9.)
