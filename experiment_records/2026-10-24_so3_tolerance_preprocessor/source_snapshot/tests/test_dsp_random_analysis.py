import pytest

from analyze_dsp_random_60 import bootstrap_mean


def test_bootstrap_is_deterministic_paired_and_handles_empty_data():
    a = bootstrap_mean([1., 2., 3.], repeats=1000)
    assert a == bootstrap_mean([1., 2., 3.], repeats=1000)
    assert a['mean'] == 2. and a['low'] <= 2. <= a['high']
    assert bootstrap_mean([]) is None
    b = bootstrap_mean([2., 2., 2.], repeats=100)
    assert b['low'] == b['high'] == pytest.approx(2.)
