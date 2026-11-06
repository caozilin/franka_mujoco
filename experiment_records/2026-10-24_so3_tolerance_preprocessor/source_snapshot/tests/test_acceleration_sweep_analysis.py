import pytest

from analyze_acceleration_sweep import paired_bootstrap


def test_bootstrap_preserves_pairing_and_seed_clusters():
    result = paired_bootstrap([1, 3, 2, 8], [2, 6, 4, 16], [0, 0, 1, 1], repetitions=100)
    assert result["paired_samples"] == 4
    assert result["seed_clusters"] == 2
    assert result["change_percent"] == pytest.approx(100)
    assert result["percent_ci95_low"] == pytest.approx(100)
    assert result["percent_ci95_high"] == pytest.approx(100)
    assert result["candidate_higher"] == 4


def test_bootstrap_identity_has_zero_difference():
    result = paired_bootstrap([.1, .2, .4], [.1, .2, .4], [0, 1, 2], repetitions=100)
    assert result["change_percent"] == result["mean_delta"] == 0
    assert result["delta_ci95_low"] == result["delta_ci95_high"] == 0
    assert result["candidate_lower"] == result["candidate_higher"] == 0
