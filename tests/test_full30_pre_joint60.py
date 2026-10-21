import pytest

from benchmark_full30_pre_joint60 import comparison, full30_design, improvement_counts


def test_full30_domain_includes_directions_with_zero_historical_release():
    old = [0,1.2,0,2.3,0,0]
    design = full30_design([1,1,0],old)
    assert design['maximum_caps_deg'] == [30.,30.,30.,30.,0.,0.]
    assert design['measured_peak_directional_deg'] == old
    assert design['effective_dimensions'] == 4
    assert len(design['initial_caps_deg']) == 10
    assert design['initial_caps_deg'][:2] == [[0.]*6,[30.,30.,30.,30.,0.,0.]]
    assert len({tuple(p) for p in design['initial_caps_deg']}) == 10
    assert old == [0,1.2,0,2.3,0,0]


def test_six_direction_full_box_has_fourteen_initials_not_sixty_four_corners():
    design = full30_design([1,1,1],[0.]*6)
    assert len(design['initial_caps_deg']) == 14
    assert design['maximum_caps_deg'] == [30.]*6
    with pytest.raises(ValueError): full30_design([1,2,1],[0.]*6)


def test_comparison_separates_J_velocity_and_release_and_counts_losses():
    old = dict(joint_score=1,velocity_rad_s=.2,rotation_release_deg=30)
    new = dict(joint_score=.98,velocity_rad_s=.202,rotation_release_deg=20)
    result = comparison(new,old)
    assert result['J_improvement_pct'] == pytest.approx(2)
    assert result['velocity_improvement_pct'] == pytest.approx(-1)
    assert result['release_change_deg'] == -10
    counts = improvement_counts([1,-2,.005])
    assert (counts['wins'],counts['ties'],counts['losses']) == (1,1,1)
