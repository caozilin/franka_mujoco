from pathlib import Path

import pytest

from summarize_franka_dsp_labels import improvement, qualified_velocity


def test_improvement_is_positive_for_lower_speed_and_does_not_invent_failed_baselines():
    assert improvement(.4, .3) == pytest.approx(25.)
    assert improvement(.3, .4) == pytest.approx(-100/3)
    assert improvement(None, .3) is None
    assert improvement(.3, None) is None
    assert improvement(0., .3) is None
    assert qualified_velocity(None) is None
    assert qualified_velocity(dict(success=False, velocity_rad_s=None)) is None
    assert qualified_velocity(dict(success=True, velocity_rad_s=.3)) == .3


def test_summary_has_no_backend_or_search_side_effects():
    import summarize_franka_dsp_labels as module
    text = Path(module.__file__).read_text()
    assert 'run_counterfactual_trial' not in text
    assert 'LiteratureJointSearch' not in text
    assert 'mujoco.mj_step' not in text
