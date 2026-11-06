from pathlib import Path

import numpy as np
import pytest

import diagnose_whiteboard_pot_failures as diagnosis


def test_coverage_uses_same_ink_radius_and_cloth_axes_as_evaluator():
    points=np.array([[0.,0.,0.], [0.,.0518,0.], [0.,.0521,0.], [.006,.01,0.]])
    values=diagnosis.footprint_overflow(points,[.004,.05])
    assert values[0] < 0
    assert values[1] == pytest.approx(0.)
    assert values[2] == pytest.approx(.0003)
    assert values[3] == pytest.approx(.0002)


def test_diagnosis_delegates_rollout_and_never_patches_controller_or_planner():
    text=Path(diagnosis.__file__).read_text()
    assert 'collector._collect_episode(' in text
    assert 'interval(backend,' in text
    assert 'mujoco.mj_step(' not in text
    assert 'IpoptIK' not in text
    assert 'configure_cloth' not in text
    assert 'patch.object(EpisodePerturbations' not in text
