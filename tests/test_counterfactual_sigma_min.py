from unittest.mock import patch

import numpy as np
import pytest

from tasktol.counterfactual.kinematic import TrajectoryKinematicMetrics
from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec, _TrajectoryRecorder, run_counterfactual_trial,
)
from tasktol.control.task_space.kinematics import RobotKinematics


def sample(recorder, sigma):
    recorder.sample(None, np.zeros(3), np.eye(3), np.zeros(7), .05,
                    sigma_min_full=sigma)


def test_minimum_sigma_is_not_mean_and_missing_is_not_zero():
    recorder = _TrajectoryRecorder()
    assert recorder.result().minimum_sigma_min_full is None
    for value in (.12, .08, None, .11):
        sample(recorder, value)
    assert recorder.result().minimum_sigma_min_full == .08
    sample(recorder, 0.)
    assert recorder.result().minimum_sigma_min_full == 0.
    assert TrajectoryKinematicMetrics.from_mapping({'samples': 4}).minimum_sigma_min_full is None


@pytest.mark.parametrize('sigma', [float('nan'), float('inf'), -.01])
def test_invalid_sigma_rejected(sigma):
    with pytest.raises(ValueError, match='finite and non-negative'):
        sample(_TrajectoryRecorder(), sigma)


def test_formal_kinematic_sigma_is_full_jacobian_minimum_without_physics():
    measured = []
    last_state_sigma = []
    original = RobotKinematics.evaluate
    original_sample = _TrajectoryRecorder.sample

    def evaluate(self, q, **kwargs):
        state = original(self, q, **kwargs)
        if kwargs == dict(include_manipulability=True, include_link_points=False):
            last_state_sigma[:] = [float(np.linalg.svd(state.jacobian, compute_uv=False)[-1])]
        return state

    def record(self, *args, **kwargs):
        assert kwargs['sigma_min_full'] == last_state_sigma[0]
        measured.append(kwargs['sigma_min_full'])
        return original_sample(self, *args, **kwargs)

    with patch.object(RobotKinematics, 'evaluate', evaluate), patch.object(
        _TrajectoryRecorder, 'sample', record
    ), patch(
        'tasktol.counterfactual.runner.mujoco.mj_step', side_effect=AssertionError('physics')
    ):
        result = run_counterfactual_trial(CounterfactualTrialSpec(
            scene='Geometry Plate - Upright Box', task='Blue block -> plate',
            execution_mode='kinematic', angle_deg=0, maximum_frames=8,
        ))
    assert result.success
    assert len(measured) == result.trajectory_kinematics['samples'] == 8
    assert result.trajectory_kinematics['minimum_sigma_min_full'] == min(measured)
    assert min(measured) > 0.
    # Frame-limited prefixes must remain unqualified despite having metrics.
    assert not result.evaluation['trajectory_complete']
