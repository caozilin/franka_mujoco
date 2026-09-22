from __future__ import annotations

import numpy as np

from tasktol.control.pose import TargetPose
from tasktol.counterfactual.runner import _TrajectoryRecorder


def test_counterfactual_derivatives_use_only_valid_finite_differences() -> None:
    recorder = _TrajectoryRecorder()
    target = TargetPose(np.zeros(3), np.eye(3))
    for value in (0.0, 0.1, 0.3, 0.7):
        recorder.sample(
            target,
            np.zeros(3),
            np.eye(3),
            np.array((value,)),
            0.5,
        )

    result = recorder.result()
    assert np.isclose(result.mean_joint_velocity_rad_s, (1.0 + 2.0 + 4.0) / 3.0)
    assert np.isclose(result.mean_joint_acceleration_rad_s2, 15.0)
    assert np.isclose(result.mean_joint_jerk_rad_s3, 100.0)
    assert np.isclose(result.mean_manipulability, 0.5)
