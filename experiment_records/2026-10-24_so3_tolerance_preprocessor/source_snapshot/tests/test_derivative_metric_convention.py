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
    assert np.isclose(result.total_joint_travel_rad, .7)


def test_sparse_velocity_uses_original_elapsed_time_and_interval_weights():
    recorder = _TrajectoryRecorder()
    target = TargetPose(np.zeros(3), np.eye(3))
    # Samples at original frame indices 0, 2, 3. The two interval velocities
    # are 1 and 4 rad/s, with durations 0.2 and 0.1 seconds.
    for value,elapsed in ((0.,1),(.2,2),(.6,1)):
        recorder.sample(target,np.zeros(3),np.eye(3),np.array([value]),.5,
                        elapsed_frames=elapsed)
    result=recorder.result()
    assert result.samples==3
    assert np.isclose(result.mean_joint_velocity_rad_s,2.)
    assert np.isclose(result.mean_manipulability,.5)
    assert np.isclose(result.total_joint_travel_rad,.6)


def test_absolute_travel_includes_initial_move_and_is_time_independent():
    target = TargetPose(np.zeros(3), np.eye(3))
    totals = []
    means = []
    for elapsed in (1, 5):
        recorder = _TrajectoryRecorder(initial_q=np.array([0., 0.]))
        for q in (np.array([.3, .4]), np.array([.6, .8]), np.array([.3, .4])):
            recorder.sample(target, np.zeros(3), np.eye(3), q, .5, elapsed_frames=elapsed)
        result = recorder.result()
        totals.append(result.total_joint_travel_rad)
        means.append(result.mean_joint_velocity_rad_s)
    assert np.allclose(totals, [1.5, 1.5])
    assert np.isclose(means[0], 5 * means[1])
