import numpy as np
import pytest

from tasktol.geometry import axis_angle_matrix,fixed_xyz_rotation_matrix
from tasktol.tolerance.metrics import StageRotationReleaseRecorder,joint_tolerance_score


def test_sign_reversal_is_not_double_counted_and_missing_stage_is_explicit():
    recorder=StageRotationReleaseRecorder(1)
    for angle in (10,-10,5):
        recorder.sample(0,'pregrasp',axis_angle_matrix(np.array([1.,0,0]),np.radians(angle)))
    result=recorder.summary(trajectory_complete=True)
    assert result['whole_episode_release_deg']==pytest.approx(10)
    assert result['subtasks'][0]['postgrasp']['peak_angle_deg'] is None


def test_concurrent_multi_axis_release_uses_actual_rotation_not_extrema_envelope():
    separate=StageRotationReleaseRecorder(1)
    combined=StageRotationReleaseRecorder(1)
    for angles in ([10,0,0],[0,10,0]):
        separate.sample(0,'pregrasp',fixed_xyz_rotation_matrix(np.radians(angles)))
    combined.sample(0,'pregrasp',fixed_xyz_rotation_matrix(np.radians([10,10,0])))
    assert separate.summary(trajectory_complete=True)['whole_episode_release_deg']==pytest.approx(10)
    assert 14<combined.summary(trajectory_complete=True)['whole_episode_release_deg']<14.2


def test_subtasks_stage_sum_is_frame_invariant_and_keeps_prefix_metrics_censored():
    recorder=StageRotationReleaseRecorder(2)
    frame=axis_angle_matrix(np.array([1.,1.,0]),.4)
    relative=axis_angle_matrix(np.array([0.,0,1.]),.2)
    recorder.sample(0,'pregrasp',frame@relative@frame.T)
    recorder.sample(1,'postgrasp',relative)
    assert recorder.summary(trajectory_complete=True)['whole_episode_release_deg']==pytest.approx(np.degrees(.4))
    assert recorder.summary(trajectory_complete=False)['whole_episode_release_deg'] is None
    assert recorder.summary(trajectory_complete=True,sampling_stride=2)['whole_episode_release_deg'] is None


def test_principal_log_zero_pi_and_invalid_inputs():
    recorder=StageRotationReleaseRecorder(1)
    assert recorder.sample(0,'pregrasp',np.eye(3))==0
    assert recorder.sample(0,'pregrasp',axis_angle_matrix(np.array([1.,0,0]),np.pi))==pytest.approx(np.pi)
    with pytest.raises(ValueError):StageRotationReleaseRecorder(0)
    with pytest.raises(ValueError):recorder.sample(1,'pregrasp',np.eye(3))
    with pytest.raises(ValueError):recorder.sample(0,'pregrasp',np.full((3,3),np.nan))


def test_joint_score_has_fixed_scale_and_explicit_release_exchange_rate():
    assert joint_tolerance_score(.2,30,velocity_reference_rad_s=.2,release_weight=.01)==pytest.approx(1.01)
    assert joint_tolerance_score(.2,0,velocity_reference_rad_s=.2,release_weight=.01)==1
    with pytest.raises(ValueError):joint_tolerance_score(.2,0,velocity_reference_rad_s=0,release_weight=.01)
    with pytest.raises(ValueError):joint_tolerance_score(.2,None,velocity_reference_rad_s=.2,release_weight=.01)
