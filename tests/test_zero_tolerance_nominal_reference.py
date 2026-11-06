import numpy as np
import pytest

from tasktol.control.pose import TargetPose
from tasktol.geometry import rotation_matrix
from tasktol.tolerance.release_state import RotationReleaseState
from tasktol.tolerance.runtime import rebase_rotation_subtask
from tasktol.tolerance.state import RotationalToleranceState


def test_strict_stage_reference_does_not_inherit_tracking_or_numerical_error():
    state = RotationReleaseState(inherit_stage_offset=False)
    for stage, angle in enumerate((.2, .4, -.3)):
        nominal = rotation_matrix(np.array((.1, -.05, angle)))
        actual = rotation_matrix(np.array((.009, -.004, .002))) @ nominal
        state.begin_stage(stage, optimized_rotation=actual, nominal_rotation=nominal)
        advanced = rotation_matrix(np.array((-.01, .03, .02))) @ nominal
        step = state.prepare_cycle(advanced, np.eye(3), np.zeros(3, bool), np.zeros(3), np.zeros(3))
        np.testing.assert_allclose(step.stage_reference_rotation(), advanced, atol=1e-14)
        np.testing.assert_allclose(step.stage_relative_coordinates(advanced), 0., atol=1e-14)
        # Keep the actual accepted pose as state; only its reference role changes.
        np.testing.assert_array_equal(state.accepted_rotation, actual)


def test_strict_subtask_change_keeps_independent_nominal_reference():
    state = RotationReleaseState(inherit_stage_offset=False)
    nominal = rotation_matrix(np.array((.1, .2, .3)))
    actual = rotation_matrix(np.array((.03, 0., -.01))) @ nominal
    target = TargetPose(np.zeros(3), nominal.copy())
    rebase_rotation_subtask(target, RotationalToleranceState(), state,
                            stage_key=('next', 1), accepted_rotation=actual)
    np.testing.assert_array_equal(target.rotation, nominal)
    step = state.prepare_cycle(nominal, np.eye(3), np.zeros(3, bool), np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(step.stage_reference_rotation(), nominal, atol=1e-14)


def test_nominal_only_policy_cannot_silently_discard_a_tolerance_release():
    state = RotationReleaseState(inherit_stage_offset=False)
    with pytest.raises(ValueError, match='zero tolerance throughout'):
        state.prepare_cycle(np.eye(3), np.eye(3), np.array((False, True, False)),
                            np.array((0., -.1, 0.)), np.array((0., .1, 0.)))


def test_default_tolerance_policy_still_carries_release_through_strict_phase():
    state = RotationReleaseState()
    nominal = rotation_matrix(np.array((.1, -.2, .3)))
    accepted = rotation_matrix(np.array((0., .15, 0.))) @ nominal
    state.begin_stage('release', optimized_rotation=accepted, nominal_rotation=nominal)
    advanced = rotation_matrix(np.array((.02, .01, -.03))) @ nominal
    step = state.prepare_cycle(advanced, np.eye(3), np.zeros(3, bool), np.zeros(3), np.zeros(3))
    expected = advanced @ nominal.T @ accepted
    np.testing.assert_allclose(step.stage_reference_rotation(), expected, atol=1e-14)
    assert np.linalg.norm(step.stage_reference_rotation() - advanced) > .01
