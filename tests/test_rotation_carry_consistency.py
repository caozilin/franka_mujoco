"""Check nominal left transport across noncommuting increments and handoffs."""

import numpy as np
import pytest

from tasktol.geometry import rotation_matrix
from tasktol.tolerance.frame import box_tolerance_frame
from tasktol.tolerance.release_state import RotationReleaseState
from tasktol.tolerance.so3_preprocessor import rotation_distance


def _rotation(degrees):
    return rotation_matrix(np.radians(degrees))


def _cycle(state, nominal, frame):
    return state.prepare_cycle(
        nominal, frame, np.ones(3, dtype=bool),
        -np.ones(3), np.ones(3),
    )


def _released_state():
    state = RotationReleaseState()
    state.begin_stage(
        "pre", optimized_rotation=np.eye(3), nominal_rotation=np.eye(3),
    )
    state.commit(_rotation((15., 0., 0.)), _cycle(state, np.eye(3), np.eye(3)))
    return state


@pytest.mark.parametrize("frame_mode", ("world", "rotated", "realtime"))
def test_two_nonparallel_increments_distinguish_carry_and_incremental_release(frame_mode):
    state = _released_state()
    release = state.accepted_rotation.copy()
    nominal = np.eye(3)

    for increment in (_rotation((0., 20., 0.)), _rotation((0., 0., 25.))):
        nominal = increment @ nominal
        frame = (
            box_tolerance_frame(nominal) if frame_mode == "realtime"
            else _rotation((7., -11., 5.)) if frame_mode == "rotated"
            else np.eye(3)
        )
        step = _cycle(state, nominal, frame)
        expected = increment @ state.accepted_rotation
        np.testing.assert_allclose(step.carried_rotation, expected, atol=1e-12)
        np.testing.assert_allclose(expected, nominal @ release, atol=1e-12)
        np.testing.assert_allclose(step.incremental_release_coordinates(expected), 0., atol=1e-12)
        np.testing.assert_allclose(step.stage_reference_rotation().T @ expected, release, atol=1e-12)

        spatial = release @ nominal
        assert rotation_distance(spatial, expected) > np.radians(1.)
        assert np.linalg.norm(step.incremental_release_coordinates(spatial)) > np.radians(1.)
        state.commit(expected, step)


@pytest.mark.parametrize("phases", (("post",), ("grasp", "post")))
def test_handoff_realigns_reference_without_changing_command_transport(phases):
    state = _released_state()
    nominal = _rotation((0., 20., 0.))
    step = _cycle(state, nominal, np.eye(3))
    state.commit(step.carried_rotation, step)
    accepted = state.accepted_rotation.copy()
    increment = _rotation((0., 0., 25.))
    without_handoff = _cycle(state, increment @ nominal, np.eye(3)).carried_rotation

    for phase in phases:
        state.begin_stage(phase, optimized_rotation=accepted, nominal_rotation=nominal)
        boundary = _cycle(state, nominal, np.eye(3))
        np.testing.assert_allclose(boundary.stage_reference_rotation(), accepted, atol=1e-12)
        np.testing.assert_allclose(boundary.carried_rotation, accepted, atol=1e-12)
        np.testing.assert_allclose(boundary.stage_relative_coordinates(accepted), 0., atol=1e-12)

    after_handoff = _cycle(state, increment @ nominal, np.eye(3))
    np.testing.assert_allclose(after_handoff.carried_rotation, increment @ accepted, atol=1e-12)
    np.testing.assert_allclose(after_handoff.carried_rotation, without_handoff, atol=1e-12)
