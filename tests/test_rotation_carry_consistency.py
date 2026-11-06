"""Compare spatial-release carry with transport by nominal world increments.

These are characterization tests, not a change of the controller convention.
Seed release after the stage anchor is captured: release present at begin_stage
is absorbed into the handoff and cannot expose the within-stage distinction.
All axes are tolerant to isolate transport from strict-axis loss projection.
"""

import numpy as np
import pytest

from tasktol.geometry import rotation_matrix, rotation_tolerance_coordinates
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
    spatial_state = _released_state()
    transported_state = _released_state()
    release = spatial_state.accepted_rotation.copy()
    nominal = np.eye(3)

    for increment in (_rotation((0., 20., 0.)), _rotation((0., 0., 25.))):
        nominal = increment @ nominal
        frame = (
            box_tolerance_frame(nominal) if frame_mode == "realtime"
            else _rotation((7., -11., 5.)) if frame_mode == "rotated"
            else np.eye(3)
        )
        spatial_step = _cycle(spatial_state, nominal, frame)
        transported_step = _cycle(transported_state, nominal, frame)
        previous = transported_state.accepted_rotation.copy()
        transported = increment @ previous
        reference = transported_step.stage_reference_rotation()
        previous_reference = (
            increment.T @ reference
        )
        previous_release = previous @ previous_reference.T

        # Independent closed forms for the two full trajectories.
        np.testing.assert_allclose(spatial_step.carried_rotation, release @ nominal, atol=1e-12)
        np.testing.assert_allclose(transported, nominal @ release, atol=1e-12)
        np.testing.assert_allclose(
            transported, increment @ previous_release @ increment.T @ reference,
            atol=1e-12,
        )
        assert rotation_distance(spatial_step.carried_rotation, transported) > np.radians(1.)

        # Spatial carry has zero loss under the implemented definition.
        np.testing.assert_allclose(
            spatial_step.incremental_release_coordinates(spatial_step.carried_rotation),
            0., atol=1e-12,
        )
        # Applying precisely the nominal increment to the accepted actual pose
        # has nonzero loss under that definition, in every tested chart.
        measured = transported_step.incremental_release_coordinates(transported)
        assert np.linalg.norm(measured) > np.radians(1.)
        commutator = increment @ previous_release @ increment.T @ previous_release.T
        np.testing.assert_allclose(
            measured, rotation_tolerance_coordinates(commutator, np.eye(3), frame),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            rotation_tolerance_coordinates(transported, increment @ previous, frame),
            0., atol=1e-12,
        )
        # Nominal-relative right residual is constant only for left transport.
        np.testing.assert_allclose(reference.T @ transported, release, atol=1e-12)
        spatial_state.commit(spatial_step.carried_rotation, spatial_step)
        transported_state.commit(transported, transported_step)


@pytest.mark.parametrize("phases", (("post",), ("grasp", "post")))
def test_handoff_is_pose_continuous_but_changes_old_release_transport(phases):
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
    assert rotation_distance(after_handoff.carried_rotation, without_handoff) > np.radians(1.)
