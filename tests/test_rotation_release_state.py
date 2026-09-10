import numpy as np

from tasktol.geometry import fixed_xyz_rotation_angles, rotation_matrix
from tasktol.tolerance.release_state import RotationReleaseState


def _state(
    anchor: np.ndarray,
    mask: np.ndarray,
    frame: np.ndarray | None = None,
) -> RotationReleaseState:
    state = RotationReleaseState()
    state.begin_stage(
        "postgrasp",
        np.eye(3) if frame is None else frame,
        mask,
        np.full(3, 0.5),
        np.full(3, 0.5),
        anchor,
        optimized_rotation=anchor,
        nominal_rotation=anchor,
    )
    return state


def test_candidate_measures_nominal_relative_error_not_anchor_increment() -> None:
    nominal = rotation_matrix(np.radians((8.0, -4.0, 20.0)))
    optimized = nominal @ rotation_matrix(np.radians((-17.0, 3.0, 12.0)))
    # Deliberately make the accepted anchor unrelated to nominal.  This was
    # the condition that previously hid roll/pitch in release_increment.
    anchor = rotation_matrix(np.radians((25.0, 11.0, -9.0)))
    state = _state(
        anchor,
        np.array((False, False, True)),
        rotation_matrix(np.radians((3.0, -6.0, 13.0))),
    )

    candidate = state.candidate(
        optimized,
        nominal_rotation=nominal,
    )

    # Release coordinates are expressed in the declared tolerance frame F
    # against the stage-adjusted nominal reference.
    frame = state.frame
    expected = fixed_xyz_rotation_angles(frame.T @ optimized @ nominal.T @ frame)
    np.testing.assert_allclose(
        candidate.stage_relative_error_fixed_xyz_rad,
        expected,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        candidate.current_tolerance_release_rad,
        np.array((0.0, 0.0, expected[2])),
        atol=1e-12,
    )
    assert abs(candidate.stage_relative_error_fixed_xyz_rad[0]) > np.radians(10.0)
    assert abs(candidate.stage_relative_error_fixed_xyz_rad[1]) > np.radians(1.0)


def test_committed_anchor_does_not_change_next_nominal_relative_measurement() -> None:
    nominal = rotation_matrix(np.radians((4.0, 2.0, 15.0)))
    optimized = nominal @ rotation_matrix(np.radians((-6.0, 1.5, 9.0)))
    state = _state(
        rotation_matrix(np.radians((20.0, -8.0, 3.0))),
        np.array((True, True, True)),
    )

    first = state.candidate(optimized, nominal_rotation=nominal)
    state.commit(optimized)
    second = state.candidate(optimized, nominal_rotation=nominal)

    np.testing.assert_allclose(
        second.stage_relative_error_fixed_xyz_rad,
        first.stage_relative_error_fixed_xyz_rad,
    )
    np.testing.assert_allclose(
        second.current_tolerance_release_rad,
        first.current_tolerance_release_rad,
    )


def test_prepare_cycle_activates_only_inward_correction_after_overrun() -> None:
    nominal = rotation_matrix(np.radians((3.0, -2.0, 10.0)))
    state = _state(
        nominal,
        np.array((False, False, True)),
    )
    state.negative_limits = np.radians((-5.0, -5.0, -4.0))
    state.positive_limits = np.radians((5.0, 5.0, 4.0))

    positive_overrun = nominal @ rotation_matrix(np.radians((0.0, 0.0, 12.0)))
    error = state.prepare_cycle(positive_overrun, nominal)
    assert error[2] > state.positive_limits[2]
    np.testing.assert_array_equal(state.cycle_correction_direction, (0, 0, -1))

    negative_overrun = nominal @ rotation_matrix(np.radians((0.0, 0.0, -9.0)))
    state.prepare_cycle(negative_overrun, nominal)
    np.testing.assert_array_equal(state.cycle_correction_direction, (0, 0, 1))

    inside = nominal @ rotation_matrix(np.radians((0.0, 0.0, 2.0)))
    state.prepare_cycle(inside, nominal)
    np.testing.assert_array_equal(state.cycle_correction_direction, (0, 0, 0))
