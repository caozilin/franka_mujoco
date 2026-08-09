from __future__ import annotations

import numpy as np

from tasktol.control.joint_tracker import JointReferenceTracker


def test_zero_error_does_not_modify_reference() -> None:
    tracker = JointReferenceTracker(
        np.full(2, -2.0),
        np.full(2, 2.0),
    )
    reference = np.array((0.4, -0.7))
    command, diagnostics = tracker.update(reference, reference, 0.001)
    np.testing.assert_allclose(command, reference)
    assert diagnostics.maximum_error_rad == 0.0
    assert not diagnostics.saturated


def test_integral_outer_loop_rejects_constant_servo_offset() -> None:
    tracker = JointReferenceTracker(
        np.array((-2.0,)),
        np.array((2.0,)),
    )
    reference = np.array((0.6,))
    actual = np.array((0.0,))
    constant_servo_offset = 0.04
    dt = 0.001
    for _ in range(5000):
        command, _ = tracker.update(reference, actual, dt)
        # Stable first-order position servo with a constant load-dependent
        # offset. A raw reference would settle at reference-offset.
        equilibrium = command - constant_servo_offset
        actual += 20.0 * (equilibrium - actual) * dt
    assert abs(float(actual[0] - reference[0])) < 2.0e-4
    assert float(command[0]) > float(reference[0])


def test_reference_is_not_mutated_and_command_respects_joint_limits() -> None:
    tracker = JointReferenceTracker(
        np.array((-1.0,)),
        np.array((1.0,)),
    )
    reference = np.array((0.99,))
    original = reference.copy()
    command, diagnostics = tracker.update(
        reference,
        np.array((-1.0,)),
        0.1,
    )
    np.testing.assert_array_equal(reference, original)
    assert float(command[0]) == 1.0
    assert diagnostics.saturated
