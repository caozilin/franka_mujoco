"""Regression tests for the shared Cartesian trapezoidal trajectory."""

from __future__ import annotations

import numpy as np
import pytest

from tasktol.tasks.planning.pick_place import (
    _append_coordinated_pregrasp,
    _append_final_grasp_descent,
    _final_descent_distance,
    _final_descent_velocity,
    _pregrasp_vertical_profile,
    _pregrasp_vertical_travel,
    append_blended_motion,
    gripper_preclose_dwell_ticks,
)
from tasktol.tasks.planning.types import MotionLimits, TaskFrame


def _positions(
    delta: np.ndarray,
    *,
    start_speed_m_s: float = 0.0,
    end_speed_m_s: float = 0.0,
    deceleration_time_s: float | None = None,
) -> np.ndarray:
    frames: list[TaskFrame] = []
    append_blended_motion(
        frames,
        np.zeros(3),
        np.eye(3),
        np.asarray(delta, dtype=float),
        np.eye(3),
        False,
        "test motion",
        MotionLimits(linear_speed_m_s=0.15, command_rate_hz=10.0),
        start_speed_m_s=start_speed_m_s,
        end_speed_m_s=end_speed_m_s,
        deceleration_time_s=deceleration_time_s,
    )
    return np.vstack((np.zeros(3), *(frame.position for frame in frames)))


def test_raised_cosine_profile_limits_each_cartesian_axis() -> None:
    positions = _positions(np.array((0.30, 0.24, 0.12)))
    velocities = np.diff(positions, axis=0) * 10.0
    accelerations = np.diff(velocities, axis=0) * 10.0

    assert np.max(np.abs(velocities)) <= 0.100000001
    dominant_speed = velocities[:, 0]
    assert np.all(np.diff(dominant_speed[:5]) > 0.0)
    assert np.ptp(accelerations[:4, 0]) > 0.05
    np.testing.assert_allclose(positions[-1], (0.30, 0.24, 0.12))


def test_descent_uses_gentler_deceleration() -> None:
    ascent = _positions(np.array((0.0, 0.0, 0.30)))
    descent = _positions(np.array((0.0, 0.0, -0.30)))
    velocities = -np.diff(descent[:, 2]) * 10.0
    peak_index = int(np.argmax(velocities))
    decelerations = -np.diff(velocities[peak_index:]) * 10.0

    assert len(descent) > len(ascent)
    positive_decelerations = decelerations[decelerations > 1e-8]
    assert positive_decelerations.size >= 9
    assert np.ptp(positive_decelerations) > 0.05
    np.testing.assert_allclose(descent[-1], (0.0, 0.0, -0.30))


def test_pass_through_waypoint_keeps_nonzero_speed() -> None:
    first = _positions(
        np.array((0.0, 0.0, 0.20)), end_speed_m_s=0.10,
    )
    second = _positions(
        np.array((0.20, 0.0, 0.0)),
        start_speed_m_s=0.10,
        end_speed_m_s=0.10,
    )
    first_final_speed = np.linalg.norm(first[-1] - first[-2]) * 10.0
    second_initial_speed = np.linalg.norm(second[1] - second[0]) * 10.0

    assert first_final_speed > 0.09
    assert second_initial_speed > 0.09
    # Landing the analytic endpoint on the 10 Hz command grid may stretch a
    # segment by less than one tick; the pass-through speed stays continuous
    # to within that small discretization error.
    assert abs(first_final_speed - second_initial_speed) < 0.005


def test_explicit_two_second_deceleration_extends_descent() -> None:
    normal = _positions(np.array((0.0, 0.0, -0.30)))
    slower = _positions(
        np.array((0.0, 0.0, -0.30)), deceleration_time_s=2.0,
    )

    # Extending a full-speed raised-cosine ramp from one to two seconds adds
    # one second of ramp but removes half a second of constant-speed cruise.
    assert len(slower) >= len(normal) + 4
    np.testing.assert_allclose(slower[-1], (0.0, 0.0, -0.30))


def test_canonical_final_descent_decelerates_immediately_and_covers_five_cm() -> None:
    times = np.linspace(0.0, 2.0, 21)
    distances = np.asarray([_final_descent_distance(time) for time in times])
    sampled_speeds = np.diff(distances) * 10.0

    assert sampled_speeds[0] < 0.040
    assert np.all(np.diff(sampled_speeds) < 0.0)
    assert sampled_speeds[-1] < 0.001
    assert distances[-1] == pytest.approx(0.050)


def test_pregrasp_and_final_descent_share_velocity_and_acceleration() -> None:
    parameters = _pregrasp_vertical_profile(0.15)
    duration, peak, handoff, acceleration, cruise, deceleration = parameters
    epsilon = 1e-4

    def travel(time_s: float) -> float:
        return _pregrasp_vertical_travel(
            time_s, peak, handoff, acceleration, cruise, deceleration,
        )

    incoming_velocity = (travel(duration) - travel(duration - epsilon)) / epsilon
    incoming_acceleration = (
        travel(duration)
        - 2.0 * travel(duration - epsilon)
        + travel(duration - 2.0 * epsilon)
    ) / epsilon**2
    outgoing_acceleration = (
        _final_descent_velocity(epsilon)
        - _final_descent_velocity(0.0)
    ) / epsilon

    assert incoming_velocity == pytest.approx(0.040, abs=1e-7)
    assert _final_descent_velocity(0.0) == pytest.approx(0.040)
    assert incoming_acceleration == pytest.approx(0.0, abs=1e-4)
    assert outgoing_acceleration == pytest.approx(0.0, abs=1e-7)


def test_coordinated_pregrasp_hands_off_to_two_second_five_cm_descent() -> None:
    frames: list[TaskFrame] = []
    limits = MotionLimits(linear_speed_m_s=0.15, command_rate_hz=10.0)
    grasp = np.array((0.20, 0.0, 0.10))
    handoff, handoff_speed = _append_coordinated_pregrasp(
        frames,
        np.array((0.0, 0.0, 0.30)),
        np.eye(3),
        grasp,
        np.eye(3),
        "test object",
        limits,
    )
    pregrasp_end = len(frames)
    _append_final_grasp_descent(
        frames,
        handoff,
        grasp,
        np.eye(3),
        "test object",
        limits,
        handoff_speed,
    )

    assert handoff_speed == pytest.approx(0.040)
    np.testing.assert_allclose(handoff, (0.20, 0.0, 0.15))
    assert len(frames) - pregrasp_end == 20
    np.testing.assert_allclose(frames[-1].position, grasp)
    incoming_speed = (
        frames[pregrasp_end - 2].position[2]
        - frames[pregrasp_end - 1].position[2]
    ) * limits.command_rate_hz
    outgoing_speed = (
        handoff[2] - frames[pregrasp_end].position[2]
    ) * limits.command_rate_hz
    assert incoming_speed == pytest.approx(0.040, abs=0.002)
    assert outgoing_speed == pytest.approx(0.040, abs=0.002)


def test_grasp_ready_wait_is_uniformly_half_a_second() -> None:
    assert gripper_preclose_dwell_ticks(
        MotionLimits(command_rate_hz=10.0),
    ) == 5
    assert gripper_preclose_dwell_ticks(
        MotionLimits(command_rate_hz=50.0),
    ) == 25
