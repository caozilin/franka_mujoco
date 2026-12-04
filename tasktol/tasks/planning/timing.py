"""Retime preset pose references on the shared command grid."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Set
import math

import numpy as np

from ...geometry import rotation_matrix, rotation_vector
from .types import MotionLimits, TaskFrame


MINIMUM_MOVING_SPEED_FRACTION = 0.10
PRESET_TIMING_REVISION = 2
_SPEED_EPSILON = 1e-9


def preset_speed_fraction(translation: np.ndarray, rotation: np.ndarray,
                          linear_tick_m: float, angular_tick_rad: float) -> float:
    return max(np.linalg.norm(translation) / linear_tick_m,
               np.linalg.norm(rotation) / angular_tick_rad)


def retime_preset_frames(
    frames: list[TaskFrame], initial_position: np.ndarray, initial_rotation: np.ndarray,
    limits: MotionLimits, *, anchors: Set[int] = frozenset(),
    speed_bands: Mapping[int, tuple[float, float]] | None = None,
    blend_speed_at: Set[int] = frozenset(),
    exact_arrivals: Set[int] = frozenset(),
    speed_cap: Callable[[str, TaskFrame], float] | None = None,
) -> tuple[list[TaskFrame], dict[int, int]]:
    """Sample the same pose path with a 10% moving speed floor and explicit holds.

    Distance is the larger of the linear and angular travel, each in units of
    its configured maximum per tick. A speed band starts after its anchor.
    Selected anchors blend into the next band over the preceding motion.
    Anchor indices map to their stop points in the sampled path. Isolated
    movements shorter than the minimum tick remain stationary. At an exact
    arrival a short tail is absorbed by resampling the preceding tick.
    """
    speed_bands = speed_bands or {}
    source = [TaskFrame(initial_position, initial_rotation, False, ""), *frames]
    linear_step = limits.linear_speed_m_s / limits.command_rate_hz
    angular_step = limits.angular_speed_rad_s / limits.command_rate_hz

    def travel(dp, dr):
        return preset_speed_fraction(dp, dr, linear_step, angular_step)

    translations = [right.position - left.position for left, right in zip(source, source[1:])]
    rotations = [rotation_vector(right.rotation @ left.rotation.T) for left, right in zip(source, source[1:])]
    lengths = np.array([travel(dp, dr) for dp, dr in zip(translations, rotations)])
    arc = np.r_[0., np.cumsum(lengths)]
    result = []
    mapped = {-1: -1}
    start = 0
    stopped = True
    previous = source[0]
    band = (MINIMUM_MOVING_SPEED_FRACTION, 1.0)
    blend_indices = iter(sorted(blend_speed_at))
    next_blend = next(blend_indices, None)
    while start < len(frames):
        band = speed_bands.get(start - 1, band)
        while next_blend is not None and next_blend < start:
            next_blend = next(blend_indices, None)
        if lengths[start] <= _SPEED_EPSILON:
            hold = frames[start]
            result.append(TaskFrame(previous.position, previous.rotation, hold.gripper_closed, hold.phase))
            mapped[start] = len(result) - 1
            start += 1
            stopped = True
            continue
        end = start + 1
        while (end < len(frames) and end - 1 not in anchors
               and end - 1 not in speed_bands and lengths[end] > _SPEED_EPSILON
               and frames[end].phase == frames[start].phase
               and frames[end].gripper_closed == frames[start].gripper_closed):
            end += 1

        def pose_at(distance):
            if distance >= arc[end] - 1e-10:
                return frames[end - 1]
            edge = min(end - 1, int(np.searchsorted(arc, distance, side="right") - 1))
            left, right = source[edge:edge + 2]
            fraction = (distance - arc[edge]) / lengths[edge]
            return TaskFrame(left.position + fraction * translations[edge],
                             rotation_matrix(fraction * rotations[edge]) @ left.rotation,
                             right.gripper_closed, right.phase)

        cursor = arc[start]
        segment_begin = len(result)
        segment_entry = previous
        old_index = start
        while arc[end] - cursor > 1e-10:
            remaining = arc[end] - cursor
            edge = int(np.searchsorted(arc, cursor + 1e-10, side="right") - 1)
            floor = MINIMUM_MOVING_SPEED_FRACTION
            lower_speed, upper_speed = band
            blending = False
            if next_blend is not None:
                next_lower, next_upper = speed_bands[next_blend]
                blend_distance = 3.0 * upper_speed
                distance_to_anchor = arc[next_blend + 1] - cursor
                if next_upper < upper_speed and distance_to_anchor < blend_distance:
                    blending = True
                    u = 1.0 - distance_to_anchor / blend_distance
                    weight = u*u*(3 - 2*u)
                    lower_speed += weight * (next_lower - lower_speed)
                    upper_speed += weight * (next_upper - upper_speed)
            hard_cap = band[1]
            if speed_cap is not None:
                hard_cap = min(hard_cap, speed_cap(frames[start].phase, previous))
                upper_speed = min(upper_speed, hard_cap)
            width = floor if stopped else float(np.clip(lengths[edge], lower_speed, upper_speed))
            if not stopped and band[0] == floor and floor < upper_speed < 2 * floor:
                # A narrow band can leave a remainder too long for one tick
                # and too short for two. Reserve enough for all remaining ticks.
                fewest = math.ceil(remaining / upper_speed - _SPEED_EPSILON)
                most = math.floor(remaining / floor + _SPEED_EPSILON)
                if fewest <= most:
                    ticks = min(most, max(fewest, round(remaining / width))) - 1
                    width = float(np.clip(width, remaining - ticks * upper_speed, remaining - ticks * floor))
            if not stopped and _SPEED_EPSILON < remaining - width < floor:
                # Keep the anchor reachable on the command grid when the
                # blended cap would leave an undersized final tick.
                if blending and remaining >= 2 * floor and remaining > upper_speed + _SPEED_EPSILON:
                    width = remaining / 2
                else:
                    end_cap = hard_cap if blending else upper_speed
                    width = remaining if remaining <= end_cap + _SPEED_EPSILON else remaining - floor
            next_cursor = min(arc[end], cursor + width)
            frame = pose_at(next_cursor)
            actual = travel(frame.position - previous.position,
                            rotation_vector(frame.rotation @ previous.rotation.T))
            below_floor = actual < floor - _SPEED_EPSILON and next_cursor < arc[end] - 1e-10
            above_start = stopped and actual > floor + _SPEED_EPSILON
            if below_floor or above_start:
                # A bend can make the direct tick displacement shorter than
                # the arc. A prior hold can also leave a small residual to absorb.
                lower = cursor if above_start else next_cursor
                upper = next_cursor if above_start else min(arc[end], cursor + upper_speed)
                for _ in range(32):
                    middle = 0.5 * (lower + upper)
                    check = pose_at(middle)
                    if travel(check.position - previous.position,
                              rotation_vector(check.rotation @ previous.rotation.T)) < floor:
                        lower = middle
                    else:
                        upper = middle
                next_cursor = upper
                frame = pose_at(next_cursor)
                actual = travel(frame.position - previous.position,
                                rotation_vector(frame.rotation @ previous.rotation.T))
            stopped = actual < floor - _SPEED_EPSILON
            if (stopped and next_cursor >= arc[end] - 1e-10 and end - 1 in exact_arrivals
                    and len(result) > segment_begin):
                # Absorb the tiny tail before the next phase starts. Leaving it
                # pending would make the first same-height tick change Z.
                for first in range(len(result) - 1, segment_begin - 1, -1):
                    prior = result[first - 1] if first > segment_begin else segment_entry
                    tail_dp = frame.position - prior.position
                    tail_dr = rotation_vector(frame.rotation @ prior.rotation.T)
                    total = travel(tail_dp, tail_dr)
                    available = len(result) - first + 1
                    ticks = min(available, math.floor(total / floor + _SPEED_EPSILON))
                    if ticks == 0 or total / ticks > hard_cap + _SPEED_EPSILON:
                        continue
                    for offset in range(1, available):
                        fraction = offset / ticks
                        result[first + offset - 1] = frame if offset >= ticks else TaskFrame(
                            prior.position + fraction * tail_dp, rotation_matrix(fraction * tail_dr) @ prior.rotation,
                            frame.gripper_closed, frame.phase)
                    stopped = ticks < available
                    if stopped:
                        previous = frame
                    break
            if stopped:
                # An isolated move shorter than one minimum-speed tick is a
                # hold. The next motion still targets the original path.
                frame = TaskFrame(previous.position, previous.rotation, frame.gripper_closed, frame.phase)
            result.append(frame)
            while old_index < end and arc[old_index + 1] <= next_cursor + 1e-10:
                mapped[old_index] = len(result) - 1
                old_index += 1
            cursor = next_cursor
            previous = frame
        start = end
    return result, mapped
