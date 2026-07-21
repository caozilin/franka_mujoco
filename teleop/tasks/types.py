"""Shared data passed between task skills and the teleoperation executor."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class MotionLimits:
    linear_speed_m_s: float = 0.200
    angular_speed_rad_s: float = math.radians(45.0)
    command_rate_hz: float = 10.0


@dataclass(frozen=True)
class TaskFrame:
    position: np.ndarray
    rotation: np.ndarray
    gripper_closed: bool
    phase: str


@dataclass(frozen=True)
class TaskCommand:
    position: np.ndarray
    rotation: np.ndarray
    gripper_closed: bool
    status: str
