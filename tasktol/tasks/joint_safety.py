"""Task-specific controller bounds for joint-safe scripted trajectories."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from ..simulation.robot import RobotHandles
from ..simulation.scenes import (
    GEOMETRY_PLATE_BOX_LYING_SCENE,
    GEOMETRY_PLATE_CYLINDER_LYING_SCENE,
    GEOMETRY_REGION_BOX_LYING_SCENE,
    GEOMETRY_REGION_CYLINDER_LYING_SCENE,
)


_LYING_OBJECT_SCENES = frozenset({
    GEOMETRY_PLATE_BOX_LYING_SCENE,
    GEOMETRY_PLATE_CYLINDER_LYING_SCENE,
    GEOMETRY_REGION_BOX_LYING_SCENE,
    GEOMETRY_REGION_CYLINDER_LYING_SCENE,
})
# Keep three extra degrees in the command so tracking transients cannot erode
# the requested 15-degree physical clearance.
_PANDA_Q7_MIN_LIMIT_MARGIN_RAD = math.radians(18.0)


def trajectory_controller_handles(
    handles: RobotHandles,
    scene_name: str,
) -> RobotHandles:
    """Return controller-only bounds with room before Panda q7's hard stop.

    The physical Panda limit is about +/-166 degrees. Every controller
    reference remains 18 degrees inside both q7 limits, leaving three degrees
    for tracking transients while preserving a 15-degree physical clearance.
    """
    if handles.spec.uid != "panda" or scene_name not in _LYING_OBJECT_SCENES:
        return handles
    lower = np.asarray(handles.joint_lower, dtype=float).copy()
    upper = np.asarray(handles.joint_upper, dtype=float).copy()
    if lower.size < 7:
        return handles
    lower[6] += _PANDA_Q7_MIN_LIMIT_MARGIN_RAD
    upper[6] -= _PANDA_Q7_MIN_LIMIT_MARGIN_RAD
    return replace(handles, joint_lower=lower, joint_upper=upper)
