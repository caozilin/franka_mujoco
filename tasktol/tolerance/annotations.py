"""Task-level rotational tolerance annotation for completed demonstrations."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..geometry import continuous_rotation_vector, rotation_matrix
from ..tasks.phases import ManipulationPhase


FREE = int(ManipulationPhase.FREE)
TRANSITION = int(ManipulationPhase.TRANSITION)
ATTACHED = int(ManipulationPhase.ATTACHED)

BOX_ROTATION_TOLERANCE_RAD = {
    "free": np.array((0.0, math.radians(30.0), 0.0)),
    "attached": np.array((0.0, 0.0, math.radians(45.0))),
}
_PHASE_TOLERANCE_PROFILE = {FREE: "free", ATTACHED: "attached"}


def box_tolerance_frame(target_rotation: np.ndarray) -> np.ndarray:
    """Build the annotated box frame: world Z and target-aligned horizontal Y."""
    rotation = np.asarray(target_rotation, dtype=float)
    if rotation.shape != (3, 3):
        raise ValueError("Target rotation must be 3x3")
    z_axis = np.array((0.0, 0.0, 1.0))
    y_axis = rotation[:, 1].copy()
    y_axis -= z_axis * float(y_axis @ z_axis)
    if np.linalg.norm(y_axis) < 1e-8:
        # Degenerate only when tool Y is vertical. Project tool X instead and
        # rotate it by 90 degrees so the frame remains deterministic.
        projected_x = rotation[:, 0] - z_axis * float(rotation[:, 0] @ z_axis)
        projected_x /= np.linalg.norm(projected_x)
        y_axis = np.cross(z_axis, projected_x)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


def _pose(position: np.ndarray, rotvec: np.ndarray) -> dict[str, Any]:
    return {
        "position_m": np.asarray(position, dtype=float).tolist(),
        "rotation_vector_base_rad": np.asarray(rotvec, dtype=float).tolist(),
    }


def annotate_box_phases(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach stage endpoint, tolerance frame and tolerance to every frame.

    Stable phase runs receive their own final actual EE pose. A Transition run
    uses the previous stable run for its first half and the next stable run for
    its second half, while its phase label itself remains zero.
    """
    if not frames:
        raise ValueError("Cannot annotate an empty trajectory")
    phases = np.asarray([int(frame["phase"]) for frame in frames], dtype=int)
    if np.any(~np.isin(phases, (TRANSITION, FREE, ATTACHED))):
        raise ValueError("Unknown phase label")

    runs: list[tuple[int, int, int]] = []
    start = 0
    for index in range(1, len(frames) + 1):
        if index == len(frames) or phases[index] != phases[start]:
            runs.append((start, index, int(phases[start])))
            start = index

    stable_annotations: dict[int, dict[str, Any]] = {}
    episode_annotations: list[dict[str, Any]] = []
    previous_tolerance_rotvec = np.array((math.pi, 0.0, 0.0))
    for run_index, (first, end, phase) in enumerate(runs):
        if phase == TRANSITION:
            continue
        final = frames[end - 1]
        target_rotvec = np.asarray(final["ee_state"]["rotation_vector_base_rad"], dtype=float)
        rotation = rotation_matrix(target_rotvec)
        target = _pose(np.asarray(final["ee_state"]["position_m"]), target_rotvec)
        tolerance_rotation = box_tolerance_frame(rotation)
        tolerance_rotvec = continuous_rotation_vector(
            tolerance_rotation, previous_tolerance_rotvec,
        )
        previous_tolerance_rotvec = tolerance_rotvec
        annotation = {
            "id": len(episode_annotations),
            "source_phase": phase,
            "stage_target_pose": target,
            "tolerance_frame_rotation_vector_base_rad": tolerance_rotvec.tolist(),
            "rotation_tolerance_profile": _PHASE_TOLERANCE_PROFILE[phase],
        }
        stable_annotations[run_index] = annotation
        episode_annotations.append(annotation)

    if not stable_annotations:
        raise ValueError("Trajectory contains no stable Free or Attached phase")

    stable_indices = tuple(stable_annotations)
    for run_index, (first, end, phase) in enumerate(runs):
        if phase != TRANSITION:
            annotation = stable_annotations[run_index]
            assignments = [annotation] * (end - first)
        else:
            previous = max((index for index in stable_indices if index < run_index), default=None)
            following = min((index for index in stable_indices if index > run_index), default=None)
            if previous is None:
                previous = following
            if following is None:
                following = previous
            assert previous is not None and following is not None
            midpoint = first + (end - first) // 2
            assignments = [
                stable_annotations[previous if index < midpoint else following]
                for index in range(first, end)
            ]

        for frame, annotation in zip(frames[first:end], assignments, strict=True):
            frame["stage_annotation_id"] = int(annotation["id"])

    return episode_annotations
