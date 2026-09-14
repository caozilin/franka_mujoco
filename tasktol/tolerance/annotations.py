"""Task-level rotational tolerance annotation for completed demonstrations."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..geometry import rotation_matrix
from ..tasks.phases import ManipulationPhase
from ..tasks.catalog import (
    BANANA_TO_PLATE_TASK,
    BANANA_TO_TRAY_TASK,
    BALL_TO_PLATE_TASK,
    BLOCK_TO_PLATE_STABLE_TASK,
    CLICK_BELL_TASK,
    CYLINDER_TO_PLATE_STABLE_TASK,
    LYING_BOX_TO_PLATE_TASK,
    LYING_BOX_TO_REGION_TASK,
    PEAR_TO_BOWL_TASK,
    PEAR_TO_PLATE_TASK,
    PEAR_TO_TRAY_TASK,
    ROTATE_KNOB_TASK,
    STRAWBERRY_TO_TRAY_TASK,
    PRESS_POWER_STRIP_TASK,
    COLOR_BLOCK_STACK_TASKS,
    STACK_COLORED_BLOCKS_TASK,
)
from ..tasks.planning.pot_lid import active_pot_lid_variant
from .specification import symmetric_rotation_tolerance_bounds
from .frame import frame_from_heading, heading_code
from ..simulation.scenes import (
    ADJUST_CYLINDRICAL_BOTTLE_SCENE,
    ADJUST_RECTANGULAR_BOTTLE_SCENE,
    BOX_TO_NARROW_BOX_SCENE,
    CYLINDER_TO_NARROW_BOX_SCENE,
    GEOMETRY_PLATE_BALL_SCENE,
    GEOMETRY_PLATE_BOX_LYING_SCENE,
    GEOMETRY_PLATE_BOX_UPRIGHT_SCENE,
    GEOMETRY_PLATE_CUBE_SCENE,
    GEOMETRY_PLATE_CYLINDER_LYING_SCENE,
    GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE,
    GEOMETRY_REGION_BOX_LYING_SCENE,
    GEOMETRY_REGION_BOX_UPRIGHT_SCENE,
    GEOMETRY_REGION_CUBE_SCENE,
    GEOMETRY_REGION_CYLINDER_LYING_SCENE,
    GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
)


POT_LID_STAGE_ROTATION_MASKS = {
    # XYZ axes in the stage tolerance frame, ordered (pregrasp, postgrasp).
    "cylindrical": ((0, 1, 1), (0, 0, 1)),
    "handle": ((1, 1, 0), (0, 0, 1)),
}

LYING_CYLINDER_STAGE_ROTATION_MASKS = {
    GEOMETRY_PLATE_CYLINDER_LYING_SCENE: (
        (1, 1, 0), (1, 1, 1),
    ),
    GEOMETRY_REGION_CYLINDER_LYING_SCENE: (
        (1, 1, 0), (1, 0, 0),
    ),
}

UPRIGHT_CYLINDER_SCENES = frozenset((
    GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE,
    GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
))
UPRIGHT_CYLINDER_STAGE_ROTATION_MASKS = (
    (0, 1, 1), (0, 0, 1),
)

_STATIC_SCENE_STAGE_ROTATION_MASKS = {
    CYLINDER_TO_NARROW_BOX_SCENE: ((1, 1, 0), (1, 1, 0)),
    BOX_TO_NARROW_BOX_SCENE: ((0, 1, 0), (0, 1, 0)),
    GEOMETRY_PLATE_BOX_UPRIGHT_SCENE: ((0, 1, 0), (1, 1, 1)),
    GEOMETRY_PLATE_BOX_LYING_SCENE: ((0, 1, 0), (1, 1, 1)),
    GEOMETRY_PLATE_CUBE_SCENE: ((0, 1, 0), (1, 1, 1)),
    GEOMETRY_PLATE_BALL_SCENE: ((1, 1, 1), (1, 1, 1)),
    GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE: ((0, 1, 1), (1, 1, 1)),
    GEOMETRY_PLATE_CYLINDER_LYING_SCENE: ((1, 1, 0), (1, 1, 1)),
    GEOMETRY_REGION_BOX_UPRIGHT_SCENE: ((0, 1, 0), (0, 0, 0)),
    GEOMETRY_REGION_BOX_LYING_SCENE: ((0, 1, 0), (0, 0, 0)),
    GEOMETRY_REGION_CUBE_SCENE: ((0, 1, 0), (0, 0, 0)),
    GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE: UPRIGHT_CYLINDER_STAGE_ROTATION_MASKS,
    GEOMETRY_REGION_CYLINDER_LYING_SCENE: ((1, 1, 0), (1, 0, 0)),
    ADJUST_CYLINDRICAL_BOTTLE_SCENE: ((1, 1, 0), (0, 0, 1)),
    ADJUST_RECTANGULAR_BOTTLE_SCENE: ((0, 1, 0), (0, 0, 1)),
}

_STATIC_SCENE_TASK_STAGE_ROTATION_MASKS = {
    (
        GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE,
        CYLINDER_TO_PLATE_STABLE_TASK,
    ): ((0, 1, 1), (0, 0, 1)),
    (
        GEOMETRY_PLATE_CYLINDER_LYING_SCENE,
        CYLINDER_TO_PLATE_STABLE_TASK,
    ): ((1, 1, 0), (1, 0, 1)),
    (
        GEOMETRY_PLATE_BOX_UPRIGHT_SCENE,
        BLOCK_TO_PLATE_STABLE_TASK,
    ): ((0, 1, 0), (0, 0, 1)),
    (
        GEOMETRY_PLATE_BOX_LYING_SCENE,
        BLOCK_TO_PLATE_STABLE_TASK,
    ): ((0, 1, 0), (0, 0, 1)),
}

_STATIC_TASK_STAGE_ROTATION_MASKS = {
    BALL_TO_PLATE_TASK: ((1, 1, 1), (1, 1, 1)),
    CLICK_BELL_TASK: ((1, 1, 1), (1, 1, 1)),
    PRESS_POWER_STRIP_TASK: ((1, 1, 1), (1, 1, 1)),
    BANANA_TO_PLATE_TASK: ((1, 1, 0), (1, 1, 1)),
    BANANA_TO_TRAY_TASK: ((1, 1, 0), (1, 1, 1)),
    PEAR_TO_PLATE_TASK: ((1, 1, 1), (1, 1, 1)),
    PEAR_TO_TRAY_TASK: ((1, 1, 1), (1, 1, 1)),
    PEAR_TO_BOWL_TASK: ((1, 1, 1), (1, 1, 1)),
    STRAWBERRY_TO_TRAY_TASK: ((1, 1, 1), (1, 1, 1)),
    ROTATE_KNOB_TASK: ((0, 1, 0), (0, 0, 0)),
    # These two instructions share exactly the same visual scene.  Their
    # different Post-grasp masks are the tolerance-discrimination signal:
    # the plate accepts arbitrary final rotation while the matching white
    # region requires the authored alignment.
    LYING_BOX_TO_PLATE_TASK: ((0, 1, 0), (1, 1, 1)),
    LYING_BOX_TO_REGION_TASK: ((0, 1, 0), (0, 0, 0)),
}


def static_stage_rotation_masks(
    scene: str,
    task: str,
) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
    """Return a model-independent mask for a registered scene or task."""
    return _STATIC_SCENE_TASK_STAGE_ROTATION_MASKS.get(
        (str(scene), str(task)),
        _STATIC_SCENE_STAGE_ROTATION_MASKS.get(
            str(scene), _STATIC_TASK_STAGE_ROTATION_MASKS.get(str(task)),
        ),
    )


def lying_cylinder_stage_rotation_masks(
    scene: str,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return destination-specific Pre/Post masks for a lying cylinder."""
    try:
        return LYING_CYLINDER_STAGE_ROTATION_MASKS[str(scene)]
    except KeyError as error:
        raise ValueError(f"Not a lying-cylinder training scene: {scene!r}") from error


def pot_lid_stage_rotation_masks(
    lid_kind: str,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return the declared Pre/Post XYZ mask for one lid geometry."""
    try:
        return POT_LID_STAGE_ROTATION_MASKS[str(lid_kind)]
    except KeyError as error:
        raise ValueError(f"Unknown pot-lid geometry: {lid_kind!r}") from error


def active_pot_lid_stage_rotation_masks(
    model: Any,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Resolve the tolerance mask after seeded scene activation."""
    kind, _, _ = active_pot_lid_variant(model)
    return pot_lid_stage_rotation_masks(kind)


BOX_ROTATION_TOLERANCE_BOUNDS_RAD = {
    "pregrasp": symmetric_rotation_tolerance_bounds((0.0, math.radians(30.0), 0.0)),
    "grasp": np.zeros(6),
    "postgrasp": symmetric_rotation_tolerance_bounds((0.0, 0.0, math.radians(30.0))),
    "release": np.zeros(6),
}

STACK_ROTATION_TOLERANCE_BOUNDS_RAD = {
    "pregrasp": symmetric_rotation_tolerance_bounds((0.0, math.radians(30.0), 0.0)),
    "grasp": np.zeros(6),
    "postgrasp": np.zeros(6),
    "release": np.zeros(6),
}


def task_rotation_tolerance_profiles(task: str) -> dict[str, np.ndarray]:
    """Return the declared profile used by collection and benchmarking."""
    profiles = (
        STACK_ROTATION_TOLERANCE_BOUNDS_RAD
        if task in (*COLOR_BLOCK_STACK_TASKS, STACK_COLORED_BLOCKS_TASK)
        else BOX_ROTATION_TOLERANCE_BOUNDS_RAD
    )
    return {name: value.copy() for name, value in profiles.items()}


def box_tolerance_frame(target_rotation: np.ndarray) -> np.ndarray:
    """Build the annotated box frame: world Z and target-aligned horizontal Y."""
    return frame_from_heading(heading_code(target_rotation))


def _pose(position: np.ndarray, rotvec: np.ndarray) -> dict[str, Any]:
    return {
        "position_m": np.asarray(position, dtype=float).tolist(),
        "rotation_vector_base_rad": np.asarray(rotvec, dtype=float).tolist(),
    }


def annotate_box_phases(
    frames: list[dict[str, Any]],
    *,
    initial_rotation_vector: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Attach stage endpoint, tolerance frame and tolerance to every frame.

    Pre-grasp, Post-grasp and Release runs receive their own final nominal
    target pose. Measured EE tracking error must remain an observation and
    must not shift either the task goal or its tolerance frame. Grasp keeps
    its own phase label but its first/second halves reference the neighbouring
    Pre-grasp/Post-grasp annotations. Release references its zero profile.
    """
    if not frames:
        raise ValueError("Cannot annotate an empty trajectory")
    if initial_rotation_vector is None:
        initial_rotation_vector = np.asarray(
            frames[0]["ee_state"]["rotation_vector_base_rad"], dtype=float,
        )
    else:
        initial_rotation_vector = np.asarray(initial_rotation_vector, dtype=float)
    if initial_rotation_vector.shape != (3,) or not np.all(np.isfinite(initial_rotation_vector)):
        raise ValueError("Initial rotation-vector reference must contain three finite values")
    phases = [ManipulationPhase.from_key(str(frame["phase"])) for frame in frames]

    runs: list[tuple[int, int, ManipulationPhase]] = []
    start = 0
    for index in range(1, len(frames) + 1):
        if index == len(frames) or phases[index] != phases[start]:
            runs.append((start, index, phases[start]))
            start = index

    episode_annotations: list[dict[str, Any]] = []
    run_annotations: dict[int, dict[str, Any]] = {}
    for run_index, (first, end, phase) in enumerate(runs):
        if phase is ManipulationPhase.GRASP:
            continue
        final = frames[end - 1]
        nominal_target = final["nominal_target_pose"]
        target_rotvec = np.asarray(
            nominal_target["rotation_vector_base_rad"], dtype=float,
        )
        rotation = rotation_matrix(target_rotvec)
        target = _pose(np.asarray(nominal_target["position_m"]), target_rotvec)
        frame_code = heading_code(rotation)
        annotation = {
            "id": len(episode_annotations),
            "subtask_index": int(final.get("subtask_index", 0)),
            "source_phase": phase.key,
            "stage_target_pose": target,
            "tolerance_frame_code": frame_code.tolist(),
            "rotation_tolerance_profile": phase.key,
        }
        episode_annotations.append(annotation)
        run_annotations[run_index] = annotation

    for run_index, (first, end, phase) in enumerate(runs):
        if phase is not ManipulationPhase.GRASP:
            assignments = [run_annotations[run_index]] * (end - first)
        else:
            previous = max((
                index for index in run_annotations
                if index < run_index
                and runs[index][2] is ManipulationPhase.PREGRASP
            ), default=None)
            following = min((
                index for index in run_annotations
                if index > run_index
                and runs[index][2] is ManipulationPhase.POSTGRASP
            ), default=None)
            # Failed attempts may never establish Post-grasp. They are still
            # serialized for diagnostics, so fall back to the one available
            # stable side; successful demonstrations always have both.
            if previous is None:
                previous = following
            if following is None:
                following = previous
            if previous is None or following is None:
                raise ValueError(
                    "Grasp annotation has neither Pre-grasp nor Post-grasp context"
                )
            midpoint = first + (end - first) // 2
            assignments = [
                run_annotations[previous if index < midpoint else following]
                for index in range(first, end)
            ]
        for frame, annotation in zip(frames[first:end], assignments, strict=True):
            frame["stage_annotation_id"] = int(annotation["id"])

    return episode_annotations
