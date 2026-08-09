"""Offline stage-goal interventions for scripted pick-place trajectories."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..geometry import axis_angle_matrix, rotation_matrix
from ..tasks.planning.types import TaskFrame
from ..tasks.subtasks import identify_pick_place_subtasks
from ..tolerance.annotations import box_tolerance_frame


COUNTERFACTUAL_STAGES = ("pregrasp", "postgrasp")
ROTATION_AXES = ("x", "y", "z")


@dataclass(frozen=True)
class CounterfactualPlan:
    """A complete precomputed trajectory with one modified stage goal."""

    frames: tuple[TaskFrame, ...]
    stage: str
    axis: str
    signed_angle_rad: float
    nominal_target_rotation: np.ndarray
    counterfactual_target_rotation: np.ndarray
    tolerance_frame_rotation: np.ndarray
    pregrasp_endpoint_index: int
    postgrasp_start_index: int
    postgrasp_endpoint_index: int
    verification_index: int
    interventions: tuple["StageRotationIntervention", ...] = ()


@dataclass(frozen=True)
class StageRotationIntervention:
    """One stage's joint rotation-vector intervention in its tolerance frame."""

    stage: str
    rotation_vector_tolerance_frame_rad: np.ndarray
    nominal_target_rotation: np.ndarray
    counterfactual_target_rotation: np.ndarray
    tolerance_frame_rotation: np.ndarray
    start_index: int
    endpoint_index: int
    verification_index: int


def _smoothstep(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def _phase_boundaries(
    frames: tuple[TaskFrame, ...],
    subtask_index: int = 0,
) -> tuple[int, int, int]:
    spans = identify_pick_place_subtasks(frames)
    if not spans:
        raise ValueError("Counterfactual plan has no grasped trajectory segment")
    if not 0 <= int(subtask_index) < len(spans):
        raise ValueError(
            f"Counterfactual subtask index {subtask_index} is outside "
            f"[0, {len(spans) - 1}]",
        )
    span = spans[int(subtask_index)]
    first_closed = span.pregrasp_index + 1
    last_closed = span.postgrasp_index
    postgrasp_start = next(
        (
            index for index in range(first_closed, last_closed + 1)
            if frames[index].gripper_closed
            if frames[index].phase != "Close gripper"
        ),
        first_closed,
    )
    return first_closed - 1, postgrasp_start, last_closed


def build_counterfactual_plan(
    frames: tuple[TaskFrame, ...] | list[TaskFrame],
    stage: str,
    axis: str,
    signed_angle_rad: float,
    subtask_index: int = 0,
) -> CounterfactualPlan:
    """Modify one stage endpoint before execution and rebuild its rotation path.

    The correction is generated once from the stage target and fixed tolerance
    frame.  It is then blended into the precomputed trajectory.  A Pre-grasp
    alternative remains attached to all later targets, matching the live
    controller's optimized-target carry and Post-grasp error-bias semantics.
    """
    source = tuple(frames)
    if not source:
        raise ValueError("Cannot perturb an empty trajectory")
    if stage not in COUNTERFACTUAL_STAGES:
        raise ValueError(f"Unknown counterfactual stage: {stage}")
    if axis not in ROTATION_AXES:
        raise ValueError(f"Unknown rotation axis: {axis}")
    if not np.isfinite(signed_angle_rad):
        raise ValueError("Counterfactual angle must be finite")

    pregrasp_endpoint, postgrasp_start, postgrasp_endpoint = (
        _phase_boundaries(source, subtask_index)
    )
    endpoint = (
        pregrasp_endpoint if stage == "pregrasp" else postgrasp_endpoint
    )
    spans = identify_pick_place_subtasks(source)
    start = (
        0
        if stage == "pregrasp" and subtask_index == 0
        else (
            spans[subtask_index - 1].postgrasp_index + 1
            if stage == "pregrasp"
            else postgrasp_start
        )
    )
    nominal_target = source[endpoint].rotation.copy()
    tolerance_frame = box_tolerance_frame(nominal_target)
    axis_index = ROTATION_AXES.index(axis)
    world_axis = tolerance_frame[:, axis_index]
    full_delta = axis_angle_matrix(world_axis, signed_angle_rad)
    counterfactual_target = full_delta @ nominal_target

    modified: list[TaskFrame] = []
    denominator = max(1, endpoint - start)
    for index, frame in enumerate(source):
        if index < start:
            rotation = frame.rotation.copy()
        else:
            progress = _smoothstep((index - start) / denominator)
            delta = axis_angle_matrix(world_axis, progress * signed_angle_rad)
            rotation = delta @ frame.rotation
        modified.append(TaskFrame(
            frame.position.copy(),
            rotation,
            frame.gripper_closed,
            frame.phase,
        ))

    # A stage tolerance is measured exactly when that stable stage ends.
    # Later grasp/release/subtask motion must not alter this stage's result.
    verification_index = endpoint
    return CounterfactualPlan(
        frames=tuple(modified),
        stage=stage,
        axis=axis,
        signed_angle_rad=float(signed_angle_rad),
        nominal_target_rotation=nominal_target,
        counterfactual_target_rotation=counterfactual_target,
        tolerance_frame_rotation=tolerance_frame,
        pregrasp_endpoint_index=pregrasp_endpoint,
        postgrasp_start_index=postgrasp_start,
        postgrasp_endpoint_index=postgrasp_endpoint,
        verification_index=verification_index,
        interventions=(StageRotationIntervention(
            stage=stage,
            rotation_vector_tolerance_frame_rad=(
                np.eye(3)[axis_index] * signed_angle_rad
            ),
            nominal_target_rotation=nominal_target,
            counterfactual_target_rotation=counterfactual_target,
            tolerance_frame_rotation=tolerance_frame,
            start_index=start,
            endpoint_index=endpoint,
            verification_index=verification_index,
        ),),
    )


def build_joint_counterfactual_plan(
    frames: tuple[TaskFrame, ...] | list[TaskFrame],
    stage_rotation_vectors_rad: dict[str, np.ndarray],
) -> CounterfactualPlan:
    """Apply one or more stage vectors without Euler-order ambiguity.

    Each vector is expressed in that stage's fixed tolerance frame. Pre-grasp
    rotation remains carried into later frames; Post-grasp rotation is then
    composed on top, matching the stage-transition semantics used online.
    """
    source = tuple(frames)
    if not source:
        raise ValueError("Cannot perturb an empty trajectory")
    unknown = set(stage_rotation_vectors_rad).difference(COUNTERFACTUAL_STAGES)
    if unknown:
        raise ValueError(f"Unknown counterfactual stages: {sorted(unknown)}")
    pregrasp_endpoint, postgrasp_start, postgrasp_endpoint = (
        _phase_boundaries(source)
    )
    boundaries = {
        "pregrasp": (0, pregrasp_endpoint),
        "postgrasp": (postgrasp_start, postgrasp_endpoint),
    }
    interventions: list[StageRotationIntervention] = []
    for stage in COUNTERFACTUAL_STAGES:
        if stage not in stage_rotation_vectors_rad:
            continue
        vector = np.asarray(stage_rotation_vectors_rad[stage], dtype=float)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"{stage} intervention must contain three finite values")
        if np.linalg.norm(vector) <= 1e-15:
            continue
        start, endpoint = boundaries[stage]
        nominal = source[endpoint].rotation.copy()
        tolerance_frame = box_tolerance_frame(nominal)
        full_delta = rotation_matrix(tolerance_frame @ vector)
        verification = endpoint
        interventions.append(StageRotationIntervention(
            stage=stage,
            rotation_vector_tolerance_frame_rad=vector.copy(),
            nominal_target_rotation=nominal,
            counterfactual_target_rotation=full_delta @ nominal,
            tolerance_frame_rotation=tolerance_frame,
            start_index=start,
            endpoint_index=endpoint,
            verification_index=verification,
        ))
    if not interventions:
        raise ValueError("Joint counterfactual plan requires a non-zero intervention")

    modified: list[TaskFrame] = []
    for index, frame in enumerate(source):
        rotation = frame.rotation.copy()
        # Fixed stage order makes cross-stage composition reproducible.
        for intervention in interventions:
            if index < intervention.start_index:
                continue
            denominator = max(
                1, intervention.endpoint_index - intervention.start_index,
            )
            progress = _smoothstep(
                (index - intervention.start_index) / denominator,
            )
            delta = rotation_matrix(
                intervention.tolerance_frame_rotation
                @ (progress * intervention.rotation_vector_tolerance_frame_rad)
            )
            rotation = delta @ rotation
        modified.append(TaskFrame(
            frame.position.copy(),
            rotation,
            frame.gripper_closed,
            frame.phase,
        ))

    interventions = [
        replace(
            intervention,
            counterfactual_target_rotation=(
                modified[intervention.endpoint_index].rotation.copy()
            ),
        )
        for intervention in interventions
    ]
    primary = interventions[-1]
    return CounterfactualPlan(
        frames=tuple(modified),
        stage="joint" if len(interventions) > 1 else primary.stage,
        axis="vector",
        signed_angle_rad=float(
            np.linalg.norm(primary.rotation_vector_tolerance_frame_rad),
        ),
        nominal_target_rotation=primary.nominal_target_rotation,
        counterfactual_target_rotation=primary.counterfactual_target_rotation,
        tolerance_frame_rotation=primary.tolerance_frame_rotation,
        pregrasp_endpoint_index=pregrasp_endpoint,
        postgrasp_start_index=postgrasp_start,
        postgrasp_endpoint_index=postgrasp_endpoint,
        verification_index=primary.verification_index,
        interventions=tuple(interventions),
    )
