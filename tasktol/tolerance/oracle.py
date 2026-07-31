"""Privileged tolerance parameters derived from the scripted dataset plan.

This module is deliberately separate from both the policy and the benchmark
runner.  It supplies the first benchmark's oracle condition: the same nominal
stable-phase endpoints and hand-authored tolerance rule used when dataset
episodes are annotated, but computed before a VLA rollout begins.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import mujoco
import numpy as np

from ..geometry import continuous_rotation_vector, rotation_vector
from ..simulation.robot import RobotHandles, ee_pose
from ..tasks.phases import ManipulationPhase
from ..tasks.planning.presets import PresetTaskExecutor
from ..tasks.planning.types import TaskFrame
from .annotations import box_tolerance_frame
from .specification import StageTolerance, TaskTolerance


TOLERANCE_MODE_OFF = "off"
TOLERANCE_MODE_DATASET_ORACLE = "dataset-oracle"
TOLERANCE_MODE_POLICY_PREDICTED = "policy-predicted"
TOLERANCE_MODES = (
    TOLERANCE_MODE_OFF,
    TOLERANCE_MODE_DATASET_ORACLE,
    TOLERANCE_MODE_POLICY_PREDICTED,
)
def _vector3(value: object, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain three finite values")
    return result


@dataclass(frozen=True)
class PlannedStageTolerance:
    """One stable phase's oracle position plus rotational annotation."""

    target_position_m: np.ndarray
    rotation: StageTolerance

    def __post_init__(self) -> None:
        position = _vector3(self.target_position_m, "stage target position").copy()
        position.setflags(write=False)
        object.__setattr__(self, "target_position_m", position)

    def as_dict(self) -> dict[str, object]:
        return {
            "phase": self.rotation.phase.key,
            "stage_target_pose": {
                "position_m": self.target_position_m.tolist(),
                "rotation_vector_base_rad": (
                    self.rotation.target_rotation_vector_base_rad.tolist()
                ),
            },
            "tolerance_frame_rotation_vector_base_rad": (
                self.rotation.tolerance_frame_rotation_vector_base_rad.tolist()
            ),
            "rotation_tolerance_rad": self.rotation.symmetric_limits_rad.tolist(),
        }


@dataclass(frozen=True)
class PlannedTaskTolerance:
    """Precomputed Pre-grasp/Post-grasp parameters for one rollout."""

    pregrasp: PlannedStageTolerance
    postgrasp: PlannedStageTolerance

    @property
    def task_tolerance(self) -> TaskTolerance:
        return TaskTolerance(self.pregrasp.rotation, self.postgrasp.rotation)

    def stable_stage(self, phase: ManipulationPhase) -> PlannedStageTolerance:
        if phase is ManipulationPhase.PREGRASP:
            return self.pregrasp
        if phase is ManipulationPhase.POSTGRASP:
            return self.postgrasp
        raise ValueError("Grasp and Release are intentionally Specific")

    def as_dict(self) -> dict[str, object]:
        return {
            "source": "dataset scripted-plan oracle",
            "pregrasp": self.pregrasp.as_dict(),
            "grasp": {
                "phase": ManipulationPhase.GRASP.key,
                "rotation_tolerance_rad": [0.0, 0.0, 0.0],
            },
            "postgrasp": self.postgrasp.as_dict(),
            "release": {
                "phase": ManipulationPhase.RELEASE.key,
                "rotation_tolerance_rad": [0.0, 0.0, 0.0],
            },
        }


def _stage(
    phase: ManipulationPhase,
    frame: TaskFrame,
    limits: object,
    target_reference: np.ndarray,
    tolerance_reference: np.ndarray,
) -> tuple[PlannedStageTolerance, np.ndarray, np.ndarray]:
    target_rotvec = continuous_rotation_vector(frame.rotation, target_reference)
    tolerance_rotation = box_tolerance_frame(frame.rotation)
    tolerance_rotvec = continuous_rotation_vector(
        tolerance_rotation, tolerance_reference,
    )
    specification = StageTolerance(
        phase=phase,
        target_rotation_vector_base_rad=target_rotvec,
        tolerance_frame_rotation_vector_base_rad=tolerance_rotvec,
        symmetric_limits_rad=_vector3(limits, f"{phase.label} tolerance"),
    )
    return (
        PlannedStageTolerance(frame.position, specification),
        target_rotvec,
        tolerance_rotvec,
    )


def precompute_dataset_oracle_tolerance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: RobotHandles,
    *,
    scene: str,
    task: str,
    profiles_rad: Mapping[str, object],
    initial_rotation_vector: np.ndarray | None = None,
) -> PlannedTaskTolerance:
    """Recreate dataset endpoint annotations before a policy rollout.

    The planner is read-only with respect to the randomized objects.  The last
    open command before the first close is the Pre-grasp endpoint; the last
    closed command before release is the Post-grasp endpoint. These are the
    nominal endpoints used by the completed-demonstration annotator.
    """
    if "pregrasp" not in profiles_rad or "postgrasp" not in profiles_rad:
        raise ValueError(
            "Dataset task metadata must define pregrasp and postgrasp tolerances"
        )
    position, rotation = ee_pose(data, handles)
    home_rotation_vector = (
        rotation_vector(rotation)
        if initial_rotation_vector is None
        else _vector3(initial_rotation_vector, "initial rotation-vector reference")
    )
    planner = PresetTaskExecutor(model, handles)
    planner.start(task, scene, data, position, rotation)
    frames = planner.frames
    closed_indices = [index for index, frame in enumerate(frames) if frame.gripper_closed]
    if not closed_indices or closed_indices[0] == 0:
        raise RuntimeError("Scripted task has no valid Pre-grasp/Post-grasp transition")
    first_closed = closed_indices[0]
    pregrasp_frame = frames[first_closed - 1]
    postgrasp_frame = frames[closed_indices[-1]]

    pregrasp, target_reference, tolerance_reference = _stage(
        ManipulationPhase.PREGRASP,
        pregrasp_frame,
        profiles_rad["pregrasp"],
        home_rotation_vector,
        home_rotation_vector,
    )
    postgrasp, _, _ = _stage(
        ManipulationPhase.POSTGRASP,
        postgrasp_frame,
        profiles_rad["postgrasp"],
        target_reference,
        tolerance_reference,
    )
    return PlannedTaskTolerance(pregrasp, postgrasp)
