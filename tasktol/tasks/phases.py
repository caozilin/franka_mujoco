"""Four-stage gripper phase recognition from 10 Hz finger observations."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import mujoco
import numpy as np


class ManipulationPhase(IntEnum):
    """Canonical TaskTol-VLA phase labels stored in datasets and benchmarks."""

    PREGRASP = 0
    GRASP = 1
    POSTGRASP = 2
    RELEASE = 3

    @property
    def key(self) -> str:
        """Unhyphenated token used in JSON and internal interfaces."""
        return ("pregrasp", "grasp", "postgrasp", "release")[int(self)]

    @property
    def label(self) -> str:
        """Human-readable spelling used by UI and reports."""
        return ("Pre-grasp", "Grasp", "Post-grasp", "Release")[int(self)]

    @classmethod
    def from_key(cls, value: str) -> ManipulationPhase:
        keys = {phase.key: phase for phase in cls}
        try:
            return keys[str(value).lower()]
        except KeyError as error:
            raise ValueError(f"Unknown manipulation phase: {value!r}") from error


@dataclass(frozen=True)
class PhaseObservation:
    phase: ManipulationPhase
    aperture_m: float
    motion_m: float
    commanded_closed: bool


class PhaseClassifier:
    """Classify high-level manipulation phase from symmetric finger slides.

    A tolerance is required because MuJoCo contact stabilization never makes
    floating-point joint positions bit-for-bit constant.  Both finger joints
    are observed independently so opposing drift cannot cancel in their sum.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        motion_threshold_m: float = 0.0002,
        endpoint_threshold_m: float = 0.0005,
        held_aperture_threshold_m: float = 0.001,
        symmetry_threshold_m: float = 0.0005,
    ) -> None:
        joint_ids = np.array([
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1"),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2"),
        ])
        if np.any(joint_ids < 0):
            raise RuntimeError("The Panda model is missing its two finger joints.")
        self.qpos_ids = model.jnt_qposadr[joint_ids].astype(int)
        self.maximum_positions = model.jnt_range[joint_ids, 1].copy()
        self.motion_threshold_m = float(motion_threshold_m)
        self.endpoint_threshold_m = float(endpoint_threshold_m)
        self.held_aperture_threshold_m = float(held_aperture_threshold_m)
        self.symmetry_threshold_m = float(symmetry_threshold_m)
        if min(
            self.motion_threshold_m,
            self.endpoint_threshold_m,
            self.held_aperture_threshold_m,
            self.symmetry_threshold_m,
        ) <= 0.0:
            raise ValueError("Gripper phase thresholds must be positive.")
        self._previous_positions: np.ndarray | None = None
        self._previous_commanded_closed: bool | None = None
        self._previous_phase: ManipulationPhase | None = None

    def reset(self) -> None:
        self._previous_positions = None
        self._previous_commanded_closed = None
        self._previous_phase = None

    def update(
        self,
        finger_positions: np.ndarray,
        commanded_closed: bool,
    ) -> PhaseObservation:
        positions = np.asarray(finger_positions, dtype=float)
        if positions.shape != (2,) or not np.all(np.isfinite(positions)):
            raise ValueError("Finger positions must contain two finite values.")

        if self._previous_positions is None:
            motion = 0.0
            command_changed = False
        else:
            motion = float(np.max(np.abs(positions - self._previous_positions)))
            command_changed = bool(commanded_closed) != self._previous_commanded_closed
        asymmetric = abs(float(positions[0] - positions[1])) > self.symmetry_threshold_m
        moving = motion > self.motion_threshold_m
        aperture = float(np.sum(positions))

        fully_open = bool(np.all(
            positions >= self.maximum_positions - self.endpoint_threshold_m
        ))
        previously_fully_open = bool(
            self._previous_positions is not None
            and np.all(
                self._previous_positions
                >= self.maximum_positions - self.endpoint_threshold_m
            )
        )

        if commanded_closed:
            if command_changed or moving or asymmetric:
                phase = ManipulationPhase.GRASP
            elif aperture > self.held_aperture_threshold_m:
                phase = ManipulationPhase.POSTGRASP
            else:
                # Stable fully closed with no retained aperture is still an
                # unsuccessful grasp attempt, not a post-grasp attachment.
                phase = ManipulationPhase.GRASP
        else:
            release_in_progress = (
                command_changed
                or moving
                or asymmetric
                or self._previous_phase is ManipulationPhase.RELEASE
                or self._previous_commanded_closed is True
            )
            # Keep the first fully-open sample in Release so a completed
            # dataset ends with an explicit release frame. A second stable
            # fully-open sample starts the next pre-grasp subtask.
            release_finished = (
                fully_open
                and previously_fully_open
                and self._previous_phase is ManipulationPhase.RELEASE
                and not command_changed
                and not moving
                and not asymmetric
            )
            if release_finished or (fully_open and not release_in_progress):
                phase = ManipulationPhase.PREGRASP
            else:
                phase = ManipulationPhase.RELEASE

        self._previous_positions = positions.copy()
        self._previous_commanded_closed = bool(commanded_closed)
        self._previous_phase = phase
        return PhaseObservation(
            phase, aperture, motion, bool(commanded_closed),
        )

    def update_from_data(
        self,
        data: mujoco.MjData,
        commanded_closed: bool,
    ) -> PhaseObservation:
        return self.update(data.qpos[self.qpos_ids], commanded_closed)
