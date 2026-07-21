"""Deterministic checks for the 10 Hz three-stage gripper classifier."""

from __future__ import annotations

import mujoco
import numpy as np

from teleop.config import SCENE_PATH
from teleop.gripper_phase import GripperPhase, GripperPhaseClassifier


def run_checks() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    classifier = GripperPhaseClassifier(model)

    observation = classifier.update(np.array((0.040, 0.040)), False)
    assert observation.phase is GripperPhase.PRE_GRASP

    # A command edge has priority even before the physical fingers move.
    observation = classifier.update(np.array((0.040, 0.040)), True)
    assert observation.phase is GripperPhase.GRASP_RELEASE
    observation = classifier.update(np.array((0.030, 0.030)), True)
    assert observation.phase is GripperPhase.GRASP_RELEASE

    # Stable non-zero closure means contact/holding according to the requested
    # kinematic heuristic; sub-threshold solver jitter is tolerated.
    observation = classifier.update(np.array((0.0301, 0.0299)), True)
    assert observation.phase is GripperPhase.POST_GRASP

    observation = classifier.update(np.array((0.0301, 0.0299)), False)
    assert observation.phase is GripperPhase.GRASP_RELEASE
    observation = classifier.update(np.array((0.040, 0.040)), False)
    assert observation.phase is GripperPhase.GRASP_RELEASE
    observation = classifier.update(np.array((0.040, 0.040)), False)
    assert observation.phase is GripperPhase.PRE_GRASP

    classifier.reset()
    assert classifier.update(np.zeros(2), True).phase is GripperPhase.GRASP_RELEASE
    assert classifier.update(np.array((0.010, 0.012)), True).phase is GripperPhase.GRASP_RELEASE
    print("Three-stage gripper phase checks passed")


if __name__ == "__main__":
    run_checks()
