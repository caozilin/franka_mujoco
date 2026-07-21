"""Deterministic checks for the 10 Hz three-stage gripper classifier."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.config import SCENE_PATH
from tasktol.tasks.phases import ManipulationPhase, PhaseClassifier


def run_checks() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    classifier = PhaseClassifier(model)

    observation = classifier.update(np.array((0.040, 0.040)), False)
    assert observation.phase is ManipulationPhase.FREE

    # A command edge has priority even before the physical fingers move.
    observation = classifier.update(np.array((0.040, 0.040)), True)
    assert observation.phase is ManipulationPhase.TRANSITION
    observation = classifier.update(np.array((0.030, 0.030)), True)
    assert observation.phase is ManipulationPhase.TRANSITION

    # Stable non-zero closure means contact/holding according to the requested
    # kinematic heuristic; sub-threshold solver jitter is tolerated.
    observation = classifier.update(np.array((0.0301, 0.0299)), True)
    assert observation.phase is ManipulationPhase.ATTACHED

    observation = classifier.update(np.array((0.0301, 0.0299)), False)
    assert observation.phase is ManipulationPhase.TRANSITION
    observation = classifier.update(np.array((0.040, 0.040)), False)
    assert observation.phase is ManipulationPhase.TRANSITION
    observation = classifier.update(np.array((0.040, 0.040)), False)
    assert observation.phase is ManipulationPhase.FREE

    classifier.reset()
    assert classifier.update(np.zeros(2), True).phase is ManipulationPhase.TRANSITION
    assert classifier.update(np.array((0.010, 0.012)), True).phase is ManipulationPhase.TRANSITION
    print("Three-stage gripper phase checks passed")


if __name__ == "__main__":
    run_checks()
