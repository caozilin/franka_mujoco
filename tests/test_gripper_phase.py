"""Deterministic checks for the 10 Hz four-stage gripper classifier."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.config import SCENE_PATH
from tasktol.config import GRIPPER_OPEN_CTRL
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import find_handles, set_gripper_fully_open, set_home
from tasktol.tasks.phases import (
    ManipulationPhase,
    PhaseClassifier,
    scripted_manipulation_phase,
)


def test_release_to_pregrasp_advances_subtask() -> None:
    model = load_scene_model("Blocks")
    classifier = PhaseClassifier(model)
    assert classifier.update(np.array((0.040, 0.040)), False).subtask_index == 0
    classifier.update(np.array((0.040, 0.040)), True)
    classifier.update(np.array((0.030, 0.030)), True)
    classifier.update(np.array((0.030, 0.030)), True)
    classifier.update(np.array((0.030, 0.030)), True)
    classifier.update(np.array((0.030, 0.030)), False)
    classifier.update(np.array((0.040, 0.040)), False)
    classifier.update(np.array((0.040, 0.040)), False)
    observation = classifier.update(np.array((0.040, 0.040)), False)
    assert observation.phase is ManipulationPhase.PREGRASP
    assert observation.subtask_changed is True
    assert observation.subtask_index == 1


def test_preset_release_waits_for_live_successor_without_phantom_tail_subtask():
    classifier = PhaseClassifier(load_scene_model("Blocks"))
    opened = np.array((.040, .040))
    held = np.array((.030, .030))
    classifier.update(opened, False, semantic_subtask_index=0)
    classifier.update(opened, True, semantic_subtask_index=0)
    for _ in range(3):
        classifier.update(held, True, semantic_subtask_index=0)
    for _ in range(8):
        observation = classifier.update(opened, False, semantic_subtask_index=0)
        assert observation.phase is ManipulationPhase.RELEASE
        assert observation.subtask_index == 0
        assert not observation.subtask_changed
    observation = classifier.update(opened, False, semantic_subtask_index=1)
    assert observation.phase is ManipulationPhase.PREGRASP
    assert observation.subtask_index == 1
    assert observation.subtask_changed
    assert not classifier.update(opened, False, semantic_subtask_index=1).subtask_changed


def test_live_boundary_during_opening_preserves_release_protection():
    classifier = PhaseClassifier(load_scene_model("Blocks"))
    classifier.update(np.array((.040, .040)), False, semantic_subtask_index=0)
    classifier.update(np.array((.040, .040)), True, semantic_subtask_index=0)
    for _ in range(3):
        classifier.update(np.array((.020, .020)), True, semantic_subtask_index=0)
    classifier.update(np.array((.020, .020)), False, semantic_subtask_index=0)
    observation = classifier.update(np.array((.030, .030)), False, semantic_subtask_index=1)
    assert observation.phase is ManipulationPhase.RELEASE
    assert observation.subtask_changed
    for _ in range(3):
        observation = classifier.update(np.array((.040, .040)), False, semantic_subtask_index=1)
    assert observation.phase is ManipulationPhase.PREGRASP
    assert not observation.subtask_changed


def test_terminal_release_override_does_not_start_a_false_subtask() -> None:
    classifier = PhaseClassifier(load_scene_model("Blocks"))
    classifier.update(np.array((0.040, 0.040)), False)
    classifier.update(np.array((0.040, 0.040)), True)
    for _ in range(3):
        classifier.update(np.array((0.030, 0.030)), True)
    classifier.update(np.array((0.030, 0.030)), False)
    for _ in range(5):
        observation = classifier.update(
            np.array((0.040, 0.040)),
            False,
            phase_override=ManipulationPhase.RELEASE,
        )
        assert observation.phase is ManipulationPhase.RELEASE
        assert observation.subtask_changed is False
        assert observation.subtask_index == 0


def test_scripted_phase_lookahead_separates_terminal_release_from_next_subtask() -> None:
    terminal = scripted_manipulation_phase(
        "Retract after placing object",
        False,
        ManipulationPhase.RELEASE,
        has_future_grasp=False,
    )
    next_subtask = scripted_manipulation_phase(
        "Approach second object",
        False,
        ManipulationPhase.RELEASE,
        has_future_grasp=True,
    )
    assert terminal is ManipulationPhase.RELEASE
    assert next_subtask is ManipulationPhase.PREGRASP


def test_scripted_multisubtask_sequence_has_one_real_boundary_and_no_terminal_one() -> None:
    classifier = PhaseClassifier(load_scene_model("Blocks"))
    actions = (
        ("Approach first object", False),
        ("Close gripper", True),
        ("Lift first object", True),
        ("Release first object", False),
        ("Approach second object", False),
        ("Close gripper", True),
        ("Lift second object", True),
        ("Release second object", False),
        ("Retract after placing second object", False),
    )
    previous = ManipulationPhase.PREGRASP
    changes = 0
    for index, (label, closed) in enumerate(actions):
        phase = scripted_manipulation_phase(
            label,
            closed,
            previous,
            has_future_grasp=any(
                future_closed
                for _, future_closed in actions[index + 1:]
            ),
        )
        observation = classifier.update(
            np.array((0.030, 0.030)) if closed else np.array((0.040, 0.040)),
            closed,
            phase_override=phase,
        )
        changes += int(observation.subtask_changed)
        previous = phase

    assert changes == 1
    assert observation.phase is ManipulationPhase.RELEASE
    assert observation.subtask_index == 1


def test_stable_phases_latch_until_the_next_command_edge() -> None:
    classifier = PhaseClassifier(load_scene_model("Blocks"))
    assert classifier.update(np.array((0.040, 0.040)), False).phase is (
        ManipulationPhase.PREGRASP
    )
    for _ in range(5):
        assert classifier.update(np.array((0.040, 0.040)), False).phase is (
            ManipulationPhase.PREGRASP
        )
    assert classifier.update(np.array((0.040, 0.040)), True).phase is (
        ManipulationPhase.GRASP
    )
    classifier.update(np.array((0.030, 0.030)), True)
    classifier.update(np.array((0.030, 0.030)), True)
    assert classifier.update(np.array((0.030, 0.030)), True).phase is (
        ManipulationPhase.POSTGRASP
    )
    for _ in range(5):
        assert classifier.update(np.array((0.030, 0.030)), True).phase is (
            ManipulationPhase.POSTGRASP
        )


def test_zero_width_stable_close_still_enters_postgrasp() -> None:
    classifier = PhaseClassifier(load_scene_model("Blocks"))
    classifier.update(np.array((0.040, 0.040)), False)
    classifier.update(np.array((0.040, 0.040)), True)
    classifier.update(np.array((0.000, 0.000)), True)
    classifier.update(np.array((0.000, 0.000)), True)
    closed = classifier.update(np.array((0.000, 0.000)), True)
    assert closed.phase is ManipulationPhase.POSTGRASP
    classifier.update(np.array((0.000, 0.000)), False)
    classifier.update(np.array((0.040, 0.040)), False)
    classifier.update(np.array((0.040, 0.040)), False)
    observation = classifier.update(np.array((0.040, 0.040)), False)
    assert observation.phase is ManipulationPhase.PREGRASP
    assert observation.subtask_changed is True
    assert observation.subtask_index == 1


def test_asymmetric_fingers_use_stable_total_width() -> None:
    classifier = PhaseClassifier(load_scene_model("Blocks"))
    classifier.update(np.array((0.040, 0.040)), False)
    classifier.update(np.array((0.040, 0.040)), True)
    classifier.update(np.array((0.025, 0.035)), True)
    classifier.update(np.array((0.0251, 0.0349)), True)
    observation = classifier.update(np.array((0.0249, 0.0351)), True)
    assert observation.phase is ManipulationPhase.POSTGRASP


def run_checks() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    classifier = PhaseClassifier(model)

    data = mujoco.MjData(model)
    handles = find_handles(model)
    data.qpos[classifier.qpos_ids] = 0.0
    set_home(model, data, handles)
    np.testing.assert_allclose(data.qpos[classifier.qpos_ids], 0.0, atol=1e-12)
    assert data.ctrl[handles.gripper_id] == GRIPPER_OPEN_CTRL

    data.qpos[classifier.qpos_ids] = (0.01, 0.02)
    set_gripper_fully_open(model, data, handles)
    np.testing.assert_allclose(
        data.qpos[classifier.qpos_ids], classifier.maximum_positions,
        atol=1e-12,
    )
    classifier.reset()

    observation = classifier.update(np.array((0.040, 0.040)), False)
    assert observation.phase is ManipulationPhase.PREGRASP

    # A command edge has priority even before the physical fingers move.
    observation = classifier.update(np.array((0.040, 0.040)), True)
    assert observation.phase is ManipulationPhase.GRASP
    observation = classifier.update(np.array((0.030, 0.030)), True)
    assert observation.phase is ManipulationPhase.GRASP

    # Stable non-zero closure means contact/holding according to the requested
    # kinematic heuristic; sub-threshold solver jitter is tolerated.
    observation = classifier.update(np.array((0.0301, 0.0299)), True)
    assert observation.phase is ManipulationPhase.GRASP
    observation = classifier.update(np.array((0.0301, 0.0299)), True)
    assert observation.phase is ManipulationPhase.POSTGRASP

    observation = classifier.update(np.array((0.0301, 0.0299)), False)
    assert observation.phase is ManipulationPhase.RELEASE
    observation = classifier.update(np.array((0.040, 0.040)), False)
    assert observation.phase is ManipulationPhase.RELEASE
    observation = classifier.update(np.array((0.040, 0.040)), False)
    assert observation.phase is ManipulationPhase.PREGRASP

    classifier.reset()
    assert classifier.update(np.zeros(2), True).phase is ManipulationPhase.GRASP
    assert classifier.update(np.array((0.010, 0.012)), True).phase is ManipulationPhase.GRASP
    assert tuple(phase.key for phase in ManipulationPhase) == (
        "pregrasp", "grasp", "postgrasp", "release",
    )
    print("Four-stage gripper phase checks passed")


if __name__ == "__main__":
    run_checks()
