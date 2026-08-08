from __future__ import annotations

import inspect
import sys

from main import _DEFAULT_SCENE, _DEFAULT_SCENE_GROUP, _remove_option
from tasktol.data.task_sets import TRAINING_TASK_GROUP
from tasktol.simulation.scenes import GEOMETRY_PLATE_BOX_UPRIGHT_SCENE
from tasktol.teleop.app import parse_args
from tasktol.teleop.ui import KeyboardPanel


def test_main_ui_defaults_to_training_tasks_and_sqp(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["main.py"])
    args = parse_args()
    assert args.scene_group == TRAINING_TASK_GROUP
    assert args.scene == GEOMETRY_PLATE_BOX_UPRIGHT_SCENE

    defaults = inspect.signature(KeyboardPanel).parameters
    assert defaults["initial_scene_group"].default == TRAINING_TASK_GROUP
    assert defaults["initial_scene"].default == GEOMETRY_PLATE_BOX_UPRIGHT_SCENE
    assert KeyboardPanel.CONTROLLER_CHOICES[
        KeyboardPanel.DEFAULT_CONTROLLER_LABEL
    ] == "sqp"


def test_supervisor_defaults_do_not_override_training_task_selection() -> None:
    assert _DEFAULT_SCENE_GROUP == TRAINING_TASK_GROUP
    assert _DEFAULT_SCENE == GEOMETRY_PLATE_BOX_UPRIGHT_SCENE
    assert _remove_option(
        ["--scene-choice", "legacy", "--robot", "panda"],
        "--scene-choice",
    ) == ["--robot", "panda"]
