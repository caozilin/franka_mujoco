from __future__ import annotations

import inspect
import sys
from types import SimpleNamespace

import numpy as np

from main import (
    _DEFAULT_SCENE,
    _DEFAULT_SCENE_GROUP,
    _remove_option,
    _worker_environment,
)
from tasktol.data.task_sets import TRAINING_TASK_GROUP
from tasktol.simulation.scenes import GEOMETRY_PLATE_BOX_UPRIGHT_SCENE
from tasktol.control.ranged_ik.objective import ObjectiveSettings
from tasktol.teleop.app import (
    _initial_profile_loss_weights,
    _resolved_initial_scene_choice,
    parse_args,
)
from tasktol.teleop import ui as teleop_ui
from tasktol.teleop.ui import KeyboardPanel


def test_main_ui_defaults_to_training_tasks_and_sqp(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["main.py"])
    args = parse_args()
    assert args.scene_group == TRAINING_TASK_GROUP
    assert args.scene == GEOMETRY_PLATE_BOX_UPRIGHT_SCENE
    assert args.sqp_loss == "ranged"
    assert args.sqp_hessian_mode == "profile"
    assert args.optimizer_backend == "constrained_sqp"
    assert KeyboardPanel.LOSS_CHOICES == {
        "Legacy RangedIK": "ranged",
        "A: Δq² only": "delta_q_squared_only",
        "B: Δq² − σmin (legacy)": "delta_q_squared_sigma_min_legacy",
        "C: Δq² + conditioning": (
            "delta_q_squared_conditioning_safeguard"
        ),
    }

    defaults = inspect.signature(KeyboardPanel).parameters
    assert defaults["initial_scene_group"].default == TRAINING_TASK_GROUP
    assert defaults["initial_scene"].default == GEOMETRY_PLATE_BOX_UPRIGHT_SCENE
    assert KeyboardPanel.CONTROLLER_LABEL == "Optimizer backend"
    assert KeyboardPanel.CONTROLLER_CHOICES == {
        "Original SQP": "constrained_sqp",
        "IPOPT": "ipopt",
    }
    assert KeyboardPanel.DEFAULT_CONTROLLER_LABEL == "Original SQP"
    assert defaults["initial_optimizer_backend"].default == "constrained_sqp"


def test_ranged_start_keeps_frozen_a_b_c_motion_weight(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["main.py"])
    args = parse_args()

    np.testing.assert_allclose(
        _initial_profile_loss_weights(
            args,
            ObjectiveSettings.reference_defaults(),
        ),
        (1.0, 0.0, 0.1),
    )


def test_supervisor_defaults_do_not_override_training_task_selection() -> None:
    assert _DEFAULT_SCENE_GROUP == TRAINING_TASK_GROUP
    assert _DEFAULT_SCENE == GEOMETRY_PLATE_BOX_UPRIGHT_SCENE
    assert _remove_option(
        ["--scene-choice", "legacy", "--robot", "panda"],
        "--scene-choice",
    ) == ["--robot", "panda"]


def test_supervisor_exposes_project_local_ipopt_runtime(
    tmp_path, monkeypatch,
) -> None:
    runtime = tmp_path / ".runtime" / "ipopt" / "usr" / "lib"
    runtime.mkdir(parents=True)
    (runtime / "libipopt.so.1").touch()
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/native")

    environment = _worker_environment(tmp_path)

    assert environment["LD_LIBRARY_PATH"].split(":") == [
        str(runtime),
        str(runtime / "x86_64-linux-gnu"),
        "/existing/native",
    ]


def test_initial_training_choice_is_resolved_before_first_ui_poll() -> None:
    assert _resolved_initial_scene_choice(
        TRAINING_TASK_GROUP,
        GEOMETRY_PLATE_BOX_UPRIGHT_SCENE,
        None,
    ) == "geometry_plate_box_upright"


def test_numeric_entries_preserve_clipboard_shortcuts() -> None:
    panel = KeyboardPanel.__new__(KeyboardPanel)
    for keysym, state in (("c", 0x0004), ("v", 0x0004), ("Insert", 0x0001)):
        event = SimpleNamespace(keysym=keysym, state=state)
        assert panel._weight_entry_keypress(event) is None


def test_camera_frames_update_independent_main_and_existing_previews(monkeypatch) -> None:
    photos: list[object] = []
    monkeypatch.setattr(
        teleop_ui.ImageTk,
        "PhotoImage",
        lambda image: photos.append(image) or image,
    )
    configured: dict[str, object] = {}
    panel = KeyboardPanel.__new__(KeyboardPanel)
    for name in ("main", "wrist", "side"):
        setattr(
            panel,
            f"{name}_image",
            SimpleNamespace(
                configure=lambda *, image, name=name: configured.__setitem__(
                    name, image,
                ),
            ),
        )

    frames = tuple(
        np.full((3, 4, 3), value, dtype=np.uint8)
        for value in (10, 20, 30)
    )
    panel.main_camera_frame(frames[0])
    panel.camera_frames(*frames[1:])

    assert len(photos) == 3
    assert configured == {
        "main": panel._main_photo,
        "wrist": panel._wrist_photo,
        "side": panel._side_photo,
    }
