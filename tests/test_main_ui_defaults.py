from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from main import (
    _DEFAULT_SCENE,
    _DEFAULT_SCENE_GROUP,
    _remove_option,
    _worker_environment,
    supervise,
)
from tasktol.data.task_sets import TRAINING_TASK_GROUP
from tasktol.simulation.scenes import GEOMETRY_PLATE_BOX_UPRIGHT_SCENE
from tasktol.control.task_space.objective import ObjectiveSettings
from tasktol.teleop.app import (
    _initial_profile_loss_weights,
    _resolved_initial_scene_choice,
    parse_args,
)
from tasktol.teleop import ui as teleop_ui
from tasktol.teleop.ui import KeyboardPanel
from tasktol.tolerance.frame import (
    TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
    TOLERANCE_FRAME_MODE_STAGE_ENDPOINT,
)


def test_main_ui_defaults_to_training_tasks_and_ipopt(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["main.py"])
    args = parse_args()
    assert args.scene_group == TRAINING_TASK_GROUP
    assert args.scene == GEOMETRY_PLATE_BOX_UPRIGHT_SCENE
    assert args.sqp_loss == "delta-q-squared-ema-release"
    assert args.workspace_boundary is False
    assert not hasattr(args, "sqp_conditioning_weight")
    assert KeyboardPanel.LOSS_CHOICES == {
        "Δq² + EMA release": "delta_q_squared_ema_release",
    }

    defaults = inspect.signature(KeyboardPanel).parameters
    assert defaults["initial_scene_group"].default == TRAINING_TASK_GROUP
    assert defaults["initial_scene"].default == GEOMETRY_PLATE_BOX_UPRIGHT_SCENE
    assert defaults["initial_workspace_boundary"].default is False
    assert "initial_optimizer_backend" not in defaults


def test_dls_and_soft_joint_limit_policy_are_absent() -> None:
    project_root = Path(__file__).resolve().parents[1]
    assert not (project_root / "tasktol/control/dls.py").exists()
    settings = ObjectiveSettings.reference_defaults()
    assert not hasattr(settings, "joint_limit_weight")
    assert "Joint limits" not in KeyboardPanel.PENALTY_TERMS
    assert len(KeyboardPanel.WEIGHT_FIELDS) == 5


def test_main_camera_defaults() -> None:
    assert KeyboardPanel.MAIN_CAMERA_DEFAULT_X_OFFSET_M == -0.020
    assert KeyboardPanel.MAIN_CAMERA_DEFAULT_Z_OFFSET_M == 0.008
    assert KeyboardPanel.MAIN_CAMERA_DEFAULT_PITCH_OFFSET_DEG == -4.0


def test_ui_exposes_both_tolerance_frame_release_branches() -> None:
    assert tuple(KeyboardPanel.TOLERANCE_FRAME_MODE_LABELS.values()) == (
        TOLERANCE_FRAME_MODE_STAGE_ENDPOINT,
        TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
    )


def test_tolerance_frame_branch_buttons_lock_for_whole_task() -> None:
    states: list[str] = []
    panel = KeyboardPanel.__new__(KeyboardPanel)
    panel._tolerance_frame_mode_buttons = [
        SimpleNamespace(configure=lambda *, state: states.append(state)),
        SimpleNamespace(configure=lambda *, state: states.append(state)),
    ]

    panel.set_tolerance_frame_mode_locked(True)
    panel.set_tolerance_frame_mode_locked(False)

    assert states == ["disabled", "disabled", "normal", "normal"]


def test_maintained_start_exposes_only_motion_and_ema_weights(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["main.py"])
    args = parse_args()

    np.testing.assert_allclose(
        _initial_profile_loss_weights(
            args,
            ObjectiveSettings.reference_defaults(),
        ),
        (1.0, 10.0),
    )


def test_ema_default_is_shared_and_explicit_override_is_preserved(monkeypatch) -> None:
    from tasktol.counterfactual.runner import CounterfactualTrialSpec

    assert ObjectiveSettings.delta_q_squared_only().ema_release_loss_weight == 10
    assert ObjectiveSettings.delta_q_squared_conditioning_safeguard().ema_release_loss_weight == 10
    assert ObjectiveSettings.delta_q_squared_sigma_min().ema_release_loss_weight == 10
    assert ObjectiveSettings.delta_q_squared_sigma_min_penalty(
        kind="squared_hinge",warning_threshold=1,sigma_min_weight=0,
    ).ema_release_loss_weight == 10
    assert CounterfactualTrialSpec().sqp_loss_weights == (1,0,10)
    monkeypatch.setattr(sys,"argv",["main.py","--sqp-ema-release-loss-weight","0.4"])
    args = parse_args()
    np.testing.assert_array_equal(_initial_profile_loss_weights(args,ObjectiveSettings.reference_defaults()),(1,0.4))
    assert ObjectiveSettings.delta_q_squared_sigma_min_penalty(
        kind="squared_hinge",warning_threshold=1,sigma_min_weight=0,ema_release_loss_weight=0,
    ).ema_release_loss_weight == 0


def test_motion_and_ema_release_weights_are_editable() -> None:
    states: list[str] = []
    panel = KeyboardPanel.__new__(KeyboardPanel)
    panel._loss_profile_label = SimpleNamespace(
        get=lambda: "Δq² + EMA release",
    )
    panel._loss_profile = SimpleNamespace(
        get=lambda: "delta_q_squared_ema_release",
        set=lambda _value: None,
    )
    panel._weight_entries = [
        SimpleNamespace(configure=lambda **_kwargs: None),
    ]
    panel._sqp_loss_weight_entries = [
        SimpleNamespace(configure=lambda *, state: states.append(state)),
        SimpleNamespace(configure=lambda *, state: states.append(state)),
    ]

    panel._update_loss_profile_widget_state()

    assert states == ["normal", "normal"]


def test_supervisor_defaults_do_not_override_training_task_selection() -> None:
    assert _DEFAULT_SCENE_GROUP == TRAINING_TASK_GROUP
    assert _DEFAULT_SCENE == GEOMETRY_PLATE_BOX_UPRIGHT_SCENE
    assert _remove_option(
        ["--scene-choice", "legacy", "--robot", "panda"],
        "--scene-choice",
    ) == ["--robot", "panda"]


@pytest.mark.parametrize(("options", "enabled"), (
    ([], True),
    (["--scene", "Cylinder to Narrow Box"], True),
    (["--scene", "Cylinder to Narrow Box", "--scene-group", "existing_scenes"], True),
    (["--scene", "Blocks"], False),
    (["--scene", "Cylinder to Narrow Box", "--scene-group", "unseen_objects"], False),
    (["--no-fixed-training"], False),
))
def test_main_chooses_fixed_training_for_supported_training_scenes(monkeypatch, options, enabled):
    monkeypatch.setattr(sys, "argv", ["main.py", *options])
    assert parse_args(default_fixed_training=True).fixed_training is enabled


def test_supervisor_preserves_seed_and_boundary_across_scene_workers(monkeypatch):
    commands = []

    def worker(command, **_):
        commands.append(command)
        handoff = Path(command[command.index("--_scene-handoff") + 1])
        handoff.write_text(json.dumps({
            "scene": "Cylinder to Narrow Box", "robot": "ur5e",
            "domain_seed": 42, "workspace_boundary": False,
        } if len(commands) == 1 else None))
        return SimpleNamespace(wait=lambda: 0)

    monkeypatch.setattr("main.subprocess.Popen", worker)
    assert supervise(["--workspace-boundary"]) == 0
    assert "--domain-seed" not in commands[0]
    assert commands[1][commands[1].index("--domain-seed") + 1] == "42"
    assert "--workspace-boundary" in commands[0]
    assert "--workspace-boundary" not in commands[1]
    assert "--no-workspace-boundary" in commands[1]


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


@pytest.mark.parametrize("home_hold", (False, True))
def test_current_sigma_display_is_independent_of_optimizer_diagnostics(home_hold) -> None:
    panel = KeyboardPanel.__new__(KeyboardPanel)
    interpreter = teleop_ui.tk.Tcl()
    for name in (
        "sigma_min_state", "_ema_release_state", "joints", "pose",
        "error_state", "rotation_tolerance_state", "ik_state",
    ):
        setattr(panel, name, teleop_ui.tk.StringVar(master=interpreter))
    panel._telemetry_rotvec_rad = np.zeros(3)
    panel._ik_state_label = SimpleNamespace(configure=lambda **_kwargs: None)
    panel._draw_goal_error = lambda _error: None
    panel._draw_penalty_chart = lambda _penalties: None
    diagnostics = SimpleNamespace(
        feasible=True, cost=0.0, iterations=1, elapsed_ms=1.0,
        position_residual=0.0, strict_rotation_residual=0.0,
        status="success", sigma_min_gap_normalized=0.1,
        sigma_min_normalized=0.9, task_penalties={},
    )
    for value, expected in (
        (0.0123456, "0.012346"),
        (1.0e-6, "0.000001"),
        (1.0e-9, "0.000000"),
        (0.0, "0.000000"),
        (None, "--"),
        (float("nan"), "--"),
    ):
        panel.telemetry(
            np.zeros(7), np.zeros(3), np.eye(3), np.zeros(6),
            diagnostics, home_hold, current_sigma_min=value,
        )
        assert panel.sigma_min_state.get() == f"Current σmin (velocity-normalized, full J): {expected}"
