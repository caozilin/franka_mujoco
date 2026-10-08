"""UI playback changes scheduling, never the simulated execution stream."""
from __future__ import annotations

from dataclasses import fields
import json
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from tasktol.teleop import app
from tasktol.teleop.playback import SimulationPlaybackClock
from tasktol.teleop.ui import InputSnapshot
from tasktol.simulation.preset_runtime import PresetSimulationBackend
from tasktol.tasks.catalog import WIPE_WHITEBOARD_TASK
from tasktol.tolerance.frame import TOLERANCE_FRAME_MODE_REALTIME_NOMINAL


@pytest.mark.parametrize("scale", (0.05, 0.5, 1.0, 2.0, 5.0))
def test_playback_clock_preserves_simulated_time_per_wall_second(scale):
    clock = SimulationPlaybackClock(0.001, 60.0)
    frames = [clock.frame(scale) for _ in range(600)]
    simulation_time = sum(count for count, _ in frames) * 0.001
    wall_time = sum(period for _, period in frames)
    assert simulation_time / wall_time == pytest.approx(scale)
    assert all(count >= 1 and period > 0 for count, period in frames)
    if scale >= 0.5:
        assert abs(simulation_time - 10.0 * scale) < 0.001 + 1e-9


def test_playback_clock_accepts_live_multiplier_changes_without_skipping_steps():
    clock = SimulationPlaybackClock(0.001, 60.0)
    for scale in (1.0, 5.0, 0.05, 2.0, 0.5):
        count, period = clock.frame(scale)
        assert count * clock.physics_dt == pytest.approx(scale * period)


@pytest.mark.parametrize("scale", (0.0, -1.0, float("nan"), float("inf")))
def test_playback_clock_rejects_invalid_multiplier(scale):
    with pytest.raises(ValueError):
        SimulationPlaybackClock(0.001, 60.0).frame(scale)


class _DisplayPanel:
    """Replace only widgets; app.run owns planning, control and all physics."""
    tolerance_enabled = False

    def __init__(self, weights, **initial):
        self.initial = initial
        self.weights = weights
        self.scale = initial["initial_playback_scale"]
        self.running = True
        self.closed = False
        self.active_stage = 0
        self.active_dofs = np.ones(6, dtype=bool)
        self.context = None
        self.execute = False
        self.status = ""
        self.polls = 0

    def configure_automated_run(self, *, domain_seed, speed_scale):
        self.scale = speed_scale
        self.execute = True

    def apply_task_tolerance_context(self, context):
        self.context = context
        self._update_axes()

    def _update_axes(self):
        self.active_dofs[:] = True
        if self.tolerance_enabled and self.context is not None and self.active_stage in (0, 2):
            stage = self.context.pregrasp if self.active_stage == 0 else self.context.postgrasp
            self.active_dofs[3:] = ~stage.ranged_axes.astype(bool)

    def set_gripper_phase(self, observation):
        self.active_stage = int(observation.phase)
        self._update_axes()

    def set_gripper(self, closed):
        self.closed = closed

    def preset_task_status(self, status):
        self.status = status

    def close(self):
        self.running = False

    def __getattr__(self, name):
        # Remaining methods only update labels and widget state.
        return lambda *args, **kwargs: None

    def snapshot(self):
        self.polls += 1
        assert self.polls < 10000, self.status
        if self.status == "success" or self.status.startswith("failed:"):
            self.running = False
        stage = None if self.context is None else (
            self.context.pregrasp if self.active_stage < 2 else self.context.postgrasp
        )
        rotation = np.diag((1.0, -1.0, -1.0))
        values = dict(
            pressed=set(), gripper_closed=self.closed, home_requested=False,
            reset_scene_requested=False, toggled_dofs=(), active_dofs=self.active_dofs.copy(),
            active_stage=self.active_stage, tolerance_enabled=self.tolerance_enabled,
            tolerance_frame_mode=TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
            tolerance_target_position=(np.zeros(3) if stage is None else stage.target_position.copy()),
            rotation_tolerance_rad=np.radians((30.0, 30.0, 30.0)),
            rotation_tolerance_target=rotation if stage is None else stage.target_rotation.copy(),
            rotation_tolerance_frame=rotation if stage is None else stage.tolerance_frame.copy(),
            capture_tolerance_target_stage=None, capture_tolerance_frame_stage=None,
            rotation_in_base=False, teleop_speed_scale=self.scale, toggle_evaluation=False,
            toggle_trajectory=False, play_trajectory=False, objective_weights=self.weights.copy(),
            loss_profile="delta_q_squared_ema_release", sqp_loss_weights=np.array((1.0, 0.1)),
            robot_uid="panda", scene_name="Whiteboard", scene_group=self.initial["initial_scene_group"],
            scene_choice=self.initial["initial_scene_choice"], preset_task_name=WIPE_WHITEBOARD_TASK,
            execute_preset_task=self.execute, camera_x_offset=0.0, camera_z_offset=0.0,
            camera_pitch_offset_deg=0.0, main_camera_x_offset=-0.020,
            main_camera_z_offset=0.008, main_camera_pitch_offset_deg=-4.0,
            domain_seed=25, show_reachability_map=False, domain_randomization_enabled=False,
            boundary_unreachable_placement=False, workspace_boundary_distance_min=1.0,
            workspace_boundary_distance_max=1.0, creation_mode=False, layout_edit_commands=(),
        )
        assert set(values) == {field.name for field in fields(InputSnapshot)}
        self.execute = False
        return InputSnapshot(**values)


@pytest.mark.parametrize("tolerance", (False, True))
def test_displayed_ui_1x_and_5x_execute_identical_physics(monkeypatch, tmp_path, tolerance):
    # Stub presentation only: run the actual UI loop and canonical backend.
    monkeypatch.setattr(app, "KeyboardPanel", _DisplayPanel)
    monkeypatch.setattr(_DisplayPanel, "tolerance_enabled", tolerance)
    monkeypatch.setattr(app.mujoco, "Renderer", lambda *args, **kwargs: SimpleNamespace(
        update_scene=lambda *args, **kwargs: None,
        render=lambda: np.zeros((2, 2, 3), dtype=np.uint8), close=lambda: None,
    ))
    monkeypatch.setattr(app.time, "sleep", lambda duration: None)
    monkeypatch.setattr(app, "GripperTableContactMarkers", lambda *args: None)
    original = PresetSimulationBackend.step_physics
    histories = []
    budgets = []
    streams = []
    original_solve = app.solve_stage_relative_target

    def solve(ik, *args, **kwargs):
        budgets[-1].append(ik.settings.max_cpu_time_s)
        result = original_solve(ik, *args, **kwargs)
        streams[-1].append(result[0].copy())
        return result

    def physics(backend, **kwargs):
        assert kwargs["speed_scale"] == 1.0
        result = original(backend, **kwargs)
        histories[-1].append(np.concatenate((
            backend.data.qpos.copy(), backend.data.qvel.copy(),
            backend.data.ctrl.copy(),
        )))
        return result

    monkeypatch.setattr(app, "solve_stage_relative_target", solve)
    monkeypatch.setattr(PresetSimulationBackend, "step_physics", physics)
    for scale in (1.0, 5.0):
        histories.append([])
        budgets.append([])
        streams.append([])
        output = tmp_path / f"ui_{scale:g}.json"
        monkeypatch.setattr(sys, "argv", [
            "main.py", "--scene", "Whiteboard", "--scene-choice", "whiteboard",
            "--auto-execute-preset", "--domain-seed", "25",
            "--simulation-speed-scale", str(scale), "--diagnostics-output", str(output),
            "--duration", "30",
        ])
        args = app.parse_args()
        app.run(args)
        report = json.loads(output.read_text())
        assert report["preset_status"] == "success"
        assert report["speed_scale_semantics"] == "wall_clock_playback_only"
        assert all(budget == args.ipopt_max_time for budget in budgets[-1])
    # Display refresh can leave a few extra idle steps after task completion.
    samples = min(map(len, histories))
    np.testing.assert_allclose(histories[0][:samples], histories[1][:samples], atol=1e-10, rtol=0)
    commands = min(map(len, streams))
    np.testing.assert_allclose(streams[0][:commands], streams[1][:commands], atol=1e-10, rtol=0)
