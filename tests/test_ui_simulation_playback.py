"""UI playback changes scheduling, never the simulated execution stream."""
from __future__ import annotations

from dataclasses import fields, replace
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
    from tasktol.counterfactual.runner import CounterfactualTrialSpec, _setup_trial
    # This test measures playback physics, not cold background scheduling.
    # Its zero-sleep panel can exhaust 10,000 polls before a worker starts.
    # Prepare the real strategy table once through the formal backend first.
    monkeypatch.setenv('TASKTOL_NOMINAL_PLAN_TABLE_ROOT', str(tmp_path / 'table'))
    _setup_trial(CounterfactualTrialSpec(scene='Whiteboard', task=WIPE_WHITEBOARD_TASK,
        seed=25, execution_mode='kinematic', angle_deg=0), kinematic_only=True)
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


def test_ui_frames_the_table_after_domain_changes(monkeypatch):
    from tasktol.simulation.loader import load_scene_model
    from tasktol.simulation.randomization.camera import (
        FrontCameraRandomizer, tabletop_corners,
    )
    from tasktol.simulation.randomization.table import TableRandomizer
    import mujoco

    class FramingPanel(_DisplayPanel):
        def snapshot(self):
            snapshot = replace(
                super().snapshot(), execute_preset_task=False,
                domain_randomization_enabled=True, domain_seed=7,
            )
            if self.polls >= 3:
                self.running = False
            return snapshot

    monkeypatch.setattr(app, "KeyboardPanel", FramingPanel)
    monkeypatch.setattr(app.time, "sleep", lambda duration: None)
    monkeypatch.setattr(sys, "argv", [
        "main.py", "--scene", "Whiteboard", "--scene-choice", "whiteboard",
        "--no-viewer", "--duration", "1",
    ])
    calls = []
    original = FrontCameraRandomizer.sample

    def sample(randomizer, seed, *args, **kwargs):
        pose = original(randomizer, seed, *args, **kwargs)
        calls.append((seed, kwargs["tabletop"].copy(), kwargs["reference_tabletop"].copy(), pose))
        return pose

    monkeypatch.setattr(FrontCameraRandomizer, "sample", sample)
    app.run(app.parse_args())
    nominal = load_scene_model("Whiteboard", "panda")
    table_id = mujoco.mj_name2id(nominal, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    expected = tabletop_corners(nominal) + TableRandomizer(nominal.body_pos[table_id]).sample(7).offset
    assert len(calls) == 1
    seed, table, reference_table, pose = calls[0]
    assert seed == 7
    np.testing.assert_allclose(table, expected, atol=1e-12)
    np.testing.assert_array_equal(reference_table, tabletop_corners(nominal))
    assert pose.tabletop_visible_fraction_after >= pose.tabletop_visible_fraction_before


def test_ui_starts_lying_cylinder_with_default_two_weight_profile(monkeypatch, tmp_path):
    """Exercise the real UI start event; stub presentation, not planning."""
    from tasktol.simulation.scenes import GEOMETRY_REGION_CYLINDER_LYING_SCENE
    from tasktol.tasks.catalog import PLACE_OBJECT_ON_PAPER_TASK
    from tasktol.tasks.planning.presets import PresetTaskExecutor

    monkeypatch.setenv("TASKTOL_NOMINAL_PLAN_TABLE_ROOT", str(tmp_path / "table"))
    started = []
    panels = []
    original_start = PresetTaskExecutor.start

    def start(executor, *args, **kwargs):
        original_start(executor, *args, **kwargs)
        if args[0] == PLACE_OBJECT_ON_PAPER_TASK:
            started.append((executor.active, executor.last_planning_stats.copy()))

    class CylinderPanel(_DisplayPanel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.pending_polls = 0
            self.pending_frames = 0
            self.poll_times = []
            panels.append(self)

        def snapshot(self):
            self.poll_times.append(app.time.monotonic())
            if self.status.startswith("Preparing nominal"):
                self.pending_polls += 1
            value = replace(super().snapshot(),
                scene_name=GEOMETRY_REGION_CYLINDER_LYING_SCENE,
                preset_task_name=PLACE_OBJECT_ON_PAPER_TASK,
                domain_randomization_enabled=True,
                sqp_loss_weights=np.array((1.0, 1.0)))
            if started:
                self.running = False
            return value

        def main_camera_frame(self, frame):
            if self.status.startswith("Preparing nominal"):
                self.pending_frames += 1

    monkeypatch.setattr(app, "KeyboardPanel", CylinderPanel)
    monkeypatch.setattr(PresetTaskExecutor, "start", start)
    monkeypatch.setattr(app.mujoco, "Renderer", lambda *args, **kwargs: SimpleNamespace(
        update_scene=lambda *args, **kwargs: None,
        render=lambda: np.zeros((2, 2, 3), dtype=np.uint8), close=lambda: None))
    monkeypatch.setattr(app, "GripperTableContactMarkers", lambda *args: None)
    monkeypatch.setattr(sys, "argv", [
        "main.py", "--scene", GEOMETRY_REGION_CYLINDER_LYING_SCENE,
        "--auto-execute-preset", "--domain-seed", "25",
        "--duration", "30"])
    app.run(app.parse_args())
    # Background preparation resolves endpoints; the UI adopts it once, with
    # repeated widget polling/rendering while the cold four-candidate job runs.
    assert len(started) == 1
    assert all(active for active, _ in started)
    tables = [stats["nominal_plan_table"] for _, stats in started]
    assert tables[0]["selected_candidate_id"] == "grasp1_place0"
    assert not tables[0]["cache_hit"]
    assert panels[0].pending_polls > 5 and panels[0].pending_frames > 5
    print("cold preparation UI polls", panels[0].pending_polls,
          "max poll gap", max(np.diff(panels[0].poll_times)))


def test_ui_can_reset_seed_and_close_while_nominal_preparation_is_pending(monkeypatch):
    from tasktol.simulation.scenes import GEOMETRY_REGION_CYLINDER_LYING_SCENE
    from tasktol.tasks.catalog import PLACE_OBJECT_ON_PAPER_TASK
    from tasktol.tasks.planning.presets import PresetTaskExecutor
    from tasktol.teleop.nominal_preparation import PreparationPending

    workers=[]

    class WaitingPreparation:
        def __init__(self):
            self.key=None
            self.seeds=[]
            self.closed=False
            workers.append(self)

        def request(self,key,*args,**kwargs):
            self.key=key
            self.seeds.append(kwargs['seed'])

        def poll(self):
            raise PreparationPending()

        def cancel(self):
            self.key=None

        def close(self):
            self.closed=True

    class ResetPanel(_DisplayPanel):
        def snapshot(self):
            value=replace(super().snapshot(),
                scene_name=GEOMETRY_REGION_CYLINDER_LYING_SCENE,
                preset_task_name=PLACE_OBJECT_ON_PAPER_TASK,
                domain_seed=25 if self.polls<3 else 26,
                domain_randomization_enabled=True,
                reset_scene_requested=self.polls==3)
            if self.polls>=5:self.running=False
            return value

        def reset_episode_tolerance(self):
            return np.radians((30.,30.,30.))

    monkeypatch.setattr(app,'BackgroundNominalPreparation',WaitingPreparation)
    monkeypatch.setattr(app,'KeyboardPanel',ResetPanel)
    monkeypatch.setattr(PresetTaskExecutor,'start',lambda *args,**kwargs:
        pytest.fail('UI called synchronous planner while preparation was pending'))
    monkeypatch.setattr(app.time,'sleep',lambda duration:None)
    monkeypatch.setattr(sys,'argv',[
        'main.py','--scene',GEOMETRY_REGION_CYLINDER_LYING_SCENE,
        '--auto-execute-preset','--no-viewer','--duration','1'])
    app.run(app.parse_args())
    assert workers[0].seeds==[25,26]
    assert workers[0].closed


def test_warm_ui_repeated_resets_never_submit_model_or_revalidate(monkeypatch, tmp_path):
    import time
    from tasktol.counterfactual.runner import CounterfactualTrialSpec, _setup_trial
    from tasktol.simulation.robot import ee_pose
    from tasktol.simulation.scenes import GEOMETRY_REGION_CYLINDER_LYING_SCENE
    from tasktol.tasks.catalog import PLACE_OBJECT_ON_PAPER_TASK
    from tasktol.tasks.planning.presets import PresetTaskExecutor
    from tasktol.teleop import nominal_preparation

    monkeypatch.setenv('TASKTOL_NOMINAL_PLAN_TABLE_ROOT', str(tmp_path))
    spec = CounterfactualTrialSpec(scene=GEOMETRY_REGION_CYLINDER_LYING_SCENE,
        task=PLACE_OBJECT_ON_PAPER_TASK, seed=25, environment_seed=25,
        environment_randomization_probability=1, nominal_plan_selection_enabled=False)
    model, data, handles, _, _, _ = _setup_trial(spec, kinematic_only=True)
    fake = SimpleNamespace(task_success=True, termination_reason='kinematic_success',
        evaluation=dict(trajectory_complete=True, optimizer_feasible=True, physics_steps=0,
            robot_table_clearance={'distribution': {'minimum_m': .02}}),
        trajectory_kinematics={'mean_joint_velocity_rad_s': .2, 'total_joint_travel_rad': 2.})
    from unittest.mock import patch
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial', return_value=fake):
        PresetTaskExecutor(model, handles).start(PLACE_OBJECT_ON_PAPER_TASK,
            GEOMETRY_REGION_CYLINDER_LYING_SCENE, data, *ee_pose(data, handles),
            episode_seed=25, domain_randomization_enabled=True)
    monkeypatch.setattr(nominal_preparation, 'ProcessPoolExecutor', lambda **kwargs:
        pytest.fail('warm UI submitted a whole model to a worker'))
    monkeypatch.setattr('tasktol.counterfactual.runner.run_counterfactual_trial',
        lambda *args, **kwargs: pytest.fail('warm UI revalidated candidates'))
    preparations, panels, adopted = [], [], []
    original_prepare = nominal_preparation._prepare
    original_start = PresetTaskExecutor.start

    def prepare(*args, **kwargs):
        started = time.perf_counter()
        result = original_prepare(*args, **kwargs)
        preparations.append(time.perf_counter() - started)
        assert kwargs['cache_only'] and result[0].planning_stats['nominal_plan_table']['cache_hit']
        return result

    def start(executor, *args, **kwargs):
        original_start(executor, *args, **kwargs)
        if kwargs.get('prepared_plan') is not None:
            adopted.append(executor.last_planning_stats)
            panels[0].running = False

    class WarmPanel(_DisplayPanel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.reset_count = 0
            self.pending_count = 0
            panels.append(self)

        def snapshot(self):
            value = super().snapshot()
            if self.status.startswith('Preparing nominal'):
                self.pending_count += 1
            reset = self.polls in (3, 5)
            self.reset_count += int(reset)
            if self.polls > 20:
                pytest.fail(f'warm preparation did not complete: {self.status}')
            return replace(value, scene_name=GEOMETRY_REGION_CYLINDER_LYING_SCENE,
                preset_task_name=PLACE_OBJECT_ON_PAPER_TASK, domain_randomization_enabled=True,
                reset_scene_requested=reset, execute_preset_task=self.polls == 7,
                sqp_loss_weights=np.array((1., 1.)))

        def reset_episode_tolerance(self):
            return np.radians((30., 30., 30.))

    monkeypatch.setattr(nominal_preparation, '_prepare', prepare)
    monkeypatch.setattr(PresetTaskExecutor, 'start', start)
    monkeypatch.setattr(app, 'KeyboardPanel', WarmPanel)
    monkeypatch.setattr(app.mujoco, 'Renderer', lambda *args, **kwargs: SimpleNamespace(
        update_scene=lambda *args, **kwargs: None,
        render=lambda: np.zeros((2, 2, 3), dtype=np.uint8), close=lambda: None))
    monkeypatch.setattr(app, 'GripperTableContactMarkers', lambda *args: None)
    monkeypatch.setattr(sys, 'argv', ['main.py', '--scene', GEOMETRY_REGION_CYLINDER_LYING_SCENE,
        '--domain-seed', '25', '--duration', '3', '--no-viewer'])
    app.run(app.parse_args())
    # Execute from a changed live pose refreshes the context on the following
    # UI tick; reset-time preparation itself completes within each request.
    assert panels[0].reset_count == 2 and panels[0].pending_count <= 1
    assert len(adopted) == 1 and len(preparations) >= 3
    print('warm UI preparation seconds', preparations)
