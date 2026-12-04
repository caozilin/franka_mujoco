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

    def tolerance_snapshot(self, snapshot):
        stage = None if self.context is None else (
            self.context.pregrasp if self.active_stage < 2 else self.context.postgrasp
        )
        return replace(
            snapshot, active_stage=self.active_stage,
            active_dofs=self.active_dofs.copy(),
            tolerance_target_position=(snapshot.tolerance_target_position if stage is None else stage.target_position.copy()),
            rotation_tolerance_target=(snapshot.rotation_tolerance_target if stage is None else stage.target_rotation.copy()),
            rotation_tolerance_frame=(snapshot.rotation_tolerance_frame if stage is None else stage.tolerance_frame.copy()),
        )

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
        main_x, main_z, main_pitch = self.initial["initial_main_camera_offsets"] or (-0.020, 0.008, -4.0)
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
            camera_pitch_offset_deg=0.0, main_camera_x_offset=main_x,
            main_camera_z_offset=main_z, main_camera_pitch_offset_deg=main_pitch,
            domain_seed=25, show_reachability_map=False, domain_randomization_enabled=False,
            boundary_unreachable_placement=False, workspace_boundary_distance_min=1.0,
            workspace_boundary_distance_max=1.0, creation_mode=False, layout_edit_commands=(),
        )
        assert set(values) == {field.name for field in fields(InputSnapshot)}
        self.execute = False
        return InputSnapshot(**values)


@pytest.mark.parametrize("options,initially_enabled", (
    ([], False),
    (["--workspace-boundary"], True),
))
def test_fixed_training_ui_restores_seeded_layout_when_boundary_is_off(
    monkeypatch, tmp_path, options, initially_enabled,
):
    from tasktol.data.task_sets import fixed_training_tasks

    scene, task = next(
        pair for pair in fixed_training_tasks() if pair[1].task_id == "geometry_plate_box_upright"
    )
    placements = []
    positions = []
    live_state = None
    apply_boundary = app.apply_training_workspace_boundary
    apply_layout = app.ObjectLayoutRandomizer.apply

    def observe_layout(randomizer, data, seed, **kwargs):
        nonlocal live_state
        assert kwargs["fixed_training"]
        result = apply_layout(randomizer, data, seed, **kwargs)
        manager = randomizer.scene_manager
        name, = (name for name in manager.active_body_names if name.startswith("paper_object_"))
        live_state = data, name
        return result

    def observe_boundary(model, data, manager, handles, task_name, *args, **kwargs):
        result = apply_boundary(model, data, manager, handles, task_name, *args, **kwargs)
        placement, = result["placements"]
        assert np.linalg.norm(placement["translation_xy_m"]) > 0.01
        placements.append(placement)
        return result

    class BoundaryPanel(_DisplayPanel):
        def reset_episode_tolerance(self):
            return np.zeros(3)

        def snapshot(self):
            assert self.initial["workspace_boundary_available"]
            assert self.initial["initial_workspace_boundary"] is initially_enabled
            if self.polls:
                data, name = live_state
                positions.append(data.body(name).xpos[:2].copy())
                boundary_was_enabled = initially_enabled if self.polls != 2 else not initially_enabled
                assert (self.status == "Workspace boundary active") is boundary_was_enabled
            snapshot = super().snapshot()
            if self.polls == 4:
                self.running = False
            return replace(
                snapshot, scene_name=scene.runtime_scene, preset_task_name=task.runtime_task,
                domain_seed=self.initial["initial_domain_seed"],
                boundary_unreachable_placement=(
                    initially_enabled if self.polls != 2 else not initially_enabled
                ),
            )

    monkeypatch.setattr(app, "KeyboardPanel", BoundaryPanel)
    monkeypatch.setattr(app.ObjectLayoutRandomizer, "apply", observe_layout)
    monkeypatch.setattr(app, "apply_training_workspace_boundary", observe_boundary)
    monkeypatch.setenv("TASKTOL_NOMINAL_PLAN_TABLE_ROOT", str(tmp_path))
    monkeypatch.setenv("TASKTOL_NOMINAL_CANDIDATE_WORKERS", "1")
    monkeypatch.setattr(sys, "argv", ["main.py", "--no-viewer", *options])
    args = app.parse_args(default_fixed_training=True)
    assert args.fixed_training
    app.run(args)
    assert len(placements) == (2 if initially_enabled else 1)
    assert np.linalg.norm(positions[0] - positions[1]) > 0.01
    np.testing.assert_allclose(positions[0], positions[2], atol=0.001)


def test_fixed_training_ui_runs_whiteboard_contact_recovery(monkeypatch, tmp_path):
    from tasktol.tasks.planning.presets import PresetTaskExecutor
    from tasktol.tasks.planning.wipe_whiteboard import WIPE_RETURN_PHASE

    class WhiteboardPanel(_DisplayPanel):
        def reset_episode_tolerance(self):
            self.active_stage = 0
            return np.zeros(3)

        def snapshot(self):
            return replace(super().snapshot(), domain_seed=self.initial["initial_domain_seed"])

    original = PresetTaskExecutor.trajectory_action
    events = {}
    return_actions = []

    def observe(executor, data=None):
        action = original(executor, data)
        if executor.whiteboard_feedback is not None:
            events.update(executor.whiteboard_feedback.events)
        if action is not None and action.phase == WIPE_RETURN_PHASE:
            return_actions.append(action)
        return action

    monkeypatch.setattr(app, "KeyboardPanel", WhiteboardPanel)
    monkeypatch.setattr(PresetTaskExecutor, "trajectory_action", observe)
    monkeypatch.setenv("TASKTOL_NOMINAL_PLAN_TABLE_ROOT", str(tmp_path / "table"))
    monkeypatch.setenv("TASKTOL_NOMINAL_CANDIDATE_WORKERS", "1")
    output = tmp_path / "whiteboard.json"
    monkeypatch.setattr(sys, "argv", [
        "main.py", "--scene", "Whiteboard", "--fixed-training", "--domain-seed", "6",
        "--auto-execute-preset", "--no-viewer", "--diagnostics-output", str(output),
    ])
    app.run(app.parse_args())
    assert json.loads(output.read_text())["preset_status"] == "success"
    assert events["descent_start_frame"] == events["missed_ink_frame"] + 2
    assert events["descent_stop_frame"] == events["first_erasure_frame"] + 2
    assert events["first_pass_marks_remaining"] > 0
    assert return_actions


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
    phase_streams = []
    original_solve = app.solve_stage_relative_target
    original_phase = PresetSimulationBackend.observe_manipulation_phase

    def observe_phase(backend, closed, **kwargs):
        observation = original_phase(backend, closed, **kwargs)
        phase_streams[-1].append((float(backend.data.time), closed, observation.phase.key))
        return observation

    def solve(ik, *args, **kwargs):
        budgets[-1].append(ik.settings.max_cpu_time_s)
        result = original_solve(ik, *args, **kwargs)
        # Phase protection must apply to this solve, including the very first
        # closing command, rather than taking effect one interval later.
        phase = phase_streams[-1][-1][2]
        if phase in ("grasp", "release"):
            np.testing.assert_array_equal(result[3], (False, False, False))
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
    monkeypatch.setattr(PresetSimulationBackend, "observe_manipulation_phase", observe_phase)
    monkeypatch.setattr(PresetSimulationBackend, "step_physics", physics)
    for scale in (1.0, 5.0):
        histories.append([])
        budgets.append([])
        streams.append([])
        phase_streams.append([])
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
        phases = phase_streams[-1]
        first_close = next(index for index, (_, closed, _) in enumerate(phases) if closed)
        assert phases[first_close][2] == "grasp"
        assert any(phase == "postgrasp" for _, _, phase in phases[first_close:])
    # Display refresh can leave a few extra idle steps after task completion.
    samples = min(map(len, histories))
    np.testing.assert_allclose(histories[0][:samples], histories[1][:samples], atol=1e-10, rtol=0)
    commands = min(map(len, streams))
    np.testing.assert_allclose(streams[0][:commands], streams[1][:commands], atol=1e-10, rtol=0)
    phase_count = min(map(len, phase_streams))
    assert phase_streams[0][:phase_count] == phase_streams[1][:phase_count]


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


def test_fixed_panda_ui_uses_the_loaded_camera_pose(monkeypatch):
    from tasktol.simulation.loader import load_scene_model
    from tasktol.simulation.randomization.camera import FrontCameraRandomizer

    class FixedCameraPanel(_DisplayPanel):
        def snapshot(self):
            if self.polls >= 1:
                self.running = False
            return super().snapshot()

    poses = []
    original = FrontCameraRandomizer.sample

    def sample(randomizer, seed, *args, **kwargs):
        pose = original(randomizer, seed, *args, **kwargs)
        poses.append(pose)
        return pose

    monkeypatch.setattr(app, "KeyboardPanel", FixedCameraPanel)
    monkeypatch.setattr(FrontCameraRandomizer, "sample", sample)
    monkeypatch.setattr(app.time, "sleep", lambda duration: None)
    monkeypatch.setattr(sys, "argv", [
        "main.py", "--scene", "Whiteboard", "--scene-choice", "whiteboard",
        "--fixed-training", "--no-viewer", "--duration", "1",
    ])
    app.run(app.parse_args())
    model = load_scene_model("Whiteboard", "panda", fixed_training=True)
    expected = model.camera("front_view")
    pose, = poses
    np.testing.assert_allclose(pose.position, expected.pos, atol=1e-12)
    np.testing.assert_allclose(pose.quaternion, expected.quat, atol=1e-12)


def test_ui_reports_current_actual_velocity_normalized_sigma_during_home_hold(monkeypatch):
    import mujoco
    from tasktol.simulation.loader import load_scene_model
    from tasktol.simulation.robot import find_handles

    model = load_scene_model("Whiteboard", "panda")
    handles = find_handles(model)
    scratch = mujoco.MjData(model)
    observed = []

    class SigmaPanel(_DisplayPanel):
        def snapshot(self):
            snapshot = replace(
                super().snapshot(), execute_preset_task=False,
                home_requested=self.polls == 1,
            )
            if len(observed) >= 3:
                self.running = False
            return snapshot

        def telemetry(self, q_deg, _position, _rotation, _error, diagnostics, home_hold,
                      *args, current_sigma_min=None, **kwargs):
            assert home_hold
            assert diagnostics is None
            scratch.qpos[handles.qpos_ids] = np.radians(q_deg)
            mujoco.mj_forward(model, scratch)
            jac_pos = np.zeros((3, model.nv))
            jac_rot = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, scratch, jac_pos, jac_rot, handles.ee_site_id)
            raw_jacobian = np.vstack((
                jac_pos[:, handles.dof_ids], jac_rot[:, handles.dof_ids],
            ))
            normalized = raw_jacobian * handles.spec.joint_velocity_limits[None, :] / np.array([.15]*3 + [np.pi/4]*3)[:, None]
            expected = np.linalg.svd(normalized, compute_uv=False)[-1]
            assert current_sigma_min == pytest.approx(expected, rel=1e-10, abs=1e-12)
            observed.append(current_sigma_min)

    monkeypatch.setattr(app, "KeyboardPanel", SigmaPanel)
    monkeypatch.setattr(app.time, "sleep", lambda _duration: None)
    monkeypatch.setattr(sys, "argv", [
        "main.py", "--scene", "Whiteboard", "--scene-choice", "whiteboard",
        "--no-viewer", "--duration", "1",
    ])
    app.run(app.parse_args())
    assert len(observed) == 3
    assert all(value > 0.0 for value in observed)


@pytest.mark.parametrize("layout_mode", (
    "default", "startup", "import", "creation_exit",
    "lying_startup", "lying_import", "lying_creation_exit", "lying_post", "lying_rx1_ry30",
))
def test_execute_after_replanning_uses_edited_pre_limits_not_previous_post(monkeypatch, layout_mode):
    from pathlib import Path
    from tasktol.control.task_space.types import TaskKind
    from tasktol.simulation.robot import ee_pose, find_handles
    from tasktol.tasks.planning.presets import PresetTaskExecutor
    from tasktol.tasks.planning.types import PreparedTaskPlan
    from tasktol.tolerance.context import resolve_task_tolerance_context
    from tasktol.tasks.catalog import PLACE_OBJECT_ON_PAPER_TASK
    from tasktol.teleop.ui import LayoutEditCommand
    from tests.test_ui_tolerance_edits import edit, make_editor_panel, read_editor_snapshot

    lying = layout_mode.startswith("lying_")
    check_post = layout_mode == "lying_post"
    check_coupled = layout_mode == "lying_rx1_ry30"
    layout_mode = layout_mode.removeprefix("lying_")
    if check_post or check_coupled:
        layout_mode = "import"
    scene = "Whiteboard" if layout_mode == "default" else (
        "Geometry Region - Lying Cylinder" if lying else "Geometry Region - Upright Cylinder"
    )
    choice = "whiteboard" if layout_mode == "default" else (
        "geometry_region_cylinder_lying" if lying else "geometry_region_cylinder_upright"
    )
    task = WIPE_WHITEBOARD_TASK if layout_mode == "default" else PLACE_OBJECT_ON_PAPER_TASK
    layout = Path(__file__).resolve().parents[1] / (
        "custom_layouts/Geometry_Region_-_Lying_Cylinder/layout_01.json" if lying
        else "custom_layouts/Geometry_Region_-_Upright_Cylinder/layout_01.json"
    )
    panels, preparations, starts, observed, release_coordinates = [], [], [], [], []
    original_start = PresetTaskExecutor.start
    original_solve = app.solve_stage_relative_target

    class ImmediatePreparation:
        def __init__(self):
            self.key = None

        def request(self, key, model, data, **options):
            self.key = key
            handles = find_handles(model)
            position, rotation = ee_pose(data, handles)
            executor = PresetTaskExecutor(model, handles)
            # Only nominal planning is synchronous in this test; execution
            # still goes through app.run and its canonical physics backend.
            original_start(executor, options["task"], options["scene"], data,
                           position, rotation, nominal_selection_enabled=False)
            prepared = PreparedTaskPlan(
                options["scene"], options["task"], "panda", data.qpos.copy(),
                tuple(executor.frames), {}, dict(executor.last_planning_stats),
            )
            resolved = resolve_task_tolerance_context(
                model, data, handles, options["scene"], options["task"],
                position, rotation, planned_frames=prepared.frames,
            )
            self.result = prepared, resolved
            preparations.append(prepared)

        def poll(self):
            return self.result

        def cancel(self):
            self.key = None

        def close(self):
            pass

    class EditedPanel(_DisplayPanel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.editor = make_editor_panel()
            panels.append(self)

        def sync(self):
            self.active_stage = self.editor.active_stage
            self.active_dofs = self.editor.active_dofs.copy()

        def apply_task_tolerance_context(self, context):
            first = self.context is None
            self.context = context
            self.editor.apply_task_tolerance_context(context)
            if first:
                edit(self.editor, limits=(1, 30, 0) if check_coupled else (7, 0, 13))
                edit(self.editor, stage=2, limits=(21, 22, 23), ranged=(False, True, True))
                self.editor.active_stage = 3
                self.editor._apply_active_stage()
            self.sync()

        def tolerance_snapshot(self, snapshot):
            self.sync()
            return self.editor.tolerance_snapshot(snapshot)

        def reset_tolerance_subtask(self):
            self.editor.reset_tolerance_subtask()
            self.sync()

        def set_gripper_phase(self, observation):
            self.editor.set_gripper_phase(observation)
            self.sync()

        def snapshot(self):
            snapshot = super().snapshot()
            commands = ()
            if self.polls == 1:
                if layout_mode == "import":
                    commands = (LayoutEditCommand("import", name="layout_01"),)
                elif layout_mode == "creation_exit":
                    commands = (LayoutEditCommand("enter"), LayoutEditCommand("import", name="layout_01"))
            elif self.polls == 2 and layout_mode == "creation_exit":
                commands = (LayoutEditCommand("exit"),)
            if self.polls == 2 and preparations:
                # Require a fresh plan, as when EXECUTE follows manual motion.
                preparations[-1].initial_qpos[0] += 0.001
            return read_editor_snapshot(self.editor, replace(
                snapshot, tolerance_enabled=True, execute_preset_task=self.polls == 2,
                scene_name=scene, preset_task_name=task,
                creation_mode=layout_mode == "creation_exit" and self.polls == 1,
                layout_edit_commands=commands,
            ))

    def start(executor, *args, **kwargs):
        original_start(executor, *args, **kwargs)
        if "prepared_plan" in kwargs:
            starts.append(True)

    def solve(*args, **kwargs):
        result = original_solve(*args, **kwargs)
        if starts and (not check_post or args[3].active_stage == 2):
            assert result[1].feasible
            observed.append(result)
            if check_coupled:
                rotation = args[0].kinematics.evaluate(
                    result[0], include_manipulability=False, include_link_points=False,
                ).rotation
                release_coordinates.append(np.degrees(result[4].stage_relative_coordinates(rotation)))
            if not check_coupled or len(observed) >= 25:
                panels[0].running = False
        return result

    monkeypatch.setattr(app, "BackgroundNominalPreparation", ImmediatePreparation)
    monkeypatch.setattr(app, "KeyboardPanel", EditedPanel)
    monkeypatch.setattr(app, "solve_stage_relative_target", solve)
    monkeypatch.setattr(PresetTaskExecutor, "start", start)
    monkeypatch.setattr(app.mujoco, "Renderer", lambda *args, **kwargs: SimpleNamespace(
        update_scene=lambda *args, **kwargs: None,
        render=lambda: np.zeros((2, 2, 3), dtype=np.uint8), close=lambda: None,
    ))
    monkeypatch.setattr(app, "GripperTableContactMarkers", lambda *args: None)
    monkeypatch.setattr(app.time, "sleep", lambda _duration: None)
    monkeypatch.setattr(sys, "argv", [
        "main.py", "--scene", scene, "--scene-choice", choice,
        "--no-viewer", "--duration", "20" if check_post or check_coupled else "2",
    ] + (["--custom-layout", str(layout)] if layout_mode == "startup" else []))
    app.run(app.parse_args())
    if layout_mode == "default":
        assert len(preparations) >= 2
    if check_coupled:
        assert len(observed) == 25
        assert max(abs(value[0]) for value in release_coordinates) <= 1.0001
        assert max(abs(value[1]) for value in release_coordinates) > 10.0
        return
    assert len(observed) == 1
    tasks, mask, step = observed[0][2:]
    if check_post:
        assert tasks[0].kind is TaskKind.SPECIFIC
        assert tasks[1].upper == pytest.approx(np.radians(22))
        np.testing.assert_array_equal(mask, (False, True, True))
        np.testing.assert_allclose(step.upper_limits, np.radians((21, 22, 23)))
        return
    assert tasks[0].kind is TaskKind.FLAT_RANGE
    assert tasks[0].upper == pytest.approx(np.radians(7))
    assert tasks[1].kind is TaskKind.SPECIFIC
    np.testing.assert_array_equal(mask, (True, False, False))
    np.testing.assert_allclose(step.upper_limits, np.radians((7, 0, 13)))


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


@pytest.mark.parametrize("robot_uid", ("panda", "xarm7", "ur5e"))
def test_fixed_training_ui_executes_cylinder_grasp_and_box_correction(monkeypatch, tmp_path, robot_uid):
    from main import _HANDOFF_FLAG, _WORKER_FLAG, _worker_main
    from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
    from tasktol.tasks.catalog import CYLINDER_TO_NARROW_BOX_TASK
    from tasktol.tasks.planning.presets import PresetTaskExecutor

    scene = "Cylinder to Narrow Box"
    events = {}
    layouts = {}
    original_trajectory_action = PresetTaskExecutor.trajectory_action
    original_apply = ObjectLayoutRandomizer.apply

    def observe_layout(randomizer, data, seed, **kwargs):
        layout = original_apply(randomizer, data, seed, **kwargs)
        assert kwargs["fixed_training"]
        assert randomizer.scene_manager.active_geometry_color_name == "red"
        placements = {p.names: (p.anchor_xy.copy(), p.yaw_rad) for p in layout.placements}
        if seed in layouts:
            for names, (xy, yaw) in placements.items():
                np.testing.assert_array_equal(xy, layouts[seed][names][0])
                assert yaw == layouts[seed][names][1]
        layouts[seed] = placements
        return layout

    def observe(executor, data=None):
        action = original_trajectory_action(executor, data)
        if action is not None and executor.fine_adjustment is not None:
            events[executor.perturbations.seed] = executor.fine_adjustment.events
        return action

    class FixedCylinderPanel(_DisplayPanel):
        repeated = False

        def reset_episode_tolerance(self):
            self.active_stage = 0
            return np.radians((30., 30., 30.))

        def snapshot(self):
            assert self.initial["initial_tolerance_enabled"] is False
            execute_again = robot_uid == "panda" and self.status == "success" and not self.repeated
            if execute_again:
                self.repeated = True
                self.status = "queued"
            snapshot = super().snapshot()
            return replace(
                snapshot, scene_name=scene, robot_uid=robot_uid,
                preset_task_name=CYLINDER_TO_NARROW_BOX_TASK,
                domain_seed=3 if self.repeated else self.initial["initial_domain_seed"],
                execute_preset_task=self.polls == 1 or execute_again,
            )

    monkeypatch.setattr(PresetTaskExecutor, "trajectory_action", observe)
    monkeypatch.setattr(ObjectLayoutRandomizer, "apply", observe_layout)
    monkeypatch.setattr(app, "KeyboardPanel", FixedCylinderPanel)
    monkeypatch.setattr(app.mujoco, "Renderer", lambda *args, **kwargs: SimpleNamespace(
        update_scene=lambda *args, **kwargs: None,
        render=lambda: np.zeros((2, 2, 3), dtype=np.uint8), close=lambda: None,
    ))
    monkeypatch.setattr(app.time, "sleep", lambda _: None)
    monkeypatch.setattr(app, "GripperTableContactMarkers", lambda *args: None)
    output = tmp_path / "fixed_ui.json"
    monkeypatch.setattr(sys, "argv", ["main.py"])
    assert _worker_main([
        _WORKER_FLAG, _HANDOFF_FLAG, str(tmp_path / "handoff.json"),
        "--scene", scene, "--robot", robot_uid,
        "--no-viewer", "--diagnostics-output", str(output),
    ]) == 0
    report = json.loads(output.read_text())
    assert report["preset_status"] == "success"
    assert report["seed"] == (3 if robot_uid == "panda" else 0)
    assert report["preset_episode_seed"] == report["seed"]
    assert set(events) == ({0, 3} if robot_uid == "panda" else {0})
    for observations in events.values():
        entries = [event for event in observations if event["layer"] != "block_final_descent"]
        assert [(event["phase"], event["layer"]) for event in entries] == [
            ("grasp", "far"), ("grasp", "near"), ("placement", "far"), ("placement", "near"),
        ]
        for far, near in (entries[:2], entries[2:]):
            assert near["actual_distance_to_goal_m"] < far["actual_distance_to_goal_m"]
        checks = [event for event in observations if event["layer"] == "block_final_descent"]
        assert [event["phase"] for event in checks] == ["grasp", "placement"]
        for check in checks:
            assert check["converged"]
            assert check["xy_error_m"] <= .002
            assert check["fingertip_clearance_m"] >= .020
            assert check["yaw_error_rad"] <= np.radians(2.)
        assert checks[-1]["held_block_yaw_error_rad"] <= np.radians(3.)
    if robot_uid == "panda":
        assert events[0][0]["requested_entry_offset_m"] != events[3][0]["requested_entry_offset_m"]
        assert layouts[0].keys() == layouts[3].keys()
        for names, (xy, yaw) in layouts[0].items():
            other_xy, other_yaw = layouts[3][names]
            assert np.linalg.norm(xy - other_xy) > .001
            assert yaw != other_yaw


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
