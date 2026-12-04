"""Manual tolerance edits survive automatic descriptor refreshes and execution."""
from dataclasses import dataclass, replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from tasktol.control.ipopt import IpoptIK
from tasktol.control.pose import TargetPose
from tasktol.control.task_space.types import TaskKind
from tasktol.geometry import rotation_matrix
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.teleop.app import _configure_ui_tolerance
from tasktol.teleop.ui import KeyboardPanel
from tasktol.tolerance.context import (
    ResolvedStageTolerance, ResolvedSubtaskTolerance, ResolvedTaskTolerance,
)
from tasktol.tolerance.release_state import RotationReleaseState
from tasktol.tolerance.runtime import solve_stage_relative_target
from tasktol.tolerance.state import DEFAULT_STAGE_LIMITS_DEG, RotationalToleranceState


class _Value:
    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def make_editor_panel():
    """Use real editor/state methods, replacing only display widgets."""
    panel = KeyboardPanel.__new__(KeyboardPanel)
    panel.root = SimpleNamespace(focus_force=lambda: None)
    panel._task_tolerance_context = None
    panel._manual_stage_settings = {}
    panel._tolerance_subtask_index = 0
    panel._tolerance_subtask_count = 1
    panel._tolerance_subtask_label = "Subtask 1"
    panel._editing_stage_index = panel.active_stage = 0
    panel._transition_source_stage = 0
    panel._stage_limits_deg = DEFAULT_STAGE_LIMITS_DEG.copy()
    panel._stage_ranged = np.zeros((4, 3), dtype=bool)
    panel._stage_target_rotvec_deg = np.zeros((4, 3))
    panel._stage_frame_rotvec_deg = np.zeros((4, 3))
    panel._stage_target_position_m = np.zeros((4, 3))
    panel.active_dofs = np.ones(6, dtype=bool)
    panel._toggled_dofs = []
    panel._execute_preset_task = False
    panel._execute_preset_seed = None
    panel._domain_seed_value = 0
    panel._domain_seed = _Value("0")
    panel._domain_seed_entry = SimpleNamespace(configure=lambda **_: None, focus_set=lambda: None)
    panel._tolerance_enabled = _Value(True)
    panel._creation_mode = _Value(False)
    panel._preset_task_name = _Value("task")
    panel._preset_task_status = _Value()
    panel._stage_editor_name = _Value(panel.STAGE_NAMES[0])
    for kind in ("target", "frame", "limit"):
        setattr(panel, f"_stage_{kind}_vars", [_Value() for _ in range(3)])
        setattr(panel, f"_stage_{kind}_entries", [
            SimpleNamespace(configure=lambda **_kwargs: None) for _ in range(3)
        ])
    panel._stage_ranged_vars = [_Value(False) for _ in range(3)]
    panel._refresh_task_state = lambda: None
    panel._load_stage_editor()
    return panel


def context(*, task="task", angle=0.0):
    pre = ResolvedStageTolerance(
        np.zeros(3), rotation_matrix(np.array((angle, 0.0, 0.0))),
        np.eye(3), np.array((False, True, False)),
    )
    post = replace(pre, ranged_axes=np.array((False, False, True)))
    return ResolvedTaskTolerance("scene", task, None, pre, post)


def edit(panel, *, stage=0, limits=(7.0, 0.0, 13.0), ranged=(True, True, False)):
    panel._commit_stage_editor()
    panel._editing_stage_index = stage
    panel._load_stage_editor()
    for variable, value in zip(panel._stage_limit_vars, limits, strict=True):
        variable.set(str(value))
    for variable, value in zip(panel._stage_ranged_vars, ranged, strict=True):
        variable.set(value)
    panel._on_stage_config_changed()


def read_editor_snapshot(panel, snapshot):
    """Feed non-tolerance inputs to the real snapshot method, without Tk windows."""
    from tasktol.data.task_sets import tasks_for_scene_choice
    from tasktol.simulation.robots import get_robot_spec

    panel.root.update_idletasks = panel.root.update = lambda: None
    panel._objective_weights = snapshot.objective_weights.copy()
    panel._sqp_loss_weights = snapshot.sqp_loss_weights.copy()
    panel._weight_vars = [_Value(str(value)) for value in snapshot.objective_weights]
    panel._sqp_loss_weight_vars = [_Value(str(value)) for value in snapshot.sqp_loss_weights]
    for name, field in (
        ("_domain_seed", "domain_seed"), ("_teleop_speed_scale", "teleop_speed_scale"),
        ("_workspace_boundary_distance_min", "workspace_boundary_distance_min"),
        ("_workspace_boundary_distance_max", "workspace_boundary_distance_max"),
    ):
        setattr(panel, name, _Value(str(getattr(snapshot, field))))
    for name, field in (
        ("_loss_profile", "loss_profile"), ("_scene_name", "scene_name"),
        ("_scene_group", "scene_group"), ("_scene_choice", "scene_choice"),
        ("_creation_mode", "creation_mode"), ("_tolerance_enabled", "tolerance_enabled"),
        ("_tolerance_frame_mode", "tolerance_frame_mode"),
        ("_show_reachability_map", "show_reachability_map"),
        ("_domain_randomization_enabled", "domain_randomization_enabled"),
        ("_boundary_unreachable_placement", "boundary_unreachable_placement"),
    ):
        setattr(panel, name, _Value(getattr(snapshot, field)))
    panel._robot_label = _Value(get_robot_spec(snapshot.robot_uid).label)
    tasks = tasks_for_scene_choice(snapshot.scene_group, snapshot.scene_choice)
    panel._preset_task_name.set(next(
        task.task_id for task in tasks if task.runtime_task == snapshot.preset_task_name
    ))
    for name in ("_domain_seed_entry", "_teleop_speed_entry", "_workspace_boundary_min_entry", "_workspace_boundary_max_entry"):
        setattr(panel, name, SimpleNamespace(configure=lambda **_kwargs: None))
    for name, field in (
        ("_pressed", "pressed"), ("closed", "gripper_closed"), ("home_requested", "home_requested"),
        ("_reset_scene_requested", "reset_scene_requested"), ("_toggle_evaluation", "toggle_evaluation"),
        ("_toggle_trajectory", "toggle_trajectory"), ("_play_trajectory", "play_trajectory"),
        ("_execute_preset_task", "execute_preset_task"), ("_layout_edit_commands", "layout_edit_commands"),
        ("_capture_tolerance_target_stage", "capture_tolerance_target_stage"),
        ("_capture_tolerance_frame_stage", "capture_tolerance_frame_stage"),
    ):
        setattr(panel, name, getattr(snapshot, field))
    for name in (
        "rotation_in_base", "camera_x_offset", "camera_z_offset", "camera_pitch_offset_deg",
        "main_camera_x_offset", "main_camera_z_offset", "main_camera_pitch_offset_deg",
    ):
        setattr(panel, name, getattr(snapshot, name))
    return panel.snapshot()


@dataclass
class ToleranceSnapshot:
    active_stage: int = 0
    active_dofs: object = None
    tolerance_target_position: object = None
    rotation_tolerance_target: object = None
    rotation_tolerance_frame: object = None
    rotation_tolerance_rad: object = None
    tolerance_enabled: bool = True
    execute_preset_task: bool = True


def test_execute_and_replanning_keep_edited_masks_limits_and_frames():
    panel = make_editor_panel()
    panel.apply_task_tolerance_context(context())
    edit(panel)
    panel._stage_target_vars[0].set("12")
    panel._stage_frame_vars[2].set("25")
    assert panel._commit_stage_editor()
    edit(panel, stage=2, limits=(3, 5, 9), ranged=(False, True, True))
    panel._request_preset_task()
    assert panel._execute_preset_task
    panel.apply_task_tolerance_context(context(angle=0.3))
    panel.active_stage = 3
    panel.reset_tolerance_subtask()
    assert panel.active_stage == 0
    np.testing.assert_array_equal(panel._stage_ranged[0], (True, True, False))
    np.testing.assert_allclose(panel._stage_limits_deg[0], (7, 0, 13))
    np.testing.assert_allclose(panel._stage_limits_deg[2], (3, 5, 9))
    np.testing.assert_allclose(panel._stage_target_rotvec_deg[0], (12, 0, 0))
    np.testing.assert_allclose(panel._stage_frame_rotvec_deg[0], (0, 0, 25))
    snapshot = panel.tolerance_snapshot(ToleranceSnapshot(active_stage=3))
    assert snapshot.execute_preset_task  # Refreshing state must not consume EXECUTE.
    np.testing.assert_allclose(snapshot.rotation_tolerance_rad, np.radians((7, 0, 13)))
    np.testing.assert_array_equal(snapshot.active_dofs[3:], (False, True, True))


def test_edits_before_first_plan_is_ready_are_preserved():
    panel = make_editor_panel()
    edit(panel)
    panel.apply_task_tolerance_context(context())
    np.testing.assert_array_equal(panel._stage_ranged[0], (True, True, False))
    np.testing.assert_allclose(panel._stage_limits_deg[0], (7, 0, 13))


def test_changing_zero_to_positive_limit_reenables_the_selected_ranged_axis():
    panel = make_editor_panel()
    panel.apply_task_tolerance_context(context())
    edit(panel)
    assert panel.active_dofs[4]
    panel._stage_limit_vars[1].set("4")
    panel._on_stage_limit_commit()
    assert not panel.active_dofs[4]
    assert panel._stage_limits_deg[0, 1] == 4.0


def test_set_ee_capture_survives_nominal_replanning():
    panel = make_editor_panel()
    panel.apply_task_tolerance_context(context())
    rotation = rotation_matrix(np.array((0.0, 0.2, 0.0)))
    panel.set_stage_target(0, rotation, position=np.array((0.4, 0.1, 0.5)))
    panel.set_stage_tolerance_frame(0, rotation)
    panel.apply_task_tolerance_context(context(angle=0.4))
    np.testing.assert_allclose(panel._stage_target_rotvec_deg[0], np.degrees((0, 0.2, 0)))
    np.testing.assert_allclose(panel._stage_frame_rotvec_deg[0], np.degrees((0, 0.2, 0)))
    np.testing.assert_allclose(panel._stage_target_position_m[0], (0.4, 0.1, 0.5))


def test_automatic_refresh_updates_unedited_targets_and_does_not_leak_task_edits():
    panel = make_editor_panel()
    panel.apply_task_tolerance_context(context(angle=0.123456))
    panel._commit_stage_editor()  # Rounded display is not a manual target edit.
    panel.apply_task_tolerance_context(context(angle=0.234567))
    np.testing.assert_allclose(panel._stage_target_rotvec_deg[0, 0], np.degrees(0.234567))
    edit(panel)
    panel.apply_task_tolerance_context(context(task="other"))
    np.testing.assert_array_equal(panel._stage_ranged[0], (False, True, False))
    panel.apply_task_tolerance_context(context())
    np.testing.assert_array_equal(panel._stage_ranged[0], (True, True, False))


def test_deferred_subtask_uses_its_own_mask_then_restart_restores_manual_pre():
    panel = make_editor_panel()
    original = context()
    panel.apply_task_tolerance_context(original)
    edit(panel)
    second = ResolvedSubtaskTolerance(
        1, "second", replace(original.pregrasp, ranged_axes=np.array((False, False, True))),
        original.postgrasp,
    )
    # Deferred planning extends a task which initially knew only its first subtask.
    first = original.subtask(0)
    panel._task_tolerance_context = replace(original, subtasks=(first,))
    panel.apply_runtime_tolerance_subtask(second, total_subtasks=2)
    np.testing.assert_array_equal(panel._stage_ranged[0], (False, False, True))
    panel.reset_tolerance_subtask()
    np.testing.assert_array_equal(panel._stage_ranged[0], (True, True, False))


@pytest.mark.parametrize("value", ("-1", "181", "nan", ""))
def test_execute_rejects_invalid_limit_instead_of_silently_using_old_value(value):
    panel = make_editor_panel()
    panel._stage_limit_vars[0].set(value)
    panel._request_preset_task()
    assert not panel._execute_preset_task
    assert "Invalid tolerance" in panel._preset_task_status.get()


def test_execute_rejects_invalid_seed_and_latches_the_valid_click():
    panel = make_editor_panel()
    panel._domain_seed.set("3")
    panel._request_preset_task()
    assert panel._execute_preset_task
    assert panel._execute_preset_seed == 3
    panel._domain_seed.set("11")
    panel._commit_seed()
    assert panel._domain_seed_value == 11
    assert panel._execute_preset_seed == 3
    panel._domain_seed.set("bad")
    panel._request_preset_task()
    assert not panel._execute_preset_task
    assert panel._execute_preset_seed is None


def test_edited_bounds_reach_the_shared_optimizer_and_zero_becomes_specific():
    panel = make_editor_panel()
    panel.apply_task_tolerance_context(context())
    edit(panel)
    snapshot = panel.tolerance_snapshot(ToleranceSnapshot())
    tolerance = RotationalToleranceState()
    _configure_ui_tolerance(tolerance, snapshot, ("scene", "task", 0))
    tolerance.update_tolerance_limits(
        tolerance.raw_negative_limits, tolerance.raw_positive_limits,
        stage_key=("scene", "task", 0, 0),
    )
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = IpoptIK(model, handles)
    release = RotationReleaseState(rotation_for_joint=lambda q: controller.kinematics.evaluate(q).rotation)
    release.begin_stage(("scene", "task", 0, 0), optimized_rotation=rotation, nominal_rotation=rotation)
    _, diagnostics, tasks, mask, step = solve_stage_relative_target(
        controller, data, TargetPose(position, rotation), tolerance, release, snapshot.active_dofs,
    )
    assert diagnostics.feasible
    assert tasks[0].kind is TaskKind.FLAT_RANGE
    assert tasks[0].upper == pytest.approx(np.radians(7.0))
    assert tasks[1].kind is TaskKind.SPECIFIC
    np.testing.assert_array_equal(mask, (True, False, False))
    np.testing.assert_allclose(step.lower_limits, -np.radians((7, 0, 13)))
    np.testing.assert_allclose(step.upper_limits, np.radians((7, 0, 13)))
