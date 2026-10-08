"""A single episode reset restores the first PRE descriptor."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from tasktol.simulation.layouts import apply_custom_layout, load_custom_layout
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles
from tasktol.simulation.scenes import (
    GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
    SceneManager,
)
from tasktol.tasks.catalog import PLACE_OBJECT_ON_PAPER_TASK
from tasktol.teleop.app import _restore_robot_home_for_scene_reset
from tasktol.teleop.ui import KeyboardPanel
from tasktol.tolerance.context import resolve_task_tolerance_context


def test_layout_one_context_matches_fresh_home_after_one_reset() -> None:
    scene = GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE
    model = load_scene_model(scene, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    layout = load_custom_layout(
        Path(__file__).resolve().parents[1]
        / "custom_layouts/Geometry_Region_-_Upright_Cylinder/layout_01.json"
    )

    def resolve():
        position, rotation = ee_pose(data, handles)
        return resolve_task_tolerance_context(
            model, data, handles, scene, PLACE_OBJECT_ON_PAPER_TASK,
            position, rotation,
        )

    apply_custom_layout(manager, data, layout)
    _restore_robot_home_for_scene_reset(model, data, handles)
    fresh = resolve()
    # Represent a completed, released episode with a different robot pose and
    # residual motion. Restore the layout and robot once before resolving.
    data.qpos[handles.qpos_ids] += np.array((0.2, 0.1, -0.2, 0.1, 0.2, -0.1, 0.3))
    data.qvel[handles.dof_ids] = 0.4
    data.qacc_warmstart[handles.dof_ids] = 0.5
    mujoco.mj_forward(model, data)
    apply_custom_layout(manager, data, layout)
    _restore_robot_home_for_scene_reset(model, data, handles)
    restored = resolve()

    np.testing.assert_allclose(data.qvel[handles.dof_ids], 0.0)
    np.testing.assert_allclose(data.qacc_warmstart[handles.dof_ids], 0.0)
    for actual, expected in (
        (restored.pregrasp, fresh.pregrasp),
        (restored.postgrasp, fresh.postgrasp),
    ):
        np.testing.assert_allclose(actual.target_position, expected.target_position)
        np.testing.assert_allclose(actual.target_rotation, expected.target_rotation)
        np.testing.assert_allclose(actual.tolerance_frame, expected.tolerance_frame)
        np.testing.assert_array_equal(actual.ranged_axes, expected.ranged_axes)
    np.testing.assert_array_equal(restored.pregrasp.ranged_axes, (0, 1, 1))
    np.testing.assert_array_equal(restored.postgrasp.ranged_axes, (0, 0, 1))


def test_ui_reset_from_release_restores_pre_axes_and_edited_limits() -> None:
    panel = KeyboardPanel.__new__(KeyboardPanel)
    panel.active_stage = 3
    panel._transition_source_stage = 2
    panel._tolerance_subtask_index = 2
    panel.active_dofs = np.ones(6, dtype=bool)
    panel._stage_ranged = np.array((
        (0, 1, 1), (0, 0, 0), (0, 0, 1), (0, 0, 0),
    ), dtype=bool)
    panel._stage_limits_deg = np.array((
        (12, 18, 24), (30, 30, 30), (8, 10, 16), (30, 30, 30),
    ), dtype=float)
    panel._tolerance_enabled = SimpleNamespace(get=lambda: True)
    panel._toggled_dofs = []
    panel._commit_stage_editor = lambda: True
    panel._refresh_task_state = lambda: None

    limits = panel.reset_episode_tolerance()

    assert panel.active_stage == 0
    assert panel._transition_source_stage == 0
    assert panel._tolerance_subtask_index == 0
    np.testing.assert_array_equal(panel.active_dofs[3:], (1, 0, 0))
    np.testing.assert_allclose(limits, np.radians((12, 18, 24)))
    np.testing.assert_allclose(panel._stage_limits_deg[2], (8, 10, 16))
