"""Boundary-time planning regressions for composed preset tasks."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import (
    BALL_PLATE_THEN_BLOCK_PAPER_TASK,
    COLOR_BLOCK_STACK_TASKS,
)
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.subtasks import identify_pick_place_subtasks
from tasktol.teleop.app import _activate_runtime_subtask_tolerance
from tasktol.teleop.ui import KeyboardPanel
from tasktol.tolerance.context import (
    ResolvedTaskTolerance,
    resolve_planned_subtask_tolerances,
)
from tasktol.tolerance.state import (
    DEFAULT_STAGE_LIMITS_DEG,
    RotationalToleranceState,
)


SCENE = "Ball + Paper Placement"


def _setup():
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)
    ObjectLayoutRandomizer(model, manager).apply(data, 0)
    return model, data, handles


def test_only_active_subtask_is_planned() -> None:
    model, data, handles = _setup()
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        BALL_PLATE_THEN_BLOCK_PAPER_TASK, SCENE, data, position, rotation,
    )

    assert [span.label for span in identify_pick_place_subtasks(executor.frames)] == [
        "Ball",
    ]
    assert executor.subtask_index == 0
    assert not any("cube" in frame.phase.casefold() for frame in executor.frames)


def test_next_subtask_uses_live_scene_and_boundary_nominal_pose() -> None:
    model, data, handles = _setup()
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        BALL_PLATE_THEN_BLOCK_PAPER_TASK, SCENE, data, position, rotation,
    )
    while not executor.needs_subtask_plan:
        assert executor.trajectory_action() is not None

    cube_body = next(
        body_id for body_id in range(model.nbody)
        if (model.body(body_id).name or "").startswith("paper_object_cube_")
        and model.body_jntnum[body_id]
    )
    cube_qpos = int(model.jnt_qposadr[int(model.body_jntadr[cube_body])])
    data.qpos[cube_qpos + 1] += 0.025
    mujoco.mj_forward(model, data)

    boundary_position = np.array((0.46, -0.03, 0.58))
    boundary_rotation = rotation.copy()
    executor.plan_next_subtask(
        data, boundary_position, boundary_rotation,
    )

    assert executor.subtask_index == 1
    assert [span.label for span in identify_pick_place_subtasks(executor.frames)] == [
        "Cube",
    ]
    first = executor.actions[0].value
    np.testing.assert_allclose(
        first[:3], executor.frames[0].position - boundary_position,
    )
    align = next(frame for frame in executor.frames if frame.phase == "Align at cube")
    assert align.position[1] > data.xpos[cube_body, 1] - 0.02


def test_color_stack_deferred_segment_uses_task_wide_tolerance_mask() -> None:
    scene = "Color Block Stack"
    model = load_scene_model(scene, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    ObjectLayoutRandomizer(model, manager).apply(data, 0)
    position, rotation = ee_pose(data, handles)
    task = COLOR_BLOCK_STACK_TASKS[0]
    executor = PresetTaskExecutor(model, handles)
    executor.start(task, scene, data, position, rotation)
    first = resolve_planned_subtask_tolerances(
        model,
        executor.frames,
        scene=scene,
        task=task,
    )[0]

    while not executor.needs_subtask_plan:
        assert executor.trajectory_action() is not None
    boundary_position = executor.frames[-1].position.copy()
    boundary_rotation = executor.frames[-1].rotation.copy()
    executor.plan_next_subtask(
        data,
        boundary_position,
        boundary_rotation,
    )

    resolved = resolve_planned_subtask_tolerances(
        model,
        executor.frames,
        scene=scene,
        task=task,
        subtask_index_offset=executor.subtask_index,
    )
    assert len(resolved) == 1
    assert resolved[0].index == 1
    assert resolved[0].label == "Purple cube"
    np.testing.assert_array_equal(
        resolved[0].pregrasp.ranged_axes,
        (0, 1, 0),
    )
    np.testing.assert_array_equal(
        resolved[0].postgrasp.ranged_axes,
        (0, 0, 0),
    )

    tolerance = RotationalToleranceState()
    tolerance.active_stage = 3
    tolerance.ranged[:] = False
    active_dofs = np.ones(6, dtype=bool)
    _activate_runtime_subtask_tolerance(
        tolerance,
        active_dofs,
        resolved[0],
        np.radians((10.0, 20.0, 30.0)),
        tolerance_enabled=True,
        stage_key=(scene, task, 1, 0),
    )
    assert tolerance.active_stage == 0
    np.testing.assert_array_equal(tolerance.ranged, (0, 1, 0))
    np.testing.assert_array_equal(active_dofs[3:], (1, 0, 1))
    np.testing.assert_allclose(
        tolerance.target,
        resolved[0].pregrasp.target_rotation,
    )
    np.testing.assert_allclose(
        tolerance.raw_tolerance_frame,
        resolved[0].pregrasp.tolerance_frame,
    )

    panel = KeyboardPanel.__new__(KeyboardPanel)
    panel._task_tolerance_context = ResolvedTaskTolerance(
        scene,
        task,
        None,
        first.pregrasp,
        first.postgrasp,
        (first,),
    )
    panel._stage_limits_deg = DEFAULT_STAGE_LIMITS_DEG.copy()
    panel.active_stage = 3
    panel._transition_source_stage = 2
    applied: list[int] = []
    panel._apply_tolerance_subtask = applied.append
    KeyboardPanel.apply_runtime_tolerance_subtask(
        panel,
        resolved[0],
        total_subtasks=2,
    )
    assert applied == [1]
    assert panel.active_stage == 0
    assert [
        subtask.label
        for subtask in panel._task_tolerance_context.subtasks
    ] == ["Red cube", "Purple cube"]
