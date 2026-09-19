"""Boundary-time planning regressions for composed preset tasks."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import BALL_PLATE_THEN_BLOCK_PAPER_TASK
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.subtasks import identify_pick_place_subtasks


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
