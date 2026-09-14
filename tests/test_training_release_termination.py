"""Curated training trajectories end with their final gripper release."""

from __future__ import annotations

import mujoco
import pytest

from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.scenes import (
    BANANA_APPLE_TRAY_SCENE,
    CLOSE_CYLINDRICAL_POT_LID_SCENE,
    GEOMETRY_PLATE_BOX_UPRIGHT_SCENE,
    GEOMETRY_REGION_BOX_LYING_SCENE,
    ROUND_HANDLE_POT_PEAR_SCENE,
    SceneManager,
)
from tasktol.tasks.catalog import (
    BALL_PLATE_THEN_BLOCK_PAPER_TASK,
    APPLE_THEN_BANANA_TO_TRAY_TASK,
    BLOCK_TO_PLATE_STABLE_TASK,
    CLOSE_CYLINDRICAL_POT_LID_TASK,
    PLACE_OBJECT_ON_PAPER_TASK,
    STACK_COLORED_BLOCKS_TASK,
    COLOR_BLOCK_STACK_TASKS,
    ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK,
)
from tasktol.tasks.planning.presets import PresetTaskExecutor


@pytest.mark.parametrize(("scene", "task"), (
    (GEOMETRY_PLATE_BOX_UPRIGHT_SCENE, BLOCK_TO_PLATE_STABLE_TASK),
    (GEOMETRY_REGION_BOX_LYING_SCENE, PLACE_OBJECT_ON_PAPER_TASK),
    (BANANA_APPLE_TRAY_SCENE, APPLE_THEN_BANANA_TO_TRAY_TASK),
    ("Color Block Stack", COLOR_BLOCK_STACK_TASKS[0]),
    (
        CLOSE_CYLINDRICAL_POT_LID_SCENE,
        CLOSE_CYLINDRICAL_POT_LID_TASK,
    ),
    (ROUND_HANDLE_POT_PEAR_SCENE, ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK),
))
def test_training_pick_place_ends_at_final_release(
    scene: str,
    task: str,
) -> None:
    model = load_scene_model(scene, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    ObjectLayoutRandomizer(model, manager).apply(data, seed=0)
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(task, scene, data, position, rotation)

    transitions = [
        index
        for index in range(1, len(executor.frames))
        if executor.frames[index - 1].gripper_closed
        and not executor.frames[index].gripper_closed
    ]
    assert transitions
    final_release = executor.frames[transitions[-1]].phase
    assert executor.frames[-1].phase == final_release
    assert executor.frames[-1].gripper_closed is False


def test_long_training_tasks_have_no_completed_subtask_pause() -> None:
    forbidden_phases = {
        "Ball + Paper Placement": {"Ball placed on plate"},
        "Color Block Stack": {
            "Red cube placed",
            "Green cube placed",
            "Purple cube placed",
        },
    }
    tasks = {
        "Ball + Paper Placement": BALL_PLATE_THEN_BLOCK_PAPER_TASK,
        "Color Block Stack": COLOR_BLOCK_STACK_TASKS[0],
    }
    for scene, forbidden in forbidden_phases.items():
        model = load_scene_model(scene, "panda")
        data = mujoco.MjData(model)
        handles = find_handles(model)
        set_home(model, data, handles)
        manager = SceneManager(model, loaded_scene=scene)
        manager.activate(data, scene)
        ObjectLayoutRandomizer(model, manager).apply(data, seed=0)
        position, rotation = ee_pose(data, handles)
        executor = PresetTaskExecutor(model, handles)
        executor.start(
            tasks[scene], scene, data, position, rotation,
        )
        assert forbidden.isdisjoint(
            frame.phase for frame in executor.frames
        )
