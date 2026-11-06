"""Fixed-order banana/apple tray training task."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.robots import get_robot_spec
from tasktol.simulation.scenes import BANANA_APPLE_TRAY_SCENE, SceneManager
from tasktol.tasks.catalog import APPLE_THEN_BANANA_TO_TRAY_TASK
from tasktol.tasks.planning.presets import PresetTaskExecutor


def test_scene_contains_banana_apple_and_randomized_tray() -> None:
    model = load_scene_model(BANANA_APPLE_TRAY_SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=BANANA_APPLE_TRAY_SCENE)
    manager.activate(data, BANANA_APPLE_TRAY_SCENE)
    randomizer = ObjectLayoutRandomizer(model, manager)
    tray_yaws = set()
    for seed in range(16):
        layout = randomizer.apply(data, seed)
        assert set(manager.active_body_names) == {
            "fruit_task_banana", "fruit_task_apple", "tray_khaki_medium",
        }
        tray_yaws.add(next(
            round(item.yaw_rad, 5)
            for item in layout.placements
            if item.names == ("tray_khaki_medium",)
        ))
    assert len(tray_yaws) == 16


def test_apple_subtask_keeps_entry_gripper_rotation() -> None:
    model = load_scene_model(BANANA_APPLE_TRAY_SCENE, "panda")
    handles = find_handles(model, get_robot_spec("panda"))
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=BANANA_APPLE_TRAY_SCENE)
    manager.activate(data, BANANA_APPLE_TRAY_SCENE)
    ObjectLayoutRandomizer(model, manager).apply(data, 0)
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        APPLE_THEN_BANANA_TO_TRAY_TASK,
        BANANA_APPLE_TRAY_SCENE,
        data,
        position,
        rotation,
    )

    # Only the apple segment exists initially. Banana references are built
    # from the live boundary pose, after finishing the apple placement.
    assert executor.subtask_index == 0
    assert executor._pending_subtask_planners
    assert not any("banana" in frame.phase for frame in executor.frames)
    apple_frames = tuple(executor.frames)
    assert apple_frames
    for frame in apple_frames:
        np.testing.assert_allclose(frame.rotation, rotation, atol=1e-12)
    while not executor.needs_subtask_plan:
        executor.trajectory_action()
    executor.plan_next_subtask(data, apple_frames[-1].position, apple_frames[-1].rotation)
    assert executor.subtask_index == 1
    assert not executor._pending_subtask_planners
    assert any(frame.phase == "Move above banana" for frame in executor.frames)


@pytest.mark.parametrize("seed", (0, 1, 3))
def test_apple_then_banana_sequence_executes_successfully(seed: int) -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=BANANA_APPLE_TRAY_SCENE,
        task=APPLE_THEN_BANANA_TO_TRAY_TASK,
        robot_uid="panda",
        seed=seed,
        angle_deg=0,
        maximum_frames=600,
    ))
    assert result.success, result.as_dict()
    assert result.evaluation["subgoals"]["completed_subtasks"] == [True, True]
    assert result.evaluation["subgoals"]["order_violation"] is False
