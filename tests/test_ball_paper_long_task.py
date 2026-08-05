"""Ball-to-plate then rectangular-block-to-paper long task."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)
from tasktol.data.collector import CollectionConfig
from tasktol.data.instructions import TASK_INSTRUCTION_VARIANTS, TASK_LANGUAGE
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import BALL_PLATE_THEN_BLOCK_PAPER_TASK
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.registry import registered_tasks
from tasktol.tasks.subtasks import identify_pick_place_subtasks
from tasktol.tolerance.context import resolve_task_tolerance_context


SCENE = "Ball + Paper Placement"


def _setup(seed: int = -1):
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)
    ObjectLayoutRandomizer(model, manager).apply(data, seed)
    return model, data, handles, manager


def test_scene_contains_only_ball_plate_and_matching_rectangular_pair() -> None:
    _, _, _, manager = _setup()
    active = set(manager.active_body_names)
    assert {"teleop_ball", "teleop_plate"} <= active
    assert len(active) == 4
    paper_objects = {
        name for name in active if name.startswith("paper_object_box_")
    }
    paper_decals = {
        name for name in active if name.startswith("paper_decal_box_")
    }
    assert len(paper_objects) == len(paper_decals) == 1
    assert next(iter(paper_objects)).removeprefix("paper_object_") == (
        next(iter(paper_decals)).removeprefix("paper_decal_")
    )


def test_task_is_registered_collectable_and_instructed() -> None:
    assert PresetTaskExecutor.task_names(SCENE) == (
        BALL_PLATE_THEN_BLOCK_PAPER_TASK,
    )
    assert (SCENE, BALL_PLATE_THEN_BLOCK_PAPER_TASK) in registered_tasks()
    config = CollectionConfig(
        scene=SCENE,
        task=BALL_PLATE_THEN_BLOCK_PAPER_TASK,
    )
    assert config.task == BALL_PLATE_THEN_BLOCK_PAPER_TASK
    assert TASK_LANGUAGE[config.task].isascii()
    assert len(TASK_INSTRUCTION_VARIANTS[config.task]) >= 3


def test_plan_and_tolerance_split_into_ball_then_rectangular_block() -> None:
    model, data, handles, _ = _setup(seed=0)
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        BALL_PLATE_THEN_BLOCK_PAPER_TASK,
        SCENE,
        data,
        position,
        rotation,
    )
    spans = identify_pick_place_subtasks(executor.frames)
    assert [span.label for span in spans] == ["Ball", "Rectangular block"]

    context = resolve_task_tolerance_context(
        model,
        data,
        handles,
        SCENE,
        BALL_PLATE_THEN_BLOCK_PAPER_TASK,
        position,
        rotation,
    )
    assert [subtask.label for subtask in context.subtasks] == [
        "Ball", "Rectangular block",
    ]
    np.testing.assert_array_equal(
        context.subtasks[0].pregrasp.ranged_axes,
        (1, 1, 1),
    )
    np.testing.assert_array_equal(
        context.subtasks[0].postgrasp.ranged_axes,
        (1, 1, 1),
    )
    np.testing.assert_array_equal(
        context.subtasks[1].pregrasp.ranged_axes,
        (0, 1, 0),
    )
    np.testing.assert_array_equal(
        context.subtasks[1].postgrasp.ranged_axes,
        (0, 0, 1),
    )


def test_representative_panda_execution_completes_both_subtasks() -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=SCENE,
        task=BALL_PLATE_THEN_BLOCK_PAPER_TASK,
        robot_uid="panda",
        seed=0,
        angle_deg=0,
        maximum_frames=1500,
    ))
    assert result.success, result.as_dict()
    subgoals = result.evaluation["subgoals"]
    assert subgoals["completed_subtasks"] == [True, True]
    assert set(subgoals["subtasks"]) == {
        "ball_to_plate", "rectangular_block_to_paper",
    }
    assert result.evaluation["collision"] is None
