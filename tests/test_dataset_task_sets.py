from __future__ import annotations

import pytest

from tasktol.data.task_sets import (
    TRAINING_DATASET_SCENES,
    TRAINING_TASK_GROUP,
    UNSEEN_DATASET_SCENES,
    UNSEEN_OBJECT_GROUP,
    runtime_scene_from_choice,
    resolve_training_task,
    scene_choices_for_group,
    scene_groups,
    seeded_task_selection,
    task_instruction_record,
    training_tasks,
    weighted_training_plan,
)
from tasktol.simulation.scenes import ADJUST_CYLINDRICAL_BOTTLE_SCENE
from tasktol.simulation.scenes import (
    GEOMETRY_PLATE_BOX_UPRIGHT_SCENE,
    GEOMETRY_TRAINING_SCENES,
    INDEPENDENT_POT_LID_SCENES,
    SceneManager,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.registry import create_task_evaluator
import mujoco


def test_training_catalog_has_requested_tasks_and_weights() -> None:
    registrations = training_tasks()
    assert len(TRAINING_DATASET_SCENES) == 23
    assert len(registrations) == 28
    assert sum(count for _, _, count in weighted_training_plan()) == 36

    geometry = [
        task for _, task in registrations
        if task.task_id.startswith("geometry_")
    ]
    assert len(geometry) == 11
    assert all(task.weight == 1 for task in geometry)
    assert sum("ball" in task.task_id for task in geometry) == 1

    weights = {task.task_id: task.weight for _, task in registrations}
    assert weights["click_bell"] == 2
    assert weights["press_power_strip"] == 2
    assert weights["adjust_cylindrical_bottle"] == 4
    assert weights["adjust_rectangular_bottle"] == 2
    assert weights["rotate_knob"] == 3
    assert weights["ball_plate_then_block_paper"] == 1
    assert weights["banana_plate_then_pear_bowl"] == 1
    assert weights["stack_colored_blocks"] == 1


def test_scene_and_task_registry_has_one_ascii_naming_system() -> None:
    assert scene_groups() == (
        "existing_scenes", "training_tasks", "unseen_objects",
    )
    for scene in (*TRAINING_DATASET_SCENES, *UNSEEN_DATASET_SCENES):
        assert scene.scene_id.isascii()
        assert scene.runtime_scene.isascii()
        assert not hasattr(scene, "label")
        for task in scene.tasks:
            assert task.task_id.isascii()
            assert task.runtime_task.isascii()
            assert not hasattr(task, "label")


def test_training_task_resolution_only_accepts_canonical_registry_ids() -> None:
    scene, task = resolve_training_task(
        "adjust_cylindrical_bottle", "adjust_cylindrical_bottle",
    )
    assert scene.runtime_scene == ADJUST_CYLINDRICAL_BOTTLE_SCENE
    assert task.runtime_task == "Stand up the fallen bottle"

    with pytest.raises(ValueError, match="training scene ID"):
        resolve_training_task("Adjust Bottle", "Stand up the fallen bottle")
    with pytest.raises(ValueError, match="training task ID"):
        resolve_training_task(
            "adjust_cylindrical_bottle", "Stand up the fallen bottle",
        )


def test_seeded_variant_and_instruction_record_are_reproducible() -> None:
    task = next(
        task for _, task in training_tasks()
        if task.task_id == "geometry_plate_box_upright"
    )
    first = seeded_task_selection(task, 1234)
    assert first == seeded_task_selection(task, 1234)
    assert first["size"] in {"small", "medium", "large"}
    assert first["color"] in {"red", "green", "blue"}
    assert first["orientation"] == "upright"
    record = task_instruction_record(task, seed=1234, episode_index=7)
    assert record["selection"] == first
    assert record["task_id"] == task.task_id
    assert record["runtime_task_id"] == task.runtime_task


def test_two_level_scene_choices_use_canonical_english_ids() -> None:
    training_choices = scene_choices_for_group(TRAINING_TASK_GROUP)
    assert "geometry_plate_box_upright" in training_choices
    assert "fruit_receptacles" in training_choices
    assert runtime_scene_from_choice(
        TRAINING_TASK_GROUP, "geometry_plate_box_upright",
    ) == GEOMETRY_PLATE_BOX_UPRIGHT_SCENE

    unseen_choices = scene_choices_for_group(UNSEEN_OBJECT_GROUP)
    assert len(unseen_choices) == len(UNSEEN_DATASET_SCENES)
    assert all(not scene.tasks for scene in UNSEEN_DATASET_SCENES)


def test_each_geometry_scene_activates_only_one_object_and_one_target() -> None:
    for scene_name in GEOMETRY_TRAINING_SCENES:
        model = load_scene_model(scene_name)
        data = mujoco.MjData(model)
        manager = SceneManager(model, loaded_scene=scene_name)
        for seed in (-1, 7, 19):
            manager.select_seeded_variant(seed)
            manager.activate(data, scene_name)
            active = manager.active_body_names
            assert len(active) == 2, (scene_name, seed, active)
            assert sum(name.startswith("paper_object_") for name in active) == 1
            if "Plate" in scene_name:
                assert sum(name == "teleop_plate" for name in active) == 1
            else:
                assert sum(name.startswith("paper_decal_") for name in active) == 1


def test_each_geometry_scene_has_one_working_planner_and_evaluator() -> None:
    for scene_name in GEOMETRY_TRAINING_SCENES:
        model = load_scene_model(scene_name)
        data = mujoco.MjData(model)
        handles = find_handles(model)
        set_home(model, data, handles)
        manager = SceneManager(model, loaded_scene=scene_name)
        manager.select_seeded_variant(7)
        manager.activate(data, scene_name)
        task_names = PresetTaskExecutor.task_names(scene_name)
        assert len(task_names) == 1
        task_name = task_names[0]
        position, rotation = ee_pose(data, handles)
        executor = PresetTaskExecutor(model, handles)
        executor.start(task_name, scene_name, data, position, rotation)
        assert executor.frames
        assert create_task_evaluator(
            scene_name, task_name, model, data,
        ) is not None


def test_each_pot_lid_task_has_an_independent_two_body_scene() -> None:
    for scene_name in INDEPENDENT_POT_LID_SCENES:
        model = load_scene_model(scene_name)
        data = mujoco.MjData(model)
        manager = SceneManager(model, loaded_scene=scene_name)
        task_names = PresetTaskExecutor.task_names(scene_name)
        assert len(task_names) == 1
        manager.activate(data, scene_name)
        active = manager.active_body_names
        assert len(active) == 2
        assert sum("lid" in name for name in active) == 1
