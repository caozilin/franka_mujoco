from __future__ import annotations

import pytest

from tasktol.data.task_sets import (
    TRAINING_DATASET_SCENES,
    TRAINING_TASK_GROUP,
    CONTEXTUAL_SUBCATEGORY,
    GEOMETRIC_BASIS_SUBCATEGORY,
    MULTI_SUBTASK_SUBCATEGORY,
    TOLERANCE_DISCRIMINATION_DATASET_SCENES,
    TOLERANCE_DISCRIMINATION_GROUP,
    UNSEEN_DATASET_SCENES,
    UNSEEN_OBJECT_GROUP,
    runtime_scene_from_choice,
    resolve_training_task,
    scene_choices_for_group,
    scene_groups,
    seeded_task_selection,
    task_instruction_record,
    training_tasks,
    training_tasks_for_subcategory,
    tolerance_discrimination_tasks,
    unseen_object_tasks,
    weighted_training_plan,
)
from tasktol.simulation.scenes import ADJUST_CYLINDRICAL_BOTTLE_SCENE
from tasktol.simulation.scenes import (
    GEOMETRY_PLATE_BOX_UPRIGHT_SCENE,
    GEOMETRY_TRAINING_SCENES,
    INDEPENDENT_POT_LID_SCENES,
    TOLERANCE_DISCRIMINATION_BOX_LYING_SCENE,
    SceneManager,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.registry import create_task_evaluator
from tasktol.tolerance.annotations import static_stage_rotation_masks
import mujoco


def test_training_catalog_has_requested_tasks_and_weights() -> None:
    registrations = training_tasks()
    assert len(TRAINING_DATASET_SCENES) == 20
    assert len(registrations) == 24
    assert sum(count for _, _, count in weighted_training_plan()) == 31

    geometry = [
        task for _, task in training_tasks_for_subcategory(
            GEOMETRIC_BASIS_SUBCATEGORY,
        )
    ]
    assert len(geometry) == 15
    assert all(task.weight == 1 for task in geometry)
    assert sum("ball" in task.task_id for task in geometry) == 1
    assert len(training_tasks_for_subcategory(CONTEXTUAL_SUBCATEGORY)) == 6
    assert len(training_tasks_for_subcategory(MULTI_SUBTASK_SUBCATEGORY)) == 3

    weights = {task.task_id: task.weight for _, task in registrations}
    assert weights["press_button"] == 2
    assert weights["adjust_cylindrical_bottle"] == 4
    assert weights["adjust_rectangular_bottle"] == 2
    assert weights["rotate_knob"] == 3
    assert "ball_plate_then_block_paper" not in weights
    assert "banana_plate_then_pear_bowl" not in weights
    assert sum(task_id.startswith("stack_") for task_id in weights) == 1
    assert "press_power_strip" not in weights
    assert "open_cylindrical_pot_lid" not in weights
    assert "open_handle_pot_lid" not in weights
    assert "banana_then_strawberry_to_tray" not in weights
    assert "apple_then_banana_to_tray" in weights
    assert "round_handle_pot_pear_sequence" in weights

    button_scene, button_task = resolve_training_task(
        "button", "press_button",
    )
    assert button_scene.runtime_scene == "Press Button"
    assert button_task.runtime_task == "Press the button"
    assert button_task.instructions == ("Press the button.",)
    assert button_task.variants.object_names == (
        "press_button_yellow_red",
        "press_button_white_red",
        "press_button_white_green",
    )


def test_scene_and_task_registry_has_one_ascii_naming_system() -> None:
    assert scene_groups() == (
        "existing_scenes", "training_tasks", "容差判别",
        "unseen_objects",
    )
    for scene in (
        *TRAINING_DATASET_SCENES,
        *TOLERANCE_DISCRIMINATION_DATASET_SCENES,
        *UNSEEN_DATASET_SCENES,
    ):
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
    assert first["color"] in {
        "red", "yellow", "purple", "green", "blue", "orange",
    }
    assert first["orientation"] == "upright"
    record = task_instruction_record(task, seed=1234, episode_index=7)
    assert record["selection"] == first
    assert record["task_id"] == task.task_id
    assert record["runtime_task_id"] == task.runtime_task


def test_two_level_scene_choices_use_canonical_english_ids() -> None:
    training_choices = scene_choices_for_group(TRAINING_TASK_GROUP)
    assert "geometry_plate_box_upright" in training_choices
    assert "banana_apple_to_tray" in training_choices
    assert runtime_scene_from_choice(
        TRAINING_TASK_GROUP, "geometry_plate_box_upright",
    ) == GEOMETRY_PLATE_BOX_UPRIGHT_SCENE

    unseen_choices = scene_choices_for_group(UNSEEN_OBJECT_GROUP)
    assert len(unseen_choices) == len(UNSEEN_DATASET_SCENES)
    assert len(UNSEEN_DATASET_SCENES) == 6
    assert len(unseen_object_tasks()) == 9
    assert all(scene.tasks for scene in UNSEEN_DATASET_SCENES)

    assert scene_choices_for_group(TOLERANCE_DISCRIMINATION_GROUP) == (
        "lying_box_plate_or_region",
    )
    assert runtime_scene_from_choice(
        TOLERANCE_DISCRIMINATION_GROUP,
        "lying_box_plate_or_region",
    ) == TOLERANCE_DISCRIMINATION_BOX_LYING_SCENE


def test_tolerance_discrimination_pair_shares_scene_and_variant_seed() -> None:
    registrations = tolerance_discrimination_tasks()
    assert len(registrations) == 2
    assert {task.task_id for _, task in registrations} == {
        "lying_box_to_plate",
        "lying_box_to_white_region",
    }
    assert {
        scene.runtime_scene for scene, _ in registrations
    } == {TOLERANCE_DISCRIMINATION_BOX_LYING_SCENE}
    first = seeded_task_selection(registrations[0][1], 1234)
    second = seeded_task_selection(registrations[1][1], 1234)
    assert first == second
    assert first["orientation"] == "lying"

    task_masks = {
        task.task_id: static_stage_rotation_masks(
            scene.runtime_scene, task.runtime_task,
        )
        for scene, task in registrations
    }
    assert task_masks["lying_box_to_plate"] == (
        (0, 1, 0), (1, 1, 1),
    )
    assert task_masks["lying_box_to_white_region"] == (
        (0, 1, 0), (0, 0, 0),
    )


def test_tolerance_discrimination_scene_has_two_working_tasks() -> None:
    scene_name = TOLERANCE_DISCRIMINATION_BOX_LYING_SCENE
    model = load_scene_model(scene_name)
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene_name)
    manager.select_seeded_variant(7)
    manager.activate(data, scene_name)
    active = manager.active_body_names
    assert len(active) == 3
    assert sum(name.startswith("paper_object_box_") for name in active) == 1
    assert sum(name.startswith("paper_decal_box_") for name in active) == 1
    assert active.count("tray_khaki_medium") == 1

    task_names = PresetTaskExecutor.task_names(scene_name)
    assert len(task_names) == 2
    position, rotation = ee_pose(data, handles)
    for task_name in task_names:
        executor = PresetTaskExecutor(model, handles)
        executor.start(
            task_name, scene_name, data, position, rotation,
        )
        assert executor.frames
        assert create_task_evaluator(
            scene_name, task_name, model, data,
        ) is not None


def test_unseen_object_series_has_requested_scene_contracts() -> None:
    by_id = {task.task_id: (scene, task) for scene, task in unseen_object_tasks()}
    assert set(by_id) == {
        "unseen_apple_to_plate",
        "unseen_apple_to_bowl",
        "unseen_lemon_to_plate",
        "unseen_lemon_to_bowl",
        "unseen_sports_ball_to_plate",
        "unseen_upright_box_to_plate",
        "unseen_upright_box_to_region",
        "unseen_press_button",
        "unseen_press_four_slot_power_strip",
    }
    fruit_scene = by_id["unseen_apple_to_plate"][0]
    assert fruit_scene.object_names == (
        "fruit_apple", "fruit_lemon", "ycb_plate_white", "ycb_bowl_white",
    )
    assert by_id["unseen_sports_ball_to_plate"][1].variants.object_names == (
        "ycb_baseball", "ycb_tennis_ball", "ycb_golf_ball",
    )
    assert by_id[
        "unseen_press_four_slot_power_strip"
    ][1].variants.object_names == ("power_strip_5225",)


def test_each_unseen_scene_compiles_and_has_a_working_evaluator() -> None:
    for scene, task in unseen_object_tasks():
        model = load_scene_model(scene.runtime_scene)
        data = mujoco.MjData(model)
        manager = SceneManager(model, loaded_scene=scene.runtime_scene)
        manager.select_seeded_variant(7)
        manager.activate(data, scene.runtime_scene)
        assert create_task_evaluator(
            scene.runtime_scene, task.runtime_task, model, data,
        ) is not None

    ball_scene, ball_task = next(
        (scene, task) for scene, task in unseen_object_tasks()
        if task.task_id == "unseen_sports_ball_to_plate"
    )
    model = load_scene_model(ball_scene.runtime_scene)
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=ball_scene.runtime_scene)
    selected = set()
    for seed in range(24):
        manager.select_seeded_variant(seed)
        manager.activate(data, ball_scene.runtime_scene)
        active_balls = tuple(
            name for name in manager.active_body_names
            if name in ball_task.variants.object_names
        )
        assert len(active_balls) == 1
        assert manager.active_body_names.count("ycb_plate_white") == 1
        selected.update(active_balls)
    assert selected == set(ball_task.variants.object_names)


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
                assert sum(name == "tray_khaki_medium" for name in active) == 1
            else:
                assert sum(name.startswith("paper_decal_") for name in active) == 1


def test_each_geometric_basis_task_has_a_working_planner_and_evaluator() -> None:
    for scene, task in training_tasks_for_subcategory(
        GEOMETRIC_BASIS_SUBCATEGORY,
    ):
        scene_name = scene.runtime_scene
        model = load_scene_model(scene_name)
        data = mujoco.MjData(model)
        handles = find_handles(model)
        set_home(model, data, handles)
        manager = SceneManager(model, loaded_scene=scene_name)
        manager.select_seeded_variant(7)
        manager.activate(data, scene_name)
        task_name = task.runtime_task
        assert task_name in PresetTaskExecutor.task_names(scene_name)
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
