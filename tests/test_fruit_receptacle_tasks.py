"""Three-fruit placement scene with independently colored plate and bowl."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)
from tasktol.data.collector import CollectionConfig
from tasktol.data.instructions import (
    TASK_INSTRUCTION_VARIANTS,
    TASK_LANGUAGE,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import (
    ObjectLayoutRandomizer,
    polygon_distance,
)
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import (
    BANANA_PLATE_THEN_PEAR_BOWL_TASK,
    BANANA_TO_PLATE_TASK,
    FRUIT_RECEPTACLE_TASKS,
)
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.registry import registered_tasks


SCENE = "Fruit Receptacles"
FRUITS = {
    "fruit_task_banana",
    "fruit_task_strawberry",
    "fruit_task_pear",
}


def test_scene_has_three_fruits_two_receptacles_and_four_color_pairs() -> None:
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)
    randomizer = ObjectLayoutRandomizer(model, manager)
    color_pairs: set[tuple[str, str]] = set()
    seeded_poses: dict[str, set[tuple[float, ...]]] = {
        name: set() for name in FRUITS
    }
    for seed in range(32):
        layout = randomizer.apply(data, seed)
        active = set(manager.active_body_names)
        assert FRUITS <= active
        plates = sorted(
            name for name in active if name.startswith("fruit_task_plate_")
        )
        bowls = sorted(
            name for name in active if name.startswith("fruit_task_bowl_")
        )
        assert len(active) == 5
        assert len(plates) == len(bowls) == 1
        color_pairs.add((
            plates[0].rsplit("_", 1)[1],
            bowls[0].rsplit("_", 1)[1],
        ))
        for name in (*plates, *bowls):
            assert model.body_jntnum[model.body(name).id] == 0
        assert {placement.names[0] for placement in layout.placements} == FRUITS
        for placement in layout.placements:
            body = model.body(placement.names[0])
            pose = tuple(np.round(np.concatenate((
                data.xpos[body.id, :2],
                data.xquat[body.id],
            )), 8))
            seeded_poses[placement.names[0]].add(pose)
        for first_index, first in enumerate(layout.placements):
            for second in layout.placements[first_index + 1:]:
                assert polygon_distance(
                    first.footprint,
                    second.footprint,
                ) >= layout.minimum_clearance_m - 1e-9
    assert color_pairs == {
        ("white", "white"),
        ("white", "red"),
        ("red", "white"),
        ("red", "red"),
    }
    assert all(len(poses) == 32 for poses in seeded_poses.values())


def test_pear_starts_on_its_side_with_refined_fruit_colliders() -> None:
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)

    pear = model.body("fruit_task_pear")
    pear_rotation = data.xmat[pear.id].reshape(3, 3)
    assert abs(float(pear_rotation[2, 2])) < 1e-6

    expected_minimums = {
        "fruit_task_banana": 11,
        "fruit_task_strawberry": 4,
        "fruit_task_pear": 6,
    }
    for body_name, minimum in expected_minimums.items():
        body_id = model.body(body_name).id
        collision_ids = np.flatnonzero(
            (model.geom_bodyid == body_id) & (model.geom_contype != 0)
        )
        assert collision_ids.size >= minimum


def test_seeded_banana_grasp_uses_live_middle_segment_center() -> None:
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)
    ObjectLayoutRandomizer(model, manager).apply(data, seed=19)

    executor = PresetTaskExecutor(model, handles)
    position, rotation = ee_pose(data, handles)
    executor.start(
        BANANA_TO_PLATE_TASK,
        SCENE,
        data,
        position,
        rotation,
    )
    middle = data.geom_xpos[
        model.geom("fruit_task_banana_grasp_geom").id
    ]
    close_positions = [
        frame.position for frame in executor.frames
        if frame.phase == "Close gripper"
    ]
    assert len(close_positions) == 12
    assert np.allclose(close_positions[0][:2], middle[:2], atol=1e-10)


def test_scene_registers_exactly_six_fruit_destination_tasks() -> None:
    removed_task = "Banana" + " -> " + "bowl"
    assert PresetTaskExecutor.task_names(SCENE) == FRUIT_RECEPTACLE_TASKS
    assert removed_task not in FRUIT_RECEPTACLE_TASKS
    assert BANANA_PLATE_THEN_PEAR_BOWL_TASK in FRUIT_RECEPTACLE_TASKS
    registered = set(registered_tasks())
    assert all((SCENE, task) in registered for task in FRUIT_RECEPTACLE_TASKS)
    assert (SCENE, removed_task) not in registered


def test_long_fruit_task_is_collectable_and_has_english_instructions() -> None:
    config = CollectionConfig(
        scene=SCENE,
        task=BANANA_PLATE_THEN_PEAR_BOWL_TASK,
    )
    assert config.task == BANANA_PLATE_THEN_PEAR_BOWL_TASK
    assert TASK_LANGUAGE[config.task] == (
        "Place the banana on the plate, then place the pear in the bowl"
    )
    assert len(TASK_INSTRUCTION_VARIANTS[config.task]) >= 3


def test_bowls_have_closed_bottom_and_eight_wall_segments() -> None:
    model = load_scene_model(SCENE, "panda")
    for color in ("white", "red"):
        body = model.body(f"fruit_task_bowl_{color}")
        geom_ids = [
            geom_id
            for geom_id in range(model.ngeom)
            if int(model.geom_bodyid[geom_id]) == body.id
            and int(model.geom_contype[geom_id]) != 0
        ]
        cylinders = [
            geom_id for geom_id in geom_ids
            if int(model.geom_type[geom_id])
            == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
        ]
        walls = [
            geom_id for geom_id in geom_ids
            if int(model.geom_type[geom_id])
            == int(mujoco.mjtGeom.mjGEOM_BOX)
        ]
        assert len(cylinders) == 1
        assert len(walls) == 8


@pytest.mark.parametrize("task", FRUIT_RECEPTACLE_TASKS)
def test_fruit_task_representative_panda_execution(task: str) -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=SCENE,
        task=task,
        robot_uid="panda",
        seed=0,
        angle_deg=0,
        maximum_frames=1300,
    ))
    assert result.success, result.as_dict()
    subgoals = result.evaluation["subgoals"]
    if task == BANANA_PLATE_THEN_PEAR_BOWL_TASK:
        assert subgoals["completed_subtasks"] == [True, True]
        assert set(subgoals["subtasks"]) == {
            "banana_to_plate", "pear_to_bowl",
        }
        for subtask in subgoals["subtasks"].values():
            assert subtask["grasped"] is True
            assert subtask["lifted"] is True
            assert subtask["placed"] is True
            assert subtask["stable"] is True
    else:
        assert subgoals["grasped"] is True
        assert subgoals["lifted"] is True
        assert subgoals["placed"] is True
        assert subgoals["stable"] is True
    assert result.evaluation["collision"] is None
