"""Banana/pear placement scene with one shared khaki tray."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasktol.counterfactual.runner import CounterfactualTrialSpec, run_counterfactual_trial
from tasktol.data.collector import CollectionConfig
from tasktol.data.instructions import TASK_INSTRUCTION_VARIANTS, TASK_LANGUAGE
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import (
    ObjectLayoutRandomizer,
    body_planar_footprint,
    polygon_distance,
)
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import (
    BANANA_TO_TRAY_TASK,
    BANANA_THEN_PEAR_TO_TRAY_TASK,
    FRUIT_RECEPTACLE_TASKS,
    PEAR_TO_TRAY_TASK,
    PEAR_THEN_BANANA_TO_TRAY_TASK,
    FRUIT_TRAY_SEQUENCE_TASK_SPECS,
)
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.registry import registered_tasks


SCENE = "Fruit Receptacles"
FRUITS = {"fruit_task_banana", "fruit_task_pear"}
TRAY = "tray_khaki_medium"


def test_nominal_fruit_scene_has_no_inflated_footprint_overlap() -> None:
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)
    ObjectLayoutRandomizer(model, manager).apply(data, -1)
    footprints = [
        body_planar_footprint(model, data, model.body(name).id)
        for name in manager.active_body_names
    ]
    assert all(
        polygon_distance(first, second) >= 0.010 - 1e-9
        for index, first in enumerate(footprints)
        for second in footprints[index + 1:]
    )


def test_scene_has_exactly_two_fruits_and_one_tray() -> None:
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)
    randomizer = ObjectLayoutRandomizer(model, manager)
    seeded_poses: dict[str, set[tuple[float, ...]]] = {
        name: set() for name in (*sorted(FRUITS), TRAY)
    }
    tray_yaws: set[float] = set()

    for seed in range(32):
        layout = randomizer.apply(data, seed)
        assert set(manager.active_body_names) == FRUITS | {TRAY}
        assert model.body_jntnum[model.body(TRAY).id] == 0
        assert mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "fruit_task_strawberry",
        ) < 0
        assert {placement.names[0] for placement in layout.placements} == (
            FRUITS | {TRAY}
        )
        for placement in layout.placements:
            body = model.body(placement.names[0])
            pose = tuple(np.round(np.concatenate((
                data.xpos[body.id, :2], data.xquat[body.id],
            )), 8))
            seeded_poses[placement.names[0]].add(pose)
            if placement.names[0] == TRAY:
                tray_yaws.add(round(float(placement.yaw_rad), 4))
        for first_index, first in enumerate(layout.placements):
            for second in layout.placements[first_index + 1:]:
                assert polygon_distance(
                    first.footprint, second.footprint,
                ) >= layout.minimum_clearance_m - 1e-9

    assert all(len(poses) == 32 for poses in seeded_poses.values())
    assert len(tray_yaws) == 32


def test_seed_shuffles_both_fruits_across_the_two_pickup_lanes() -> None:
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)
    randomizer = ObjectLayoutRandomizer(model, manager)
    signs: dict[str, set[int]] = {name: set() for name in FRUITS}

    for seed in range(32):
        placements = {
            item.names[0]: item
            for item in randomizer.apply(data, seed).placements
        }
        for name in FRUITS:
            signs[name].add(int(np.sign(placements[name].anchor_xy[1])))

    assert signs == {
        "fruit_task_banana": {-1, 1},
        "fruit_task_pear": {-1, 1},
    }


def test_pear_starts_on_its_side_with_refined_fruit_colliders() -> None:
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)

    pear = model.body("fruit_task_pear")
    pear_rotation = data.xmat[pear.id].reshape(3, 3)
    assert abs(float(pear_rotation[2, 2])) < 1e-6

    for body_name, minimum in {
        "fruit_task_banana": 11,
        "fruit_task_pear": 4,
    }.items():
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
    executor.start(BANANA_TO_TRAY_TASK, SCENE, data, position, rotation)
    middle = data.geom_xpos[model.geom("fruit_task_banana_grasp_geom").id]
    close_positions = [
        frame.position for frame in executor.frames
        if frame.phase == "Close gripper"
    ]
    assert len(close_positions) == 12
    assert np.allclose(close_positions[0][:2], middle[:2], atol=1e-10)


def test_scene_registers_two_single_and_two_long_tray_tasks() -> None:
    assert FRUIT_RECEPTACLE_TASKS == (
        BANANA_TO_TRAY_TASK,
        PEAR_TO_TRAY_TASK,
        BANANA_THEN_PEAR_TO_TRAY_TASK,
        PEAR_THEN_BANANA_TO_TRAY_TASK,
    )
    assert PresetTaskExecutor.task_names(SCENE) == FRUIT_RECEPTACLE_TASKS
    registered = set(registered_tasks())
    assert {(SCENE, task) for task in FRUIT_RECEPTACLE_TASKS} <= registered
    assert not any(
        scene == SCENE and "Strawberry" in task
        for scene, task in registered
    )


@pytest.mark.parametrize("task", FRUIT_RECEPTACLE_TASKS)
def test_fruit_tray_tasks_are_collectable_and_have_english_instructions(task: str) -> None:
    config = CollectionConfig(scene=SCENE, task=task)
    assert config.task == task
    assert TASK_LANGUAGE[task].endswith("in the tray")
    assert len(TASK_INSTRUCTION_VARIANTS[task]) >= 2


def test_shared_tray_has_requested_dimensions_and_collision_walls() -> None:
    model = load_scene_model(SCENE, "panda")
    site = model.site("tray_khaki_medium_interior_site")
    assert np.allclose(site.size[:2], (0.140, 0.100))
    body = model.body(TRAY)
    geom_names = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) == body.id
        and int(model.geom_contype[geom_id]) != 0
    }
    assert geom_names == {
        "tray_khaki_medium_bottom",
        "tray_khaki_medium_wall_left",
        "tray_khaki_medium_wall_right",
        "tray_khaki_medium_wall_front",
        "tray_khaki_medium_wall_back",
    }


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
    if task in FRUIT_TRAY_SEQUENCE_TASK_SPECS:
        assert result.evaluation["subgoals"]["completed_subtasks"] == [True, True]
        assert all(
            conditions["inside_tray"] is True
            for conditions in result.evaluation["final_conditions"].values()
        )
    else:
        assert result.evaluation["subgoals"]["placed"] is True
        assert result.evaluation["final_conditions"]["inside_tray"] is True
    assert result.evaluation["collision"] is None
