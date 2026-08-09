"""Automatic tolerance context reacts to scene, task and active objects."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import (
    ee_pose,
    find_handles,
    set_gripper_fully_open,
    set_home,
)
from tasktol.simulation.scenes import (
    GEOMETRY_PLATE_CYLINDER_LYING_SCENE,
    GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE,
    GEOMETRY_REGION_CYLINDER_LYING_SCENE,
    GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
    SceneManager,
)
from tasktol.tasks.catalog import (
    BANANA_PLATE_THEN_PEAR_BOWL_TASK,
    BALL_TO_PLATE_TASK,
    BLOCK_TO_PLATE_TASK,
    CYLINDER_TO_PLATE_TASK,
    PLACE_OBJECT_ON_PAPER_TASK,
    ADJUST_BOTTLE_TASK,
    PRESS_BUTTON_TASK,
    ROTATE_KNOB_TASK,
    STACK_COLORED_BLOCKS_TASK,
)
from tasktol.tolerance.context import (
    effective_rotation_specific_axes,
    resolve_task_tolerance_context,
)
from tasktol.tolerance.annotations import task_rotation_tolerance_profiles
from tasktol.tolerance.oracle import precompute_dataset_oracle_tolerance


def _resolve(scene: str, task: str, seed: int = -1):
    model = load_scene_model(scene)
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    ObjectLayoutRandomizer(model, manager).apply(data, seed)
    if scene == "Adjust Bottle":
        set_gripper_fully_open(model, data, handles)
        for _ in range(int(round(1.0 / model.opt.timestep))):
            mujoco.mj_step(model, data)
    position, rotation = ee_pose(data, handles)
    return resolve_task_tolerance_context(
        model, data, handles, scene, task, position, rotation,
    )


def test_task_switch_changes_masks_and_reference_targets() -> None:
    block = _resolve("Blocks", BLOCK_TO_PLATE_TASK)
    ball = _resolve("Blocks", BALL_TO_PLATE_TASK)
    np.testing.assert_array_equal(block.pregrasp.ranged_axes, (0, 1, 0))
    np.testing.assert_array_equal(block.postgrasp.ranged_axes, (0, 0, 1))
    np.testing.assert_array_equal(ball.pregrasp.ranged_axes, (1, 1, 1))
    np.testing.assert_array_equal(ball.postgrasp.ranged_axes, (1, 1, 1))
    assert not np.allclose(
        block.pregrasp.target_position,
        ball.pregrasp.target_position,
    )


def test_non_grasp_task_becomes_fully_specific() -> None:
    context = _resolve("Press Button", PRESS_BUTTON_TASK)
    np.testing.assert_array_equal(context.pregrasp.ranged_axes, (0, 0, 0))
    np.testing.assert_array_equal(context.postgrasp.ranged_axes, (0, 0, 0))
    np.testing.assert_allclose(
        context.pregrasp.target_position,
        context.postgrasp.target_position,
    )


def test_rotate_knob_postgrasp_is_fully_specific() -> None:
    context = _resolve("Rotate Knob", ROTATE_KNOB_TASK)
    np.testing.assert_array_equal(context.pregrasp.ranged_axes, (0, 1, 0))
    np.testing.assert_array_equal(context.postgrasp.ranged_axes, (0, 0, 0))


def test_lying_cylinder_masks_depend_on_destination() -> None:
    plate = _resolve(
        GEOMETRY_PLATE_CYLINDER_LYING_SCENE,
        CYLINDER_TO_PLATE_TASK,
    )
    region = _resolve(
        GEOMETRY_REGION_CYLINDER_LYING_SCENE,
        PLACE_OBJECT_ON_PAPER_TASK,
    )
    np.testing.assert_array_equal(plate.pregrasp.ranged_axes, (1, 1, 0))
    np.testing.assert_array_equal(plate.postgrasp.ranged_axes, (1, 1, 1))
    np.testing.assert_array_equal(region.pregrasp.ranged_axes, (1, 1, 0))
    np.testing.assert_array_equal(region.postgrasp.ranged_axes, (1, 0, 0))


def test_upright_cylinder_pregrasp_has_yaw_symmetry() -> None:
    plate = _resolve(
        GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE,
        CYLINDER_TO_PLATE_TASK,
    )
    region = _resolve(
        GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
        PLACE_OBJECT_ON_PAPER_TASK,
    )
    np.testing.assert_array_equal(plate.pregrasp.ranged_axes, (0, 1, 1))
    np.testing.assert_array_equal(region.pregrasp.ranged_axes, (0, 1, 1))
    np.testing.assert_array_equal(plate.postgrasp.ranged_axes, (0, 0, 1))
    np.testing.assert_array_equal(region.postgrasp.ranged_axes, (0, 0, 1))


def test_ganten_adjust_bottle_uses_rectangular_pregrasp_mask() -> None:
    ganten = _resolve("Adjust Bottle", ADJUST_BOTTLE_TASK, seed=2)
    np.testing.assert_array_equal(ganten.pregrasp.ranged_axes, (0, 1, 0))
    np.testing.assert_array_equal(ganten.postgrasp.ranged_axes, (0, 0, 1))
    assert ganten.object_variant == "adjust_bottle_ganten"

    round_bottle = _resolve("Adjust Bottle", ADJUST_BOTTLE_TASK, seed=-1)
    np.testing.assert_array_equal(round_bottle.pregrasp.ranged_axes, (1, 1, 0))


def test_long_stack_task_resolves_one_tolerance_context_per_cube() -> None:
    context = _resolve("Color Block Stack", STACK_COLORED_BLOCKS_TASK, seed=0)
    assert len(context.subtasks) == 3
    assert [subtask.label for subtask in context.subtasks] == [
        "Red cube", "Green cube", "Purple cube",
    ]
    assert [subtask.index for subtask in context.subtasks] == [0, 1, 2]
    assert all(
        not np.allclose(
            context.subtasks[index].pregrasp.target_position,
            context.subtasks[index + 1].pregrasp.target_position,
        )
        for index in range(2)
    )
    assert all(
        context.subtasks[index].postgrasp.target_position[2]
        < context.subtasks[index + 1].postgrasp.target_position[2]
        for index in range(2)
    )


def test_long_fruit_task_resolves_banana_then_pear_tolerances() -> None:
    context = _resolve(
        "Fruit Receptacles",
        BANANA_PLATE_THEN_PEAR_BOWL_TASK,
        seed=0,
    )
    assert len(context.subtasks) == 2
    assert [subtask.label for subtask in context.subtasks] == [
        "Banana", "Pear",
    ]
    assert [subtask.index for subtask in context.subtasks] == [0, 1]
    assert not np.allclose(
        context.subtasks[0].pregrasp.target_position,
        context.subtasks[1].pregrasp.target_position,
    )
    np.testing.assert_array_equal(
        context.subtasks[0].pregrasp.ranged_axes, (1, 1, 0),
    )
    np.testing.assert_array_equal(
        context.subtasks[0].postgrasp.ranged_axes, (1, 1, 1),
    )
    np.testing.assert_array_equal(
        context.subtasks[1].pregrasp.ranged_axes, (1, 1, 1),
    )
    np.testing.assert_array_equal(
        context.subtasks[1].postgrasp.ranged_axes, (1, 1, 1),
    )


def test_long_stack_oracle_preserves_all_subtask_endpoints() -> None:
    model = load_scene_model("Color Block Stack")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene="Color Block Stack")
    manager.activate(data, "Color Block Stack")
    ObjectLayoutRandomizer(model, manager).apply(data, 0)
    oracle = precompute_dataset_oracle_tolerance(
        model,
        data,
        handles,
        scene="Color Block Stack",
        task=STACK_COLORED_BLOCKS_TASK,
        profiles_rad=task_rotation_tolerance_profiles(
            STACK_COLORED_BLOCKS_TASK,
        ),
    )
    assert len(oracle.subtasks) == 3
    assert oracle.stable_stage(
        oracle.subtasks[2].pregrasp.rotation.phase, 2,
    ) is oracle.subtasks[2].pregrasp


def test_tolerance_switch_forces_specific_without_losing_saved_mask() -> None:
    ranged = np.array((False, True, True))
    np.testing.assert_array_equal(
        effective_rotation_specific_axes(True, 0, ranged),
        (True, False, False),
    )
    np.testing.assert_array_equal(
        effective_rotation_specific_axes(False, 0, ranged),
        (True, True, True),
    )
    np.testing.assert_array_equal(
        effective_rotation_specific_axes(True, 1, ranged),
        (True, True, True),
    )
    # The caller-owned task mask remains available when tolerance is enabled
    # again; the switch only changes the effective controller mask.
    np.testing.assert_array_equal(ranged, (False, True, True))
