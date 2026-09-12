from __future__ import annotations

import mujoco

from tasktol.counterfactual.search import CounterfactualSearchConfig
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.scenes import (
    ADJUST_CYLINDRICAL_BOTTLE_SCENE,
    ADJUST_RECTANGULAR_BOTTLE_SCENE,
    GEOMETRY_PLATE_BOX_LYING_SCENE,
    GEOMETRY_PLATE_CUBE_SCENE,
    GEOMETRY_PLATE_CYLINDER_LYING_SCENE,
    GEOMETRY_REGION_BOX_LYING_SCENE,
    GEOMETRY_REGION_BOX_UPRIGHT_SCENE,
    GEOMETRY_REGION_CUBE_SCENE,
    GEOMETRY_REGION_CYLINDER_LYING_SCENE,
    SceneManager,
)
from tasktol.tasks.catalog import (
    ADJUST_BOTTLE_TASK,
    BANANA_TO_TRAY_TASK,
    BANANA_THEN_PEAR_TO_TRAY_TASK,
    BLOCK_TO_PLATE_TASK,
    CLICK_BELL_TASK,
    CUBE_TO_PLATE_TASK,
    CYLINDER_TO_PLATE_TASK,
    PEAR_TO_TRAY_TASK,
    PLACE_OBJECT_ON_PAPER_TASK,
    PRESS_POWER_STRIP_TASK,
)
from tasktol.tolerance.annotations import static_stage_rotation_masks
from tasktol.tolerance.context import long_task_subtask_stage_rotation_masks


def test_requested_training_masks() -> None:
    for scene, task in (
        (GEOMETRY_PLATE_BOX_LYING_SCENE, BLOCK_TO_PLATE_TASK),
        (GEOMETRY_PLATE_CUBE_SCENE, CUBE_TO_PLATE_TASK),
        (GEOMETRY_PLATE_CYLINDER_LYING_SCENE, CYLINDER_TO_PLATE_TASK),
    ):
        assert static_stage_rotation_masks(scene, task)[1] == (1, 1, 1)

    for scene in (
        GEOMETRY_REGION_BOX_UPRIGHT_SCENE,
        GEOMETRY_REGION_BOX_LYING_SCENE,
        GEOMETRY_REGION_CUBE_SCENE,
        GEOMETRY_REGION_CYLINDER_LYING_SCENE,
    ):
        assert static_stage_rotation_masks(
            scene, PLACE_OBJECT_ON_PAPER_TASK,
        )[1][2] == 0

    assert static_stage_rotation_masks("Click Bell", CLICK_BELL_TASK) == (
        (1, 1, 1), (1, 1, 1),
    )
    assert static_stage_rotation_masks(
        "Press Power Strip", PRESS_POWER_STRIP_TASK,
    ) == ((1, 1, 1), (1, 1, 1))
    assert static_stage_rotation_masks(
        ADJUST_RECTANGULAR_BOTTLE_SCENE, ADJUST_BOTTLE_TASK,
    )[0] == (0, 1, 0)

    assert static_stage_rotation_masks(
        "Fruit Receptacles", BANANA_TO_TRAY_TASK,
    ) == ((1, 1, 0), (1, 1, 1))
    assert static_stage_rotation_masks(
        "Fruit Receptacles", PEAR_TO_TRAY_TASK,
    ) == ((1, 1, 1), (1, 1, 1))
    assert long_task_subtask_stage_rotation_masks(
        BANANA_THEN_PEAR_TO_TRAY_TASK,
    ) == (
        ("banana", ((1, 1, 0), (1, 1, 1))),
        ("pear", ((1, 1, 1), (1, 1, 1))),
    )


def test_adjust_bottle_training_scenes_only_contain_allowed_bottles() -> None:
    expected = {
        ADJUST_CYLINDRICAL_BOTTLE_SCENE: {
            "adjust_bottle_base0", "adjust_bottle_base1",
        },
        ADJUST_RECTANGULAR_BOTTLE_SCENE: {"adjust_bottle_ganten"},
    }
    for scene, body_names in expected.items():
        model = load_scene_model(scene)
        data = mujoco.MjData(model)
        manager = SceneManager(model, loaded_scene=scene)
        manager.activate(data, scene)
        assert set(SceneManager.body_names(scene)) == body_names
        assert set(manager.active_body_names).issubset(body_names)


def test_counterfactual_search_uses_the_shared_training_masks() -> None:
    cases = (
        ("bell", "click_bell", ((1, 1, 1), (1, 1, 1))),
        (
            "power_strip", "press_power_strip",
            ((1, 1, 1), (1, 1, 1)),
        ),
        (
            "fruit_receptacles", "banana_to_tray",
            ((1, 1, 0), (1, 1, 1)),
        ),
        (
            "adjust_cylindrical_bottle", "adjust_cylindrical_bottle",
            ((1, 1, 0), (0, 0, 1)),
        ),
        (
            "adjust_rectangular_bottle", "adjust_rectangular_bottle",
            ((0, 1, 0), (0, 0, 1)),
        ),
    )
    for scene, task, expected in cases:
        assert CounterfactualSearchConfig(
            scene=scene, task=task,
        ).stage_rotation_masks == expected
