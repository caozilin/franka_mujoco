from __future__ import annotations

import mujoco

from tasktol.counterfactual.search import CounterfactualSearchConfig
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.scenes import (
    ADJUST_CYLINDRICAL_BOTTLE_SCENE,
    ADJUST_RECTANGULAR_BOTTLE_SCENE,
    BOX_TO_NARROW_BOX_SCENE,
    CYLINDER_TO_NARROW_BOX_SCENE,
    GEOMETRY_PLATE_BOX_LYING_SCENE,
    GEOMETRY_PLATE_BOX_UPRIGHT_SCENE,
    GEOMETRY_PLATE_CYLINDER_LYING_SCENE,
    GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE,
    GEOMETRY_REGION_BOX_LYING_SCENE,
    GEOMETRY_REGION_BOX_UPRIGHT_SCENE,
    GEOMETRY_REGION_CYLINDER_LYING_SCENE,
    GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
    SceneManager,
)
from tasktol.tasks.catalog import (
    ADJUST_BOTTLE_TASK,
    APPLE_THEN_BANANA_TO_TRAY_TASK,
    BLOCK_TO_PLATE_TASK,
    BLOCK_TO_PLATE_STABLE_TASK,
    BOX_TO_NARROW_BOX_TASK,
    CLICK_BELL_TASK,
    CYLINDER_TO_PLATE_TASK,
    CYLINDER_TO_PLATE_STABLE_TASK,
    CYLINDER_TO_NARROW_BOX_TASK,
    PLACE_OBJECT_ON_PAPER_TASK,
    PRESS_POWER_STRIP_TASK,
    ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK,
)
from tasktol.tolerance.annotations import static_stage_rotation_masks
from tasktol.tolerance.context import long_task_subtask_stage_rotation_masks


def test_requested_training_masks() -> None:
    expected = {
        (GEOMETRY_PLATE_BOX_UPRIGHT_SCENE, BLOCK_TO_PLATE_TASK): (
            (0, 1, 0), (1, 1, 1),
        ),
        (GEOMETRY_PLATE_BOX_UPRIGHT_SCENE, BLOCK_TO_PLATE_STABLE_TASK): (
            (0, 1, 0), (0, 0, 1),
        ),
        (GEOMETRY_PLATE_BOX_LYING_SCENE, BLOCK_TO_PLATE_TASK): (
            (0, 1, 0), (1, 1, 1),
        ),
        (GEOMETRY_PLATE_BOX_LYING_SCENE, BLOCK_TO_PLATE_STABLE_TASK): (
            (0, 1, 0), (0, 0, 1),
        ),
        (GEOMETRY_REGION_BOX_UPRIGHT_SCENE, PLACE_OBJECT_ON_PAPER_TASK): (
            (0, 1, 0), (0, 0, 0),
        ),
        (GEOMETRY_REGION_BOX_LYING_SCENE, PLACE_OBJECT_ON_PAPER_TASK): (
            (0, 1, 0), (0, 0, 0),
        ),
        (GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE, CYLINDER_TO_PLATE_TASK): (
            (0, 1, 1), (1, 1, 1),
        ),
        (
            GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE,
            CYLINDER_TO_PLATE_STABLE_TASK,
        ): ((0, 1, 1), (0, 0, 1)),
        (GEOMETRY_PLATE_CYLINDER_LYING_SCENE, CYLINDER_TO_PLATE_TASK): (
            (1, 1, 0), (1, 1, 1),
        ),
        (
            GEOMETRY_PLATE_CYLINDER_LYING_SCENE,
            CYLINDER_TO_PLATE_STABLE_TASK,
        ): ((1, 1, 0), (1, 0, 1)),
        (
            GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
            PLACE_OBJECT_ON_PAPER_TASK,
        ): ((0, 1, 1), (0, 0, 1)),
        (
            GEOMETRY_REGION_CYLINDER_LYING_SCENE,
            PLACE_OBJECT_ON_PAPER_TASK,
        ): ((1, 1, 0), (1, 0, 0)),
        (CYLINDER_TO_NARROW_BOX_SCENE, CYLINDER_TO_NARROW_BOX_TASK): (
            (1, 1, 0), (1, 1, 0),
        ),
        (BOX_TO_NARROW_BOX_SCENE, BOX_TO_NARROW_BOX_TASK): (
            (0, 1, 0), (0, 1, 0),
        ),
    }
    assert all(
        static_stage_rotation_masks(scene, task) == masks
        for (scene, task), masks in expected.items()
    )

    assert static_stage_rotation_masks("Click Bell", CLICK_BELL_TASK) == (
        (1, 1, 1), (1, 1, 1),
    )
    assert static_stage_rotation_masks(
        "Press Power Strip", PRESS_POWER_STRIP_TASK,
    ) == ((1, 1, 1), (1, 1, 1))
    assert static_stage_rotation_masks(
        ADJUST_RECTANGULAR_BOTTLE_SCENE, ADJUST_BOTTLE_TASK,
    )[0] == (0, 1, 0)

    assert long_task_subtask_stage_rotation_masks(
        APPLE_THEN_BANANA_TO_TRAY_TASK,
    ) == (
        ("apple", ((1, 1, 1), (1, 1, 1))),
        ("banana", ((1, 1, 0), (1, 1, 1))),
    )
    assert long_task_subtask_stage_rotation_masks(
        ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK,
    ) == (
        ("pot lid", ((0, 1, 1), (1, 1, 1))),
        ("pear", ((1, 1, 1), (1, 1, 1))),
        ("pot lid", ((0, 1, 1), (0, 0, 1))),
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
            "geometry_plate_cylinder_lying",
            "geometry_plate_cylinder_lying_stable",
            ((1, 1, 0), (1, 0, 1)),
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
