"""Authoritative 15/7/3 training taxonomy and public instructions."""

from __future__ import annotations

from collections import Counter

from tasktol.benchmark.openpi_runner import (
    WORKSPACE_BOUNDARY_GEOMETRY_TASKS,
    WORKSPACE_BOUNDARY_TASKS,
)
from tasktol.data.task_sets import (
    CONTEXTUAL_SUBCATEGORY,
    GEOMETRIC_BASIS_SUBCATEGORY,
    MULTI_SUBTASK_SUBCATEGORY,
    training_tasks,
    short_training_tasks,
    training_tasks_for_subcategory,
)
from tasktol.tasks.catalog import POT_LID_TASKS, pot_lid_task_spec
from tasktol.tolerance.annotations import (
    pot_lid_stage_rotation_masks,
    static_stage_rotation_masks,
)
from tasktol.tolerance.context import long_task_subtask_stage_rotation_masks


EXPECTED_COUNTS = {
    GEOMETRIC_BASIS_SUBCATEGORY: 15,
    CONTEXTUAL_SUBCATEGORY: 7,
    MULTI_SUBTASK_SUBCATEGORY: 3,
}


def test_training_catalog_has_exact_15_6_3_taxonomy() -> None:
    tasks = training_tasks()
    assert len(tasks) == 25
    assert Counter(scene.subcategory for scene, _ in tasks) == EXPECTED_COUNTS
    assert all(
        len(training_tasks_for_subcategory(category)) == count
        for category, count in EXPECTED_COUNTS.items()
    )


def test_workspace_boundary_is_exactly_the_geometric_basis_subset() -> None:
    geometric_ids = {
        task.task_id
        for _, task in training_tasks_for_subcategory(
            GEOMETRIC_BASIS_SUBCATEGORY,
        )
    }
    assert WORKSPACE_BOUNDARY_GEOMETRY_TASKS == geometric_ids


def test_workspace_boundary_covers_all_short_tasks_and_excludes_long_tasks() -> None:
    expected = {
        task.task_id for scene, task in training_tasks()
        if scene.subcategory != MULTI_SUBTASK_SUBCATEGORY
    }
    assert len(expected) == 22
    assert WORKSPACE_BOUNDARY_TASKS == expected
    assert {task.task_id for _, task in short_training_tasks()} == expected


def test_every_training_task_has_declared_app_exec_masks() -> None:
    for scene, task in training_tasks():
        long_masks = long_task_subtask_stage_rotation_masks(task.runtime_task)
        static_masks = static_stage_rotation_masks(
            scene.runtime_scene, task.runtime_task,
        )
        pot_masks = (
            pot_lid_stage_rotation_masks(
                pot_lid_task_spec(task.runtime_task)[0],
            )
            if task.runtime_task in POT_LID_TASKS else None
        )
        assert long_masks or static_masks or pot_masks, task.task_id


def test_public_instructions_match_the_requested_wording() -> None:
    by_id = {task.task_id: task.instructions[0] for _, task in training_tasks()}
    assert by_id["geometry_plate_ball"] == "Place the ball on the tray"
    assert by_id["geometry_plate_cylinder_lying_stable"] == (
        "Place the cylinder on the tray without tilting it"
    )
    assert by_id["geometry_region_box_lying"] == (
        "Place the rectangular block in the white target area"
    )
    assert by_id["apple_then_banana_to_tray"] == (
        "Place the apple on the tray, then place the banana on the tray"
    )
    assert by_id["stack_yellow_red_purple"] == (
        "Place the red block squarely on the yellow block, then place the "
        "purple block squarely on the red block"
    )
    assert by_id["round_handle_pot_pear_sequence"] == (
        "Remove the lid from the pot and place it on the table, then place "
        "the pear in the pot, and finally replace the lid on the pot"
    )
