from __future__ import annotations

from tasktol.data.instructions import resolve_episode_instruction
from tasktol.tasks.catalog import (
    ADJUST_BOTTLE_TASK,
    BANANA_PLATE_THEN_PEAR_BOWL_TASK,
    BANANA_TO_PLATE_TASK,
    CUBE_TO_PLATE_TASK,
    LYING_BOX_TO_PLATE_TASK,
    LYING_BOX_TO_REGION_TASK,
    PEAR_TO_BOWL_TASK,
)


def test_tolerance_discrimination_instructions_differ_only_by_target() -> None:
    common = {
        "scene": "Tolerance Discrimination - Lying Box",
        "seed": 17,
        "geometry_color": "blue",
    }
    plate = resolve_episode_instruction(
        "Place the lying rectangular block on the plate",
        task_id=LYING_BOX_TO_PLATE_TASK,
        **common,
    )
    region = resolve_episode_instruction(
        "Align the lying rectangular block with the white region",
        task_id=LYING_BOX_TO_REGION_TASK,
        **common,
    )
    assert "lying rectangular block" in plate
    assert "lying rectangular block" in region
    assert "plate" in plate
    assert "white region" in region


def test_geometry_and_plate_colors_are_independent_seeded_fifty_percent() -> None:
    instructions = [
        resolve_episode_instruction(
            "Place the cube on the plate",
            task_id=CUBE_TO_PLATE_TASK,
            scene="Geometry Plate - Cube",
            seed=seed,
            geometry_color="green",
        )
        for seed in range(1000)
    ]
    green_count = sum("green cube" in value for value in instructions)
    white_count = sum("white plate" in value for value in instructions)
    assert 450 <= green_count <= 550
    assert 450 <= white_count <= 550
    assert len(set(instructions)) == 4
    assert instructions == [
        resolve_episode_instruction(
            "Place the cube on the plate",
            task_id=CUBE_TO_PLATE_TASK,
            scene="Geometry Plate - Cube",
            seed=seed,
            geometry_color="green",
        )
        for seed in range(1000)
    ]


def test_fruit_and_receptacle_colors_match_active_scene_bodies() -> None:
    active = (
        "fruit_task_banana",
        "fruit_task_strawberry",
        "fruit_task_pear",
        "fruit_task_plate_red",
        "fruit_task_bowl_white",
    )
    banana = [
        resolve_episode_instruction(
            "Place the banana on the plate",
            task_id=BANANA_TO_PLATE_TASK,
            scene="Fruit Receptacles",
            seed=seed,
            active_body_names=active,
        )
        for seed in range(1000)
    ]
    assert 450 <= sum("yellow banana" in value for value in banana) <= 550
    assert 450 <= sum("red plate" in value for value in banana) <= 550
    assert all("white plate" not in value for value in banana)

    pear = resolve_episode_instruction(
        "Place the pear in the bowl",
        task_id=PEAR_TO_BOWL_TASK,
        scene="Fruit Receptacles",
        seed=42,
        active_body_names=active,
    )
    assert "red bowl" not in pear


def test_sequence_colors_each_entity_and_bottle_language_is_unified() -> None:
    instruction = resolve_episode_instruction(
        "unused",
        task_id=BANANA_PLATE_THEN_PEAR_BOWL_TASK,
        scene="Fruit Receptacles",
        seed=7,
        active_body_names=(
            "fruit_task_plate_red", "fruit_task_bowl_white",
        ),
    )
    assert "banana" in instruction
    assert "pear" in instruction
    assert "plate" in instruction
    assert "bowl" in instruction

    assert resolve_episode_instruction(
        "Stand up the fallen rectangular Ganten bottle",
        task_id=ADJUST_BOTTLE_TASK,
        scene="Adjust Rectangular Bottle",
        seed=0,
    ) == "Stand up the fallen water bottle"
