from __future__ import annotations

from tasktol.data.instructions import resolve_episode_instruction
from tasktol.tasks.catalog import (
    ADJUST_BOTTLE_TASK,
    APPLE_THEN_BANANA_TO_TRAY_TASK,
    BANANA_TO_TRAY_TASK,
    CUBE_TO_PLATE_TASK,
    CYLINDER_TO_PLATE_STABLE_TASK,
    LYING_BOX_TO_PLATE_TASK,
    LYING_BOX_TO_REGION_TASK,
    STRAWBERRY_TO_TRAY_TASK,
    ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK,
)


def test_tolerance_discrimination_instructions_differ_only_by_target() -> None:
    common = {
        "scene": "Tolerance Discrimination - Lying Box",
        "seed": 17,
        "geometry_color": "blue",
    }
    tray = resolve_episode_instruction(
        "Place the lying rectangular block in the tray",
        task_id=LYING_BOX_TO_PLATE_TASK,
        **common,
    )
    region = resolve_episode_instruction(
        "Align the lying rectangular block with the white region",
        task_id=LYING_BOX_TO_REGION_TASK,
        **common,
    )
    assert "lying rectangular block" in tray
    assert "lying rectangular block" in region
    assert "tray" in tray
    assert "white region" in region


def test_geometry_color_is_seeded_and_destination_is_always_tray() -> None:
    instructions = [
        resolve_episode_instruction(
            "Place the cylinder on the tray without tilting it",
            task_id=CYLINDER_TO_PLATE_STABLE_TASK,
            scene="Geometry Plate - Upright Cylinder",
            seed=seed,
            geometry_color="green",
        )
        for seed in range(1000)
    ]
    green_count = sum("green cylinder" in value for value in instructions)
    assert 450 <= green_count <= 550
    assert all("tray" in value for value in instructions)
    assert all("plate" not in value for value in instructions)
    assert len(set(instructions)) == 2
    assert instructions == [
        resolve_episode_instruction(
            "Place the cylinder on the tray without tilting it",
            task_id=CYLINDER_TO_PLATE_STABLE_TASK,
            scene="Geometry Plate - Upright Cylinder",
            seed=seed,
            geometry_color="green",
        )
        for seed in range(1000)
    ]


def test_fruit_colors_are_seeded_and_destination_is_the_active_tray() -> None:
    active = (
        "fruit_task_banana",
        "fruit_task_strawberry",
        "tray_khaki_medium",
    )
    banana = [
        resolve_episode_instruction(
            "Place the banana in the tray",
            task_id=BANANA_TO_TRAY_TASK,
            scene="Fruit Receptacles",
            seed=seed,
            active_body_names=active,
        )
        for seed in range(1000)
    ]
    assert 450 <= sum("yellow banana" in value for value in banana) <= 550
    assert all("tray" in value for value in banana)
    assert all("plate" not in value and "bowl" not in value for value in banana)

    strawberry = resolve_episode_instruction(
        "Place the strawberry in the tray",
        task_id=STRAWBERRY_TO_TRAY_TASK,
        scene="Fruit Receptacles",
        seed=42,
        active_body_names=active,
    )
    assert "strawberry" in strawberry
    assert "tray" in strawberry


def test_bottle_language_is_unified() -> None:
    assert resolve_episode_instruction(
        "Stand up the fallen rectangular Ganten bottle",
        task_id=ADJUST_BOTTLE_TASK,
        scene="Adjust Rectangular Bottle",
        seed=0,
    ) == "Stand the bottle upright"


def test_multi_subtask_color_placeholders_are_independent_seeded_coin_flips() -> None:
    fruit = [
        resolve_episode_instruction(
            "Place the apple on the tray, then place the banana on the tray",
            task_id=APPLE_THEN_BANANA_TO_TRAY_TASK,
            scene="Banana and Apple to Tray",
            seed=seed,
            active_body_names=(
                "fruit_task_banana", "fruit_task_apple", "tray_khaki_medium",
            ),
        )
        for seed in range(1000)
    ]
    assert 450 <= sum("yellow banana" in value for value in fruit) <= 550
    assert 450 <= sum("red apple" in value for value in fruit) <= 550
    assert all("banana" in value and "apple" in value for value in fruit)

    pot = [
        resolve_episode_instruction(
            "Remove the lid from the pot and place it on the table, then "
            "place the pear in the pot, and finally replace the lid on the pot",
            task_id=ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK,
            scene="Round Handle Pot with Pear",
            seed=seed,
        )
        for seed in range(1000)
    ]
    assert 450 <= sum("green pear" in value for value in pot) <= 550
