"""Scene/task registry shared by collectors and benchmark runners."""

from __future__ import annotations

from collections.abc import Callable

import mujoco

from .catalog import (
    ADJUST_BOTTLE_TASK,
    BLOCK_TO_PLATE_TASK,
    CUBE_TO_PLATE_TASK,
    BANANA_TO_BOWL_TASK,
    BANANA_TO_PLATE_TASK,
    CLICK_BELL_TASK,
    INSERT_CHARGER_TASK,
    INSERT_OBJECT_TASK,
    PEAR_TO_BOWL_TASK,
    PEAR_TO_PLATE_TASK,
    PLACE_OBJECT_ON_PAPER_TASK,
    PRESS_BUTTON_TASK,
    PRESS_POWER_STRIP_TASK,
    ROTATE_KNOB_TASK,
    STACK_COLORED_BLOCKS_TASK,
    STRAWBERRY_TO_BOWL_TASK,
    STRAWBERRY_TO_PLATE_TASK,
)
from .evaluation.adjust_bottle import AdjustBottleEvaluator
from .evaluation.insert_charger import InsertChargerEvaluator
from .evaluation.insert_object import InsertObjectEvaluator
from .evaluation.fruit_receptacles import FruitReceptacleEvaluator
from .evaluation.pick_place import BlockToPlateEvaluator, CubeToPlateEvaluator
from .evaluation.paper_placement import PaperPlacementEvaluator
from .evaluation.rotate_knob import RotateKnobEvaluator
from .evaluation.color_block_stack import ColorBlockStackEvaluator
from .evaluation.press_device import PressDeviceEvaluator
from .evaluation.types import TaskEvaluator


_EVALUATOR_FACTORIES: dict[
    tuple[str, str],
    Callable[[mujoco.MjModel, mujoco.MjData | None], TaskEvaluator],
] = {
    ("Blocks", BLOCK_TO_PLATE_TASK): BlockToPlateEvaluator,
    ("Blocks", CUBE_TO_PLATE_TASK): CubeToPlateEvaluator,
    ("Adjust Bottle", ADJUST_BOTTLE_TASK): AdjustBottleEvaluator,
    ("Click Bell", CLICK_BELL_TASK): lambda model, data: PressDeviceEvaluator(
        model, data, root_prefix="click_bell_",
    ),
    ("Press Button", PRESS_BUTTON_TASK): lambda model, data: PressDeviceEvaluator(
        model, data, root_prefix="press_button_",
    ),
    (
        "Press Power Strip",
        PRESS_POWER_STRIP_TASK,
    ): lambda model, data: PressDeviceEvaluator(
        model, data, root_prefix="power_strip_",
    ),
    (
        "Insert Charger",
        INSERT_CHARGER_TASK,
    ): InsertChargerEvaluator,
    (
        "Insert Object",
        INSERT_OBJECT_TASK,
    ): InsertObjectEvaluator,
    (
        "Fruit Receptacles",
        BANANA_TO_PLATE_TASK,
    ): lambda model, data: FruitReceptacleEvaluator(
        model, data, fruit="banana", receptacle="plate",
    ),
    (
        "Fruit Receptacles",
        BANANA_TO_BOWL_TASK,
    ): lambda model, data: FruitReceptacleEvaluator(
        model, data, fruit="banana", receptacle="bowl",
    ),
    (
        "Fruit Receptacles",
        STRAWBERRY_TO_PLATE_TASK,
    ): lambda model, data: FruitReceptacleEvaluator(
        model, data, fruit="strawberry", receptacle="plate",
    ),
    (
        "Fruit Receptacles",
        STRAWBERRY_TO_BOWL_TASK,
    ): lambda model, data: FruitReceptacleEvaluator(
        model, data, fruit="strawberry", receptacle="bowl",
    ),
    (
        "Fruit Receptacles",
        PEAR_TO_PLATE_TASK,
    ): lambda model, data: FruitReceptacleEvaluator(
        model, data, fruit="pear", receptacle="plate",
    ),
    (
        "Fruit Receptacles",
        PEAR_TO_BOWL_TASK,
    ): lambda model, data: FruitReceptacleEvaluator(
        model, data, fruit="pear", receptacle="bowl",
    ),
    (
        "Paper Placement",
        PLACE_OBJECT_ON_PAPER_TASK,
    ): PaperPlacementEvaluator,
    (
        "Color Block Stack",
        STACK_COLORED_BLOCKS_TASK,
    ): ColorBlockStackEvaluator,
    (
        "Rotate Knob",
        ROTATE_KNOB_TASK,
    ): RotateKnobEvaluator,
}


def create_task_evaluator(
    scene_name: str,
    task_name: str,
    model: mujoco.MjModel,
    data: mujoco.MjData | None = None,
) -> TaskEvaluator:
    """Construct the authoritative evaluator for one registered task."""
    try:
        factory = _EVALUATOR_FACTORIES[(scene_name, task_name)]
    except KeyError as error:
        raise ValueError(
            f"No evaluator registered for scene={scene_name!r}, task={task_name!r}"
        ) from error
    return factory(model, data)


def registered_tasks() -> tuple[tuple[str, str], ...]:
    return tuple(_EVALUATOR_FACTORIES)
