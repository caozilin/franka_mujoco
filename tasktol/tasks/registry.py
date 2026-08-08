"""Scene/task registry shared by collectors and benchmark runners."""

from __future__ import annotations

from collections.abc import Callable

import mujoco

from .catalog import (
    ADJUST_BOTTLE_TASK,
    BALL_TO_PLATE_TASK,
    BALL_PLATE_THEN_BLOCK_PAPER_TASK,
    BLOCK_TO_PLATE_TASK,
    CUBE_TO_PLATE_TASK,
    CYLINDER_TO_PLATE_TASK,
    BANANA_PLATE_THEN_PEAR_BOWL_TASK,
    BANANA_TO_PLATE_TASK,
    CLICK_BELL_TASK,
    INSERT_OBJECT_TASK,
    PEAR_TO_BOWL_TASK,
    PEAR_TO_PLATE_TASK,
    PLACE_OBJECT_ON_PAPER_TASK,
    PRESS_BUTTON_TASK,
    PRESS_POWER_STRIP_TASK,
    ROTATE_KNOB_TASK,
    STACK_COLORED_BLOCKS_TASK,
    CLOSE_CYLINDRICAL_POT_LID_TASK,
    CLOSE_HANDLE_POT_LID_TASK,
    OPEN_CYLINDRICAL_POT_LID_TASK,
    OPEN_HANDLE_POT_LID_TASK,
    STRAWBERRY_TO_BOWL_TASK,
    STRAWBERRY_TO_PLATE_TASK,
)
from .evaluation.adjust_bottle import AdjustBottleEvaluator
from .evaluation.ball_paper_sequence import BallPaperSequenceEvaluator
from .evaluation.insert_object import InsertObjectEvaluator
from .evaluation.fruit_receptacles import (
    FruitReceptacleEvaluator,
    FruitSequenceEvaluator,
)
from .evaluation.pick_place import (
    BallToPlateEvaluator,
    BlockToPlateEvaluator,
    CubeToPlateEvaluator,
    GeometryToPlateEvaluator,
)
from ..simulation.scenes import (
    ADJUST_CYLINDRICAL_BOTTLE_SCENE,
    ADJUST_RECTANGULAR_BOTTLE_SCENE,
    GEOMETRY_PLATE_BALL_SCENE,
    GEOMETRY_PLATE_BOX_LYING_SCENE,
    GEOMETRY_PLATE_BOX_UPRIGHT_SCENE,
    GEOMETRY_PLATE_CUBE_SCENE,
    GEOMETRY_PLATE_CYLINDER_LYING_SCENE,
    GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE,
    GEOMETRY_REGION_BOX_LYING_SCENE,
    GEOMETRY_REGION_BOX_UPRIGHT_SCENE,
    GEOMETRY_REGION_CUBE_SCENE,
    GEOMETRY_REGION_CYLINDER_LYING_SCENE,
    GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
    OPEN_CYLINDRICAL_POT_LID_SCENE,
    OPEN_HANDLE_POT_LID_SCENE,
    CLOSE_CYLINDRICAL_POT_LID_SCENE,
    CLOSE_HANDLE_POT_LID_SCENE,
)
from .evaluation.paper_placement import PaperPlacementEvaluator
from .evaluation.rotate_knob import RotateKnobEvaluator
from .evaluation.color_block_stack import ColorBlockStackEvaluator
from .evaluation.press_device import PressDeviceEvaluator
from .evaluation.pot_lid import PotLidEvaluator
from .evaluation.types import TaskEvaluator


_EVALUATOR_FACTORIES: dict[
    tuple[str, str],
    Callable[[mujoco.MjModel, mujoco.MjData | None], TaskEvaluator],
] = {
    ("Blocks", BLOCK_TO_PLATE_TASK): BlockToPlateEvaluator,
    ("Blocks", CUBE_TO_PLATE_TASK): CubeToPlateEvaluator,
    ("Blocks", BALL_TO_PLATE_TASK): BallToPlateEvaluator,
    (
        "Ball + Paper Placement",
        BALL_PLATE_THEN_BLOCK_PAPER_TASK,
    ): BallPaperSequenceEvaluator,
    ("Adjust Bottle", ADJUST_BOTTLE_TASK): AdjustBottleEvaluator,
    (ADJUST_CYLINDRICAL_BOTTLE_SCENE, ADJUST_BOTTLE_TASK): AdjustBottleEvaluator,
    (ADJUST_RECTANGULAR_BOTTLE_SCENE, ADJUST_BOTTLE_TASK): AdjustBottleEvaluator,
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
        BANANA_PLATE_THEN_PEAR_BOWL_TASK,
    ): FruitSequenceEvaluator,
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
    (
        "Open Pot Lid",
        OPEN_CYLINDRICAL_POT_LID_TASK,
    ): lambda model, data: PotLidEvaluator(
        model, data, close_pot=False, expected_kind="cylindrical",
    ),
    (
        "Open Pot Lid",
        OPEN_HANDLE_POT_LID_TASK,
    ): lambda model, data: PotLidEvaluator(
        model, data, close_pot=False, expected_kind="handle",
    ),
    (
        "Close Pot Lid",
        CLOSE_CYLINDRICAL_POT_LID_TASK,
    ): lambda model, data: PotLidEvaluator(
        model, data, close_pot=True, expected_kind="cylindrical",
    ),
    (
        "Close Pot Lid",
        CLOSE_HANDLE_POT_LID_TASK,
    ): lambda model, data: PotLidEvaluator(
        model, data, close_pot=True, expected_kind="handle",
    ),
}

for _scene_name, _task_name in (
    (GEOMETRY_PLATE_BOX_UPRIGHT_SCENE, BLOCK_TO_PLATE_TASK),
    (GEOMETRY_PLATE_BOX_LYING_SCENE, BLOCK_TO_PLATE_TASK),
    (GEOMETRY_PLATE_CUBE_SCENE, CUBE_TO_PLATE_TASK),
    (GEOMETRY_PLATE_BALL_SCENE, BALL_TO_PLATE_TASK),
    (GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE, CYLINDER_TO_PLATE_TASK),
    (GEOMETRY_PLATE_CYLINDER_LYING_SCENE, CYLINDER_TO_PLATE_TASK),
):
    _EVALUATOR_FACTORIES[(_scene_name, _task_name)] = GeometryToPlateEvaluator

for _scene_name in (
    GEOMETRY_REGION_BOX_UPRIGHT_SCENE,
    GEOMETRY_REGION_BOX_LYING_SCENE,
    GEOMETRY_REGION_CUBE_SCENE,
    GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
    GEOMETRY_REGION_CYLINDER_LYING_SCENE,
):
    _EVALUATOR_FACTORIES[
        (_scene_name, PLACE_OBJECT_ON_PAPER_TASK)
    ] = PaperPlacementEvaluator

_EVALUATOR_FACTORIES.update({
    (
        OPEN_CYLINDRICAL_POT_LID_SCENE,
        OPEN_CYLINDRICAL_POT_LID_TASK,
    ): lambda model, data: PotLidEvaluator(
        model, data, close_pot=False, expected_kind="cylindrical",
    ),
    (
        OPEN_HANDLE_POT_LID_SCENE,
        OPEN_HANDLE_POT_LID_TASK,
    ): lambda model, data: PotLidEvaluator(
        model, data, close_pot=False, expected_kind="handle",
    ),
    (
        CLOSE_CYLINDRICAL_POT_LID_SCENE,
        CLOSE_CYLINDRICAL_POT_LID_TASK,
    ): lambda model, data: PotLidEvaluator(
        model, data, close_pot=True, expected_kind="cylindrical",
    ),
    (
        CLOSE_HANDLE_POT_LID_SCENE,
        CLOSE_HANDLE_POT_LID_TASK,
    ): lambda model, data: PotLidEvaluator(
        model, data, close_pot=True, expected_kind="handle",
    ),
})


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
