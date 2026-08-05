"""Task-level natural-language instruction sets."""

from __future__ import annotations

import json
from pathlib import Path

from ..tasks.catalog import (
    ADJUST_BOTTLE_TASK,
    BALL_TO_PLATE_TASK,
    BALL_PLATE_THEN_BLOCK_PAPER_TASK,
    BLOCK_TO_PLATE_TASK,
    CUBE_TO_PLATE_TASK,
    BANANA_PLATE_THEN_PEAR_BOWL_TASK,
    BANANA_TO_PLATE_TASK,
    CLICK_BELL_TASK,
    CYLINDER_TO_PLATE_TASK,
    INSERT_OBJECT_TASK,
    PEAR_TO_BOWL_TASK,
    PEAR_TO_PLATE_TASK,
    PLACE_OBJECT_ON_PAPER_TASK,
    ROTATE_KNOB_TASK,
    STACK_COLORED_BLOCKS_TASK,
    CLOSE_CYLINDRICAL_POT_LID_TASK,
    CLOSE_HANDLE_POT_LID_TASK,
    OPEN_CYLINDRICAL_POT_LID_TASK,
    OPEN_HANDLE_POT_LID_TASK,
    PRESS_BUTTON_TASK,
    PRESS_POWER_STRIP_TASK,
    STRAWBERRY_TO_BOWL_TASK,
    STRAWBERRY_TO_PLATE_TASK,
)


TASK_LANGUAGE = {
    BLOCK_TO_PLATE_TASK: "Place the blue rectangular block on the round white plate",
    CUBE_TO_PLATE_TASK: "Place the orange cube on the round white plate",
    BALL_TO_PLATE_TASK: "Place the ball on the plate",
    BALL_PLATE_THEN_BLOCK_PAPER_TASK: "Place the ball on the plate, then place the rectangular block on the matching paper",
    CYLINDER_TO_PLATE_TASK: "Place the cylinder on the plate",
    ADJUST_BOTTLE_TASK: "Stand up the fallen bottle",
    CLICK_BELL_TASK: "Press the bell",
    PRESS_BUTTON_TASK: "Press the button",
    PRESS_POWER_STRIP_TASK: "Press the power strip switch",
    INSERT_OBJECT_TASK: "Insert the object into the matching hole",
    BANANA_TO_PLATE_TASK: "Place the banana on the plate",
    BANANA_PLATE_THEN_PEAR_BOWL_TASK: "Place the banana on the plate, then place the pear in the bowl",
    STRAWBERRY_TO_PLATE_TASK: "Place the strawberry on the plate",
    STRAWBERRY_TO_BOWL_TASK: "Place the strawberry in the bowl",
    PEAR_TO_PLATE_TASK: "Place the pear on the plate",
    PEAR_TO_BOWL_TASK: "Place the pear in the bowl",
    PLACE_OBJECT_ON_PAPER_TASK: "Place the object inside the matching white paper region",
    ROTATE_KNOB_TASK: "Rotate the knob clockwise by 90 degrees",
    STACK_COLORED_BLOCKS_TASK: "Stack the red, green, and purple blocks in order on the white paper target",
    OPEN_CYLINDRICAL_POT_LID_TASK: "Remove the cylindrical lid from the pot and place it on the table beside the pot",
    OPEN_HANDLE_POT_LID_TASK: "Remove the handle lid from the pot and place it on the table beside the pot",
    CLOSE_CYLINDRICAL_POT_LID_TASK: "Pick up the cylindrical lid beside the pot and place it on the pot",
    CLOSE_HANDLE_POT_LID_TASK: "Pick up the handle lid beside the pot and place it on the pot",
}

TASK_INSTRUCTION_VARIANTS = {
    BLOCK_TO_PLATE_TASK: (
        "Place the blue rectangular block on the round white plate",
        "Put the tall blue rectangular block onto the white plate",
        "Move the upright blue block onto the round white plate",
        "Pick up the tall blue rectangular block and place it on the white plate",
        "Transfer the upright blue block to the round white plate",
        "Place the tall rectangular block on the white plate",
        "Put the upright rectangular block onto the round white plate",
        "Move the tall rectangular block to the white plate",
        "Pick up the upright rectangular block and set it on the round white plate",
        "Transfer the tall rectangular block onto the white plate",
    ),
    CUBE_TO_PLATE_TASK: (
        "Place the orange cube on the round white plate",
        "Pick up the orange cube and put it on the white plate",
        "Move the cube onto the round white plate",
    ),
    CLICK_BELL_TASK: (
        "Press the bell",
        "Click the bell",
        "Push down the bell button",
    ),
    PRESS_BUTTON_TASK: (
        "Press the button",
        "Push down the industrial button",
        "Depress the mushroom button",
    ),
    PRESS_POWER_STRIP_TASK: (
        "Press the power strip switch",
        "Push the button on the power strip",
        "Depress the power strip power button",
    ),
    INSERT_OBJECT_TASK: (
        "Insert the object into the matching hole",
        "Pick up the object and place it into the matching container opening",
        "Align the object with the matching slot and insert it",
    ),
    BANANA_TO_PLATE_TASK: (
        "Place the banana on the plate",
        "Pick up the banana and put it on the plate",
    ),
    BANANA_PLATE_THEN_PEAR_BOWL_TASK: (
        "Place the banana on the plate, then place the pear in the bowl",
        "First put the banana on the plate, then put the pear into the bowl",
        "Move the banana to the plate and afterward place the pear in the bowl",
    ),
    STRAWBERRY_TO_PLATE_TASK: (
        "Place the strawberry on the plate",
        "Pick up the strawberry and put it on the plate",
    ),
    STRAWBERRY_TO_BOWL_TASK: (
        "Place the strawberry in the bowl",
        "Pick up the strawberry and put it into the bowl",
    ),
    PEAR_TO_PLATE_TASK: (
        "Place the pear on the plate",
        "Pick up the pear and put it on the plate",
    ),
    PEAR_TO_BOWL_TASK: (
        "Place the pear in the bowl",
        "Pick up the pear and put it into the bowl",
    ),
    PLACE_OBJECT_ON_PAPER_TASK: (
        "Place the object inside the matching white paper region",
        "Pick up the colored object and align it with the white shape",
        "Move the object completely within the matching paper outline",
    ),
    ROTATE_KNOB_TASK: (
        "Rotate the knob clockwise by 90 degrees",
        "Turn the tabletop knob 90 degrees clockwise",
        "Grip the knob and rotate it one quarter turn clockwise",
    ),
    STACK_COLORED_BLOCKS_TASK: (
        "Stack the red, green, and purple blocks in order on the white paper target",
        "Place the red block first, the green block second, and the purple block on top",
        "Build a red-green-purple tower centered on the white paper square",
    ),
    BALL_PLATE_THEN_BLOCK_PAPER_TASK: (
        "Place the ball on the plate, then place the rectangular block on the matching paper",
        "First put the ball on the plate, then align the rectangular block with the paper target",
        "Move the ball to the plate and afterward place the rectangular block inside the matching paper region",
    ),
    OPEN_CYLINDRICAL_POT_LID_TASK: (
        "Remove the cylindrical lid from the pot and place it on the table beside the pot",
        "Open the cylindrical pot by setting its lid down beside it",
        "Lift the cylindrical pot lid and place it on the tabletop next to the pot",
    ),
    OPEN_HANDLE_POT_LID_TASK: (
        "Remove the handle lid from the pot and place it on the table beside the pot",
        "Open the handle-lid pot by setting its lid down beside it",
        "Lift the pot lid by its bar handle and place it next to the pot",
    ),
    CLOSE_CYLINDRICAL_POT_LID_TASK: (
        "Pick up the cylindrical lid beside the pot and place it on the pot",
        "Close the pot with the cylindrical lid on the table",
        "Lift the cylindrical lid from the tabletop and cover the pot",
    ),
    CLOSE_HANDLE_POT_LID_TASK: (
        "Pick up the handle lid beside the pot and place it on the pot",
        "Close the pot with the handle lid on the table",
        "Lift the lid by its bar handle and cover the pot",
    ),
}


def validate_instructions(task_id: str, instructions: list[str] | tuple[str, ...]) -> list[str]:
    cleaned = [str(instruction).strip() for instruction in instructions]
    if not cleaned:
        raise ValueError(f"Task {task_id!r} requires at least one instruction")
    for instruction in cleaned:
        if not instruction:
            raise ValueError(f"Task {task_id!r} contains an empty instruction")
        if not instruction.isascii():
            raise ValueError(f"Task {task_id!r} instructions must be English ASCII text")
        if instruction.endswith((".", "?", "!")):
            raise ValueError(f"Task {task_id!r} instructions must not use terminal punctuation")
    return cleaned


def load_or_create_instructions(output_dir: Path, task_id: str) -> tuple[Path, list[str]]:
    path = output_dir / "instructions.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("task_id") != task_id:
            raise ValueError("Instruction file belongs to a different task")
        instructions = validate_instructions(task_id, payload.get("instructions", ()))
    else:
        defaults = TASK_INSTRUCTION_VARIANTS.get(task_id, (TASK_LANGUAGE[task_id],))
        instructions = validate_instructions(task_id, defaults)
        path.write_text(
            json.dumps({"task_id": task_id, "instructions": instructions}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return path, instructions


for _task_id, _instruction in TASK_LANGUAGE.items():
    validate_instructions(_task_id, (_instruction,))
