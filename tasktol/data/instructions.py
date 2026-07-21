"""Task-level natural-language instruction sets."""

from __future__ import annotations

import json
from pathlib import Path

from ..tasks.catalog import BALL_TO_PLATE_TASK, BLOCK_TO_PLATE_TASK, CYLINDER_TO_PLATE_TASK


TASK_LANGUAGE = {
    BLOCK_TO_PLATE_TASK: "Place the blue rectangular block on the round white plate",
    BALL_TO_PLATE_TASK: "Place the ball on the plate",
    CYLINDER_TO_PLATE_TASK: "Place the cylinder on the plate",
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
