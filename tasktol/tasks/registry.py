"""Scene/task registry shared by collectors and benchmark runners."""

from __future__ import annotations

from collections.abc import Callable

import mujoco

from .catalog import BLOCK_TO_PLATE_TASK
from .evaluation.pick_place import BlockToPlateEvaluator
from .evaluation.types import TaskEvaluator


_EVALUATOR_FACTORIES: dict[
    tuple[str, str],
    Callable[[mujoco.MjModel, mujoco.MjData | None], TaskEvaluator],
] = {
    ("Blocks", BLOCK_TO_PLATE_TASK): BlockToPlateEvaluator,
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
