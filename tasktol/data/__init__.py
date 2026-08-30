"""Offline demonstration collection and dataset interchange."""

from .collector import CollectionConfig, collect_batch
from .task_sets import (
    DATASET_SCENES,
    TRAINING_DATASET_SCENES,
    TOLERANCE_DISCRIMINATION_DATASET_SCENES,
    UNSEEN_DATASET_SCENES,
    runtime_scenes_for_group,
    resolve_training_task,
    seeded_task_selection,
    task_instruction_record,
    weighted_training_plan,
)

__all__ = (
    "CollectionConfig",
    "DATASET_SCENES",
    "TRAINING_DATASET_SCENES",
    "TOLERANCE_DISCRIMINATION_DATASET_SCENES",
    "UNSEEN_DATASET_SCENES",
    "collect_batch",
    "runtime_scenes_for_group",
    "resolve_training_task",
    "seeded_task_selection",
    "task_instruction_record",
    "weighted_training_plan",
)
