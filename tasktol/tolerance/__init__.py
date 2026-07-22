"""Task-conditioned orientation-tolerance representation and runtime state."""

from .specification import StageTolerance, TaskTolerance
from .state import RotationalToleranceState
from .oracle import (
    PlannedTaskTolerance,
    TOLERANCE_MODE_DATASET_ORACLE,
    TOLERANCE_MODE_OFF,
    TOLERANCE_MODE_POLICY_PREDICTED,
)

__all__ = (
    "PlannedTaskTolerance",
    "RotationalToleranceState",
    "StageTolerance",
    "TaskTolerance",
    "TOLERANCE_MODE_DATASET_ORACLE",
    "TOLERANCE_MODE_OFF",
    "TOLERANCE_MODE_POLICY_PREDICTED",
)
