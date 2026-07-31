"""Finite-horizon full-space SQP for coordinated Cartesian action blocks."""

from .controller import BlockSQPIK
from .types import (
    BLOCK_POSITION_TOLERANCE_M,
    BLOCK_ROTATION_TOLERANCE_RAD,
    BLOCK_STEP_TOLERANCE_RAD,
    BlockSQPDiagnostics,
    BlockSQPSettings,
)

__all__ = (
    "BLOCK_POSITION_TOLERANCE_M",
    "BLOCK_ROTATION_TOLERANCE_RAD",
    "BLOCK_STEP_TOLERANCE_RAD",
    "BlockSQPIK",
    "BlockSQPDiagnostics",
    "BlockSQPSettings",
)
