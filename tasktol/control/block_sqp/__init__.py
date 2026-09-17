"""Archived block-SQP prototype; temporarily unavailable and unmaintained."""

from .controller import BlockSQPIK
from .objective import BlockObjective
from .types import BlockSQPDiagnostics, BlockSQPSettings

__all__ = (
    "BLOCK_SQP_MAINTAINED",
    "BlockObjective",
    "BlockSQPDiagnostics",
    "BlockSQPIK",
    "BlockSQPSettings",
)

BLOCK_SQP_MAINTAINED = False
