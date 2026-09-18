"""Archived whole-stage Block optimization.

The maintained runtime currently uses single-step IPOPT only. This module is
kept for reproducibility and future reactivation, but is not part of the
active UI, benchmark, or data-collection path.
"""

from .controller import BlockSQPIK
from .objective import BlockObjective
from .types import BlockSQPDiagnostics, BlockSQPSettings, BlockStageReference

__all__ = (
    "BLOCK_SQP_MAINTAINED",
    "BlockObjective",
    "BlockSQPDiagnostics",
    "BlockSQPIK",
    "BlockSQPSettings",
    "BlockStageReference",
)

BLOCK_SQP_MAINTAINED = False
