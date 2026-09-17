"""TEMPORARILY DEPRECATED: archived Block-SQP experiment code.

This package is retained only for reproducing historical experiments. It is
not a supported planner/controller backend and must not be used by runtime,
UI, data collection, or new benchmarks. Use ``ConstrainedSQPIK`` instead.
"""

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
