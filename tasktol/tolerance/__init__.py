"""Task-conditioned orientation-tolerance representation and runtime state."""

from .specification import StageTolerance, TaskTolerance
from .state import (
    ORIENTATION_REFERENCE_BASELINE,
    ORIENTATION_REFERENCE_MODES,
    ORIENTATION_REFERENCE_PRE_SQP,
    RotationalToleranceState,
    PreSQPReferenceState,
    project_pre_sqp_reference,
    PreSQPReferenceDiagnostics,
)
from .projection import projected_release_target, stage_handoff_target
from .oracle import (
    PlannedSubtaskTolerance,
    PlannedTaskTolerance,
    TOLERANCE_MODE_DATASET_ORACLE,
    TOLERANCE_MODE_OFF,
    TOLERANCE_MODE_POLICY_PREDICTED,
)
from .annotations import (
    POT_LID_STAGE_ROTATION_MASKS,
    LYING_CYLINDER_STAGE_ROTATION_MASKS,
    active_pot_lid_stage_rotation_masks,
    lying_cylinder_stage_rotation_masks,
    pot_lid_stage_rotation_masks,
)
from .context import (
    ResolvedStageTolerance,
    ResolvedSubtaskTolerance,
    ResolvedTaskTolerance,
    declared_stage_rotation_masks,
    effective_rotation_specific_axes,
    resolve_task_tolerance_context,
)
from .release_state import RotationReleaseCandidate, RotationReleaseState
from .frame import ToleranceFrameEMA

__all__ = (
    "PlannedTaskTolerance",
    "PlannedSubtaskTolerance",
    "RotationalToleranceState",
    "PreSQPReferenceState",
    "project_pre_sqp_reference",
    "PreSQPReferenceDiagnostics",
    "projected_release_target",
    "stage_handoff_target",
    "ORIENTATION_REFERENCE_BASELINE",
    "ORIENTATION_REFERENCE_PRE_SQP",
    "ORIENTATION_REFERENCE_MODES",
    "StageTolerance",
    "TaskTolerance",
    "TOLERANCE_MODE_DATASET_ORACLE",
    "TOLERANCE_MODE_OFF",
    "TOLERANCE_MODE_POLICY_PREDICTED",
    "POT_LID_STAGE_ROTATION_MASKS",
    "LYING_CYLINDER_STAGE_ROTATION_MASKS",
    "active_pot_lid_stage_rotation_masks",
    "lying_cylinder_stage_rotation_masks",
    "pot_lid_stage_rotation_masks",
    "ResolvedStageTolerance",
    "ResolvedSubtaskTolerance",
    "ResolvedTaskTolerance",
    "declared_stage_rotation_masks",
    "effective_rotation_specific_axes",
    "resolve_task_tolerance_context",
    "RotationReleaseCandidate",
    "RotationReleaseState",
    "ToleranceFrameEMA",
)
