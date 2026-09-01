"""End-to-end SQP regression test for the zero-tolerance collapse.

The counterfactual search reports a zero signed bound when every
discrete angle (down to 10 deg) fails.  ``RotationalToleranceState.task()``
used to return a FLAT_RANGE with ``lower == upper == 0``; the SQP then
emitted two linearly dependent hard inequalities, the active-set QP
rejected the second row with ``dependent violated constraint``, and the
controller returned ``feasible=False`` without producing a joint target.
The fix in ``task()`` collapses the task to a strict Specific goal
whenever both signed limits are zero, so the SQP path now produces a
feasible reference even with the mask enabled.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tasktol.control.constrained_sqp import ConstrainedSQPIK, SQPSettings
from tasktol.control.dls import TargetPose
from tasktol.control.ranged_ik.types import TaskKind
from tasktol.geometry import rotation_matrix, rotation_tolerance_coordinates
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.tolerance.state import RotationalToleranceState


def test_sqp_with_zero_signed_tolerance_is_feasible() -> None:
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    sqp = ConstrainedSQPIK(
        model, handles, SQPSettings(max_iterations=10, max_time_s=0.5),
    )
    frame = rotation_matrix(np.array((0.1, -0.2, 0.3)))
    state = RotationalToleranceState(target=frame, frame=frame)
    state.ranged[:] = True
    # Reproduce the post-counterfactual state: every discrete angle
    # failed, so the signed bounds collapse to zero on both sides.
    state.configure_stage(
        0, frame, frame, limits=np.zeros(3),
        negative_limits=np.zeros(3),
        positive_limits=np.zeros(3),
    )
    position, rotation = ee_pose(data, handles)
    nominal_coordinates = rotation_tolerance_coordinates(
        rotation, state.target, state.frame,
    )
    for axis in range(3, 6):
        task = state.task(axis - 3, rotation)
        assert task.kind is TaskKind.SPECIFIC
        assert np.isclose(task.goal, nominal_coordinates[axis - 3])
        sqp.set_axis_task(axis, task)
    target = TargetPose(position=position, rotation=rotation)
    active_dofs = np.array([True] * 6, dtype=bool)
    joint, diagnostics = sqp.solve(data, target, active_dofs, frame)
    assert diagnostics.feasible, (
        f"SQP must remain feasible when bilateral tolerance collapses to 0; "
        f"got status={diagnostics.status!r} "
        f"rotation_residual={diagnostics.strict_rotation_residual:.3e}"
    )
    assert "dependent violated constraint" not in diagnostics.status
    assert np.all(np.isfinite(joint))
    print(
        f"[OK] SQP feasible with zero bilateral tolerance: "
        f"status={diagnostics.status!r} iter={diagnostics.iterations} "
        f"rot_residual={diagnostics.strict_rotation_residual:.3e}",
    )


def test_sqp_user_mask_intact_after_zero_collapse() -> None:
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    state = RotationalToleranceState(
        target=rotation_matrix(np.zeros(3)),
        frame=rotation_matrix(np.zeros(3)),
    )
    state.ranged[:] = True
    state.configure_stage(
        0, state.target, state.frame, limits=np.zeros(3),
        negative_limits=np.zeros(3),
        positive_limits=np.zeros(3),
    )
    # The user-supplied mask must be preserved so downstream telemetry
    # (DLS active_dofs, projection, release) keeps its meaning.
    assert state.ranged[0] and state.ranged[1] and state.ranged[2]
    print("[OK] ranged mask preserved when tolerance collapses")


if __name__ == "__main__":
    test_sqp_with_zero_signed_tolerance_is_feasible()
    test_sqp_user_mask_intact_after_zero_collapse()
    print("All SQP zero-tolerance collapse checks passed")
