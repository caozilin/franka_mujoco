"""Regression test for the zero-tolerance degenerate constraint.

The counterfactual search collapses a signed bound to 0 when every
discrete angle (including the lowest 10 deg) fails.  The previous
``RotationalToleranceState.task()`` returned a FLAT_RANGE with
``lower == upper == 0``, which made the SQP controller emit two linearly
dependent hard inequalities (``value >= 0`` and ``-value >= 0``).  The
active-set QP solver correctly classified the second row as dependent
and returned ``success=False``, so the SQP stalled.  The fix collapses
the task to a strict Specific goal in ``task()`` whenever the signed
limits on both sides are zero, restoring feasible SQP behaviour while
leaving the user-supplied ``self.ranged[axis]`` intact.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tasktol.control.ranged_ik.types import TaskKind
from tasktol.geometry import rotation_matrix
from tasktol.tolerance.state import RotationalToleranceState


def test_zero_tolerance_collapses_to_specific() -> None:
    frame = rotation_matrix(np.array((0.1, -0.2, 0.3)))
    state = RotationalToleranceState(target=frame, frame=frame)
    state.ranged[:] = True
    # Configure stage with zero signed bounds on every axis.  This is the
    # exact path used by the counterfactual runner when every discrete
    # candidate (10/20/30 deg) fails.
    state.configure_stage(
        0, frame, frame, limits=np.zeros(3),
        negative_limits=np.zeros(3),
        positive_limits=np.zeros(3),
    )
    for axis in range(3):
        task = state.task(axis, frame)
        assert task.kind is TaskKind.SPECIFIC, (
            f"axis {axis}: expected SPECIFIC collapse, got {task.kind}"
        )
        assert task.goal == 0.0
    print("[OK] zero bilateral tolerance collapses to SPECIFIC for all axes")


def test_signed_zero_with_other_axes_intact() -> None:
    frame = rotation_matrix(np.array((0.1, -0.2, 0.3)))
    state = RotationalToleranceState(target=frame, frame=frame)
    state.ranged[:] = True
    # Only the X axis failed every discrete angle; Y and Z keep 10 deg.
    state.configure_stage(
        0, frame, frame, limits=np.radians((10.0, 10.0, 10.0)),
        negative_limits=np.radians((0.0, 10.0, 10.0)),
        positive_limits=np.radians((0.0, 10.0, 10.0)),
    )
    assert state.task(0, frame).kind is TaskKind.SPECIFIC
    assert state.task(1, frame).kind is TaskKind.FLAT_RANGE
    assert state.task(2, frame).kind is TaskKind.FLAT_RANGE
    print("[OK] mixed signed bounds keep FLAT_RANGE for non-zero axes")


def test_one_sided_zero_still_ranged() -> None:
    """A single-sided zero is a legitimate one-sided tolerance and must NOT
    collapse to SPECIFIC."""
    frame = rotation_matrix(np.array((0.0, 0.0, 0.0)))
    state = RotationalToleranceState(target=frame, frame=frame)
    state.ranged[:] = True
    # Y axis has only a positive 10 deg bound; negative side is 0.
    state.configure_stage(
        0, frame, frame, limits=np.radians((10.0, 10.0, 10.0)),
        negative_limits=np.radians((10.0, 0.0, 10.0)),
        positive_limits=np.radians((10.0, 10.0, 10.0)),
    )
    assert state.task(0, frame).kind is TaskKind.FLAT_RANGE
    assert state.task(1, frame).kind is TaskKind.FLAT_RANGE
    assert state.task(2, frame).kind is TaskKind.FLAT_RANGE
    print("[OK] one-sided zero keeps FLAT_RANGE")


def test_nonzero_tolerance_unchanged() -> None:
    frame = rotation_matrix(np.array((0.1, -0.2, 0.3)))
    state = RotationalToleranceState(target=frame, frame=frame)
    state.ranged[:] = True
    state.configure_stage(
        0, frame, frame, limits=np.radians((12.0, 18.0, 27.0)),
    )
    for axis in range(3):
        task = state.task(axis, frame)
        assert task.kind is TaskKind.FLAT_RANGE
    print("[OK] non-zero signed limits still produce FLAT_RANGE")


def test_user_mask_intact_after_collapse() -> None:
    """The fix should leave ``self.ranged`` untouched; the collapse is a
    task-level concern only, not a state mutation."""
    frame = rotation_matrix(np.array((0.1, -0.2, 0.3)))
    state = RotationalToleranceState(target=frame, frame=frame)
    state.ranged[:] = True
    state.configure_stage(
        0, frame, frame, limits=np.zeros(3),
        negative_limits=np.zeros(3),
        positive_limits=np.zeros(3),
    )
    assert state.ranged[0] and state.ranged[1] and state.ranged[2]
    assert state.task(0, frame).kind is TaskKind.SPECIFIC
    assert state.ranged[0]
    print("[OK] user-supplied ranged mask is preserved across collapse")


if __name__ == "__main__":
    test_zero_tolerance_collapses_to_specific()
    test_signed_zero_with_other_axes_intact()
    test_one_sided_zero_still_ranged()
    test_nonzero_tolerance_unchanged()
    test_user_mask_intact_after_collapse()
    print("All zero-tolerance collapse checks passed")
