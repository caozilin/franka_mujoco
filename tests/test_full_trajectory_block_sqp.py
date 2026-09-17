from __future__ import annotations

import numpy as np

from benchmark_full_trajectory_block_sqp_delta_q import _full_targets_and_phases
from tasktol.tasks.phases import ManipulationPhase
from tasktol.tasks.planning.types import TaskAction


def _action(dx: float, closed: bool) -> TaskAction:
    return TaskAction(
        np.array((dx, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 if closed else -1.0)),
        "test",
        "",
    )


def test_full_trajectory_keeps_gripper_dwells_and_assigns_stages() -> None:
    targets, phases = _full_targets_and_phases(
        [
            _action(0.01, False),
            _action(0.00, True),
            _action(0.00, True),
            _action(0.02, True),
            _action(0.00, True),
            _action(0.00, False),
        ],
        np.zeros(3),
        np.eye(3),
    )

    assert len(targets) == 6
    assert phases == (
        ManipulationPhase.PREGRASP,
        ManipulationPhase.GRASP,
        ManipulationPhase.GRASP,
        ManipulationPhase.POSTGRASP,
        ManipulationPhase.POSTGRASP,
        ManipulationPhase.RELEASE,
    )
    np.testing.assert_allclose(targets[-1].position, (0.03, 0.0, 0.0))
