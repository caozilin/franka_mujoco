from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasktol.control.block_sqp import BlockSQPIK, BlockSQPSettings
from tasktol.control.constrained_sqp import SQPSettings
from tasktol.control.dls import TargetPose
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home


@pytest.mark.skip(reason="Block SQP is temporarily unavailable and unmaintained")
def test_direct_block_initializer_can_advance_while_still_infeasible() -> None:
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    entry_q = data.qpos[handles.qpos_ids].copy()
    targets = (
        TargetPose(position + np.array((0.03, 0.0, 0.0)), rotation),
        TargetPose(position + np.array((0.06, 0.0, 0.0)), rotation),
    )
    active = np.ones(6, dtype=bool)
    block = BlockSQPIK(
        model,
        handles,
        BlockSQPSettings(
            horizon=2,
            sqp=SQPSettings(
                max_iterations=1,
                max_time_s=float("inf"),
                max_qp_iterations=64,
                use_nullspace_reduction=True,
            ),
        ),
    )
    seed = np.repeat(entry_q[None, :], 2, axis=0)

    candidate, diagnostics = block.solve_epoch(
        data,
        targets,
        (active, active),
        (None, None),
        seed,
    )

    assert diagnostics.iteration_succeeded, diagnostics.status
    assert not np.allclose(candidate, seed)
