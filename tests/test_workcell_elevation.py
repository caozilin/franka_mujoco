from __future__ import annotations

import mujoco
import numpy as np

from tasktol.config import WORKCELL_ELEVATION_M
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.scenes import SceneManager
from tasktol.simulation.randomization.table import TableRandomizer


def run_checks() -> None:
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene="Blocks")
    manager.activate(data, "Blocks")

    link0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link0")
    table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    legs = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table_leg_structure")
    block = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_tall_block")
    front = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
    side = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "table_side_view")
    assert min(link0, table, legs, block, front, side) >= 0

    assert np.isclose(data.xpos[link0, 2], WORKCELL_ELEVATION_M)
    assert np.isclose(data.xpos[table, 2], 0.75)
    assert np.isclose(data.xpos[block, 2], 0.82)
    assert np.isclose(model.cam_pos[front, 2], 1.40)
    assert np.isclose(model.cam_pos[side, 2], 1.42)
    assert np.isclose(ee_pose(data, handles)[0][2], 0.4868820523 + WORKCELL_ELEVATION_M, atol=1e-7)

    # The leg assembly is parented to the randomized table, while scene
    # objects receive the same domain offset through SceneManager.
    randomized = TableRandomizer(model.body_pos[table]).sample(7)
    model.body_pos[table] = randomized.position
    manager.set_workspace_offset(data, randomized.offset)
    mujoco.mj_forward(model, data)
    assert np.allclose(data.xpos[legs], randomized.offset, atol=1e-12)
    assert np.allclose(data.xpos[block], np.array((0.59, 0.12, 0.82)) + randomized.offset)


if __name__ == "__main__":
    run_checks()
    print("Raised workcell geometry checks passed")
