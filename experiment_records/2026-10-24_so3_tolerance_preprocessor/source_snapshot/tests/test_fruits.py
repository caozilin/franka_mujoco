"""Geometry, dynamics and scene-switching checks for common fruit assets."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.config import SCENE_PATH
from tasktol.simulation.scenes import SceneManager


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    manager = SceneManager(model)
    names_and_masses = {
        "fruit_banana": 0.066,
        "fruit_strawberry": 0.018,
        "fruit_apple": 0.068,
        "fruit_lemon": 0.029,
        "fruit_peach": 0.033,
        "fruit_pear": 0.049,
        "fruit_orange": 0.047,
        "fruit_plum": 0.025,
    }
    body_ids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in names_and_masses
    }
    assert all(body_id >= 0 for body_id in body_ids.values())
    assert "Fruits" in manager.NAMES
    for name, mass in names_and_masses.items():
        assert np.isclose(model.body_mass[body_ids[name]], mass)
        visual_geom_ids = np.flatnonzero(model.geom_bodyid == body_ids[name])
        assert np.any(model.geom_dataid[visual_geom_ids] >= 0)
        assert np.all(model.geom_contype[visual_geom_ids][model.geom_dataid[visual_geom_ids] >= 0] == 0)

    manager.activate(data, "Fruits")
    initial_positions = {
        name: data.xpos[body_id].copy()
        for name, body_id in body_ids.items()
    }
    workspace_offset = np.array((0.035, -0.025, 0.018))
    manager.set_workspace_offset(data, workspace_offset)
    for name, body_id in body_ids.items():
        np.testing.assert_allclose(data.xpos[body_id], initial_positions[name] + workspace_offset)
    manager.set_workspace_offset(data, np.zeros(3))

    for _ in range(750):
        mujoco.mj_step(model, data)
    for name, body_id in body_ids.items():
        movement = data.xpos[body_id] - initial_positions[name]
        assert np.linalg.norm(movement[:2]) < 0.006
        assert abs(float(movement[2])) < 0.006

    manager.activate(data, "Blocks")
    for body_id in body_ids.values():
        qpos_address = model.jnt_qposadr[model.body_jntadr[body_id]]
        assert data.qpos[qpos_address] < -9.0
    print("Fruit asset dynamics and scene-switching checks passed")


if __name__ == "__main__":
    main()
