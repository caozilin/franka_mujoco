"""Regression checks for the interactive 550 mL water-bottle asset."""

from __future__ import annotations

import mujoco
import numpy as np

from teleop.config import SCENE_PATH
from teleop.scenes import SceneManager


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    manager = SceneManager(model)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_water_bottle")
    assert body_id >= 0
    assert "Water bottle" in manager.NAMES
    assert np.isclose(model.body_mass[body_id], 0.56)

    manager.activate(data, "Water bottle")
    for _ in range(500):
        mujoco.mj_step(model, data)
    # Its generated shell starts at local Z=0, so the settled body origin
    # should remain on the 0.275 m tabletop within contact tolerance.
    assert abs(float(data.xpos[body_id, 2]) - 0.275) < 0.002

    manager.activate(data, "Blocks")
    assert data.qpos[model.jnt_qposadr[model.body_jntadr[body_id]],] < -9.0
    print("Water-bottle asset and scene switching checks passed")


if __name__ == "__main__":
    main()
