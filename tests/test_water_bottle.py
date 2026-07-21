"""Regression checks for the interactive 550 mL water-bottle asset."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.config import SCENE_PATH, WORKCELL_ELEVATION_M
from tasktol.simulation.scenes import SceneManager


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    manager = SceneManager(model)
    names_and_masses = {
        "water_nongfu_550": 0.56,
        "water_cestbon_555": 0.565,
        "water_ganten_570": 0.58,
        "water_nongfu_550_bare": 0.56,
        "water_cestbon_555_bare": 0.565,
        "water_ganten_570_bare": 0.58,
    }
    body_ids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in names_and_masses
    }
    assert all(body_id >= 0 for body_id in body_ids.values())
    assert "Water bottles" in manager.NAMES
    for name, mass in names_and_masses.items():
        assert np.isclose(model.body_mass[body_ids[name]], mass)

    manager.activate(data, "Water bottles")
    for _ in range(500):
        mujoco.mj_step(model, data)
    # Its generated shell starts at local Z=0, so the settled body origin
    # remains on the elevated tabletop within contact tolerance.
    expected_z = 0.275 + WORKCELL_ELEVATION_M
    assert all(abs(float(data.xpos[body_id, 2]) - expected_z) < 0.002 for body_id in body_ids.values())

    manager.activate(data, "Blocks")
    for body_id in body_ids.values():
        assert data.qpos[model.jnt_qposadr[model.body_jntadr[body_id]],] < -9.0
    print("Water-bottle asset and scene switching checks passed")


if __name__ == "__main__":
    main()
