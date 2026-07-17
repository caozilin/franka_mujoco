"""RoboCasa paired saucepan assets, subtree switching and dynamics checks."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from teleop.config import SCENE_PATH
from teleop.scenes import SceneManager


PAIR_IDS = ("002", "003", "004", "006", "008", "013")


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    manager = SceneManager(model)
    assert "RoboCasa saucepans" in manager.NAMES
    body_ids: dict[str, int] = {}

    for pair_id in PAIR_IDS:
        for kind, expected_mass in (("saucepan", 0.180), ("lid", 0.060)):
            body_name = f"robocasa_{kind}_{pair_id}"
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            assert body_id >= 0
            body_ids[body_name] = body_id
            assert np.isclose(model.body_mass[body_id], expected_mass)
            joint_id = int(model.body_jntadr[body_id])
            assert joint_id >= 0
            assert model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE
            geom_ids = manager._geoms[body_name]
            assert geom_ids.size > 1
            collision_geoms = geom_ids[model.geom_contype[geom_ids] != 0]
            visual_geoms = geom_ids[
                (model.geom_contype[geom_ids] == 0) & (model.geom_group[geom_ids] == 1)
            ]
            assert collision_geoms.size >= 8
            assert visual_geoms.size >= 1

    root = Path(SCENE_PATH).parent / "assets/objects/robocasa/saucepans"
    assert sorted(path.name for path in root.iterdir() if path.is_dir()) == [
        f"Saucepan{pair_id}" for pair_id in PAIR_IDS
    ]
    for pair_id in PAIR_IDS:
        directory = root / f"Saucepan{pair_id}"
        assert (directory / "model.xml").is_file()
        assert (directory / f"Saucepan{pair_id}_Lid/model.xml").is_file()

    manager.activate(data, "RoboCasa saucepans")
    initial = {name: data.xpos[body_id].copy() for name, body_id in body_ids.items()}
    for _ in range(1000):
        mujoco.mj_step(model, data)
    for name, body_id in body_ids.items():
        movement = data.xpos[body_id] - initial[name]
        assert np.linalg.norm(movement[:2]) < 0.012, (name, movement)
        assert abs(float(movement[2])) < 0.012, (name, movement)
    for pair_id in PAIR_IDS:
        pot = data.xpos[body_ids[f"robocasa_saucepan_{pair_id}"]]
        lid = data.xpos[body_ids[f"robocasa_lid_{pair_id}"]]
        assert np.linalg.norm(lid[:2] - pot[:2]) < 0.012, (pair_id, pot, lid)

    manager.activate(data, "Blocks")
    for body_name, body_id in body_ids.items():
        qpos_address = model.jnt_qposadr[model.body_jntadr[body_id]]
        assert data.qpos[qpos_address] < -9.0
        geom_ids = manager._geoms[body_name]
        assert np.all(model.geom_contype[geom_ids] == 0)
        assert np.all(model.geom_rgba[geom_ids, 3] == 0.0)
    print("RoboCasa saucepan-pair scene and dynamics checks passed")


if __name__ == "__main__":
    main()
