"""Selected YCB household-object scene, dynamics and texture checks."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from tasktol.config import SCENE_PATH
from tasktol.simulation.scenes import SceneManager


SCENES = {
    "Packaged food": {
        "ycb_master_chef_can": 0.05175,
        "ycb_cracker_box": 0.051375,
        "ycb_sugar_box": 0.06425,
    },
    "Tableware": {
        "ycb_bowl_white": 0.147,
        "ycb_bowl_red": 0.147,
        "ycb_mug_white": 0.118,
        "ycb_mug_red": 0.118,
        "ycb_plate_white": 0.279,
        "ycb_plate_red": 0.279,
    },
    "Screwdrivers": {
        "ycb_phillips_screwdriver": 0.097,
        "ycb_flat_screwdriver": 0.0984,
    },
    "Sports balls": {
        "ycb_baseball": 0.148,
        "ycb_tennis_ball": 0.058,
        "ycb_golf_ball": 0.046,
    },
    "Cups": {
        "ycb_cup_small": 0.013,
        "ycb_cup_medium": 0.019,
        "ycb_cup_large": 0.035,
        "disposable_plastic_cup": 0.012,
        "disposable_paper_cup": 0.010,
    },
}

SCALED_PACKAGE_COLLISION_EXTENTS = {
    "ycb_master_chef_can": (0.050, 0.050, 0.070),
    "ycb_cracker_box": (0.035, 0.081, 0.106),
    "ycb_sugar_box": (0.024, 0.046, 0.087),
}


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    manager = SceneManager(model)
    all_names = {name for objects in SCENES.values() for name in objects}
    body_ids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in all_names
    }
    assert all(body_id >= 0 for body_id in body_ids.values())

    for scene_name, objects in SCENES.items():
        assert scene_name in manager.NAMES
        for name, mass in objects.items():
            body_id = body_ids[name]
            assert np.isclose(model.body_mass[body_id], mass)
            geom_ids = np.flatnonzero(model.geom_bodyid == body_id)
            mesh_geoms = geom_ids[model.geom_dataid[geom_ids] >= 0]
            assert mesh_geoms.size == 1
            assert np.all(model.geom_contype[mesh_geoms] == 0)
            assert np.all(model.geom_conaffinity[mesh_geoms] == 0)

            if name in SCALED_PACKAGE_COLLISION_EXTENTS:
                collision_geom = geom_ids[model.geom_dataid[geom_ids] < 0][0]
                size = model.geom_size[collision_geom]
                if model.geom_type[collision_geom] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    extents = (2.0 * size[0], 2.0 * size[0], 2.0 * size[1])
                else:
                    extents = 2.0 * size[:3]
                np.testing.assert_allclose(
                    extents, SCALED_PACKAGE_COLLISION_EXTENTS[name], atol=1e-12,
                )

        manager.activate(data, scene_name)
        initial = {name: data.xpos[body_ids[name]].copy() for name in objects}
        for _ in range(750):
            mujoco.mj_step(model, data)
        for name in objects:
            movement = data.xpos[body_ids[name]] - initial[name]
            assert np.linalg.norm(movement[:2]) < 0.008, (scene_name, name, movement)
            assert abs(float(movement[2])) < 0.008, (scene_name, name, movement)

        inactive = next(name for name in all_names if name not in objects)
        inactive_body = body_ids[inactive]
        qpos_address = model.jnt_qposadr[model.body_jntadr[inactive_body]]
        assert data.qpos[qpos_address] < -9.0

    manager.activate(data, "Packaged food")
    before = data.xpos[body_ids["ycb_master_chef_can"]].copy()
    offset = np.array((0.025, -0.035, 0.016))
    manager.set_workspace_offset(data, offset)
    np.testing.assert_allclose(
        data.xpos[body_ids["ycb_master_chef_can"]], before + offset,
    )

    asset_root = Path(SCENE_PATH).parent / "assets" / "objects" / "ycb"
    texture_paths = list(asset_root.glob("*/albedo*.png"))
    assert len(texture_paths) >= 28
    for texture_path in texture_paths:
        with Image.open(texture_path) as texture:
            assert max(texture.size) <= 1024, (texture_path, texture.size)
    print("Selected YCB object scenes and dynamics checks passed")


if __name__ == "__main__":
    main()
