"""Cylindrical-container assets, scene switching and dynamics checks."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from teleop.config import SCENE_PATH
from teleop.scenes import SceneManager


OBJECTS = {
    "container_tuna_can": 0.124659,
    "container_allergen_bottle": 0.075,
    "container_probiotic_bottle": 0.100,
    "container_tomato_can": 0.349,
    "container_5_htp": 0.060,
    "container_borage_gla": 0.075,
    "container_elderberry_syrup": 0.200,
    "container_pet_dophilus_powder": 0.100,
    "container_beta_glucan": 0.075,
    "container_bifidus_balance": 0.075,
}

CAP_COLLISIONS = {
    "container_allergen": (0.0267, 0.0205),
    "container_probiotic": (0.0332, 0.0248),
    "container_5_htp": (0.0266, 0.0203),
    "container_borage": (0.0311, 0.0238),
    "container_pet_dophilus": (0.0279, 0.0202),
    "container_beta_glucan": (0.0270, 0.0203),
    "container_bifidus": (0.0270, 0.0205),
}


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    manager = SceneManager(model)
    assert "Cylindrical containers" in manager.NAMES
    body_ids: dict[str, int] = {}

    for body_name, mass in OBJECTS.items():
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        assert body_id >= 0
        body_ids[body_name] = body_id
        assert np.isclose(model.body_mass[body_id], mass)
        geom_ids = np.flatnonzero(model.geom_bodyid == body_id)
        mesh_geoms = geom_ids[model.geom_dataid[geom_ids] >= 0]
        assert mesh_geoms.size == 1
        assert np.all(model.geom_contype[mesh_geoms] == 0)
        assert np.all(model.geom_conaffinity[mesh_geoms] == 0)

    for prefix, (body_radius, cap_radius) in CAP_COLLISIONS.items():
        body_geom = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_body_collision",
        )
        cap_geom = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_cap_collision",
        )
        assert body_geom >= 0 and cap_geom >= 0
        assert np.isclose(model.geom_size[body_geom, 0], body_radius)
        assert np.isclose(model.geom_size[cap_geom, 0], cap_radius)
        assert cap_radius < 0.8 * body_radius

    root = Path(SCENE_PATH).parent / "assets" / "objects"
    asset_checks = (
        (root / "gso/cylindrical_containers/allergen_free_bottle", 1.0),
        (root / "gso/cylindrical_containers/probiotic_bottle", 1.0),
        (root / "gso/cylindrical_containers/5_htp", 1.0),
        (root / "gso/cylindrical_containers/borage_gla", 1.0),
        (root / "gso/cylindrical_containers/elderberry_syrup", 1.0),
        (root / "gso/cylindrical_containers/pet_dophilus_powder", 1.0),
        (root / "gso/cylindrical_containers/beta_glucan", 1.0),
        (root / "gso/cylindrical_containers/bifidus_balance", 1.0),
        (root / "ycb/007_tuna_fish_can", 0.9),
        (root / "ycb/005_tomato_soup_can", 1.0),
    )
    for asset_dir, scale in asset_checks:
        metadata = json.loads((asset_dir / "metadata.json").read_text())
        bounds = np.asarray(metadata["mujoco_bounds_m"])
        extents = scale * (bounds[1] - bounds[0])
        # Every selected round container is narrower than the 80 mm cap limit
        # across its complete body, a stronger condition than cap-only size.
        assert max(extents[:2]) < 0.080, (asset_dir.name, extents)
        with Image.open(asset_dir / "albedo.png") as texture:
            assert max(texture.size) <= 1024

    manager.activate(data, "Cylindrical containers")
    initial = {name: data.xpos[body_id].copy() for name, body_id in body_ids.items()}
    for _ in range(1000):
        mujoco.mj_step(model, data)
    for name, body_id in body_ids.items():
        movement = data.xpos[body_id] - initial[name]
        assert np.linalg.norm(movement[:2]) < 0.006, (name, movement)
        assert abs(float(movement[2])) < 0.006, (name, movement)

    offset = np.array((0.035, -0.020, 0.012))
    manager.set_workspace_offset(data, offset)
    for name, body_id in body_ids.items():
        np.testing.assert_allclose(data.xpos[body_id], initial[name] + offset)

    manager.activate(data, "Blocks")
    for body_id in body_ids.values():
        qpos_address = model.jnt_qposadr[model.body_jntadr[body_id]]
        assert data.qpos[qpos_address] < -9.0
    print("Cylindrical-container scene and dynamics checks passed")


if __name__ == "__main__":
    main()
