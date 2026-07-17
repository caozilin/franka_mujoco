"""Rectangular GSO assets, grasp geometry, scene switching and dynamics checks."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from teleop.config import SCENE_PATH
from teleop.scenes import SceneManager


OBJECTS = {
    "rect_cardboard_package": ("rect_cardboard_collision", 0.200),
    "rect_cracker_box": ("rect_cracker_collision", 0.250),
    "rect_fondant_box": ("rect_fondant_collision", 0.680),
    "rect_sponge_pack": ("rect_sponge_collision", 0.080),
    "rect_ink_cartridge": ("rect_ink_collision", 0.080),
    "rect_invitation_kit": ("rect_invitation_collision", 0.250),
    "rect_three_ink_pack": ("rect_three_ink_collision", 0.150),
    "rect_elderberry_box": ("rect_elderberry_collision", 0.200),
}


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    manager = SceneManager(model)
    assert "Rectangular objects" in manager.NAMES
    body_ids: dict[str, int] = {}
    full_extents: list[np.ndarray] = []

    for body_name, (collision_name, mass) in OBJECTS.items():
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        collision_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, collision_name)
        assert body_id >= 0 and collision_id >= 0
        body_ids[body_name] = body_id
        assert np.isclose(model.body_mass[body_id], mass)
        assert model.geom_type[collision_id] == mujoco.mjtGeom.mjGEOM_BOX
        extent = 2.0 * model.geom_size[collision_id]
        full_extents.append(extent)
        # At least one orthogonal grasp direction fits within the 80 mm opening.
        assert np.min(extent) < 0.080, (body_name, extent)
        geom_ids = np.flatnonzero(model.geom_bodyid == body_id)
        mesh_geoms = geom_ids[model.geom_dataid[geom_ids] >= 0]
        assert mesh_geoms.size == 1
        assert np.all(model.geom_contype[mesh_geoms] == 0)
        assert np.all(model.geom_conaffinity[mesh_geoms] == 0)

    aspect_ratios = [float(np.max(extent) / np.min(extent)) for extent in full_extents]
    assert min(aspect_ratios) < 3.0
    assert max(aspect_ratios) > 8.0

    root = Path(SCENE_PATH).parent / "assets" / "objects" / "gso"
    for asset_dir in (root / "rectangular_prisms").iterdir():
        if not asset_dir.is_dir():
            continue
        metadata = json.loads((asset_dir / "metadata.json").read_text())
        bounds = np.asarray(metadata["mujoco_bounds_m"])
        assert np.all(bounds[1] > bounds[0])
        with Image.open(asset_dir / "albedo.png") as texture:
            assert max(texture.size) <= 1024

    manager.activate(data, "Rectangular objects")
    initial = {name: data.xpos[body_id].copy() for name, body_id in body_ids.items()}
    for _ in range(1000):
        mujoco.mj_step(model, data)
    for name, body_id in body_ids.items():
        movement = data.xpos[body_id] - initial[name]
        assert np.linalg.norm(movement[:2]) < 0.006, (name, movement)
        assert abs(float(movement[2])) < 0.006, (name, movement)

    manager.activate(data, "Blocks")
    for body_id in body_ids.values():
        qpos_address = model.jnt_qposadr[model.body_jntadr[body_id]]
        assert data.qpos[qpos_address] < -9.0
    print("Rectangular-object scene and dynamics checks passed")


if __name__ == "__main__":
    main()
