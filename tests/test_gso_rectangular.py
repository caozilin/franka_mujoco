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
    "rect_cracker_box": ("rect_cracker_collision", 0.03125, 1),
    "rect_fondant_box": ("rect_fondant_collision", 0.085, 1),
    "rect_ink_cartridge": ("rect_ink_collision", 0.080, 3),
    "rect_invitation_kit": ("rect_invitation_collision", 0.03125, 1),
    "rect_three_ink_pack": ("rect_three_ink_collision", 0.01875, 2),
    "rect_elderberry_box": ("rect_elderberry_collision", 0.200, 1),
}

COLLISION_HALF_SIZES = {
    "rect_cracker_collision": (0.0349, 0.0149, 0.052294),
    "rect_fondant_collision": (0.0304, 0.0118, 0.042165),
    "rect_ink_collision": (0.0380, 0.0130, 0.06415),
    "rect_ink_upper_collision": (0.0378, 0.0069, 0.0080),
    "rect_ink_tab_collision": (0.0372, 0.0015, 0.0080),
    "rect_invitation_collision": (0.0380, 0.0096, 0.049113),
    "rect_three_ink_collision": (0.0247, 0.0134, 0.03260),
    "rect_three_ink_tab_collision": (0.0093, 0.0027, 0.00363),
    "rect_elderberry_collision": (0.028566, 0.029545, 0.072553),
}


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    manager = SceneManager(model)
    assert "Rectangular objects" in manager.NAMES
    body_ids: dict[str, int] = {}
    full_extents: list[np.ndarray] = []

    for body_name, (collision_name, mass, collision_count) in OBJECTS.items():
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
        collision_geoms = geom_ids[model.geom_contype[geom_ids] != 0]
        assert mesh_geoms.size == 1
        assert collision_geoms.size == collision_count
        assert np.all(model.geom_contype[mesh_geoms] == 0)
        assert np.all(model.geom_conaffinity[mesh_geoms] == 0)

    for geom_name, expected_size in COLLISION_HALF_SIZES.items():
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        assert geom_id >= 0
        np.testing.assert_allclose(model.geom_size[geom_id], expected_size, atol=1e-6)

    aspect_ratios = [float(np.max(extent) / np.min(extent)) for extent in full_extents]
    assert min(aspect_ratios) < 3.0
    assert max(aspect_ratios) > 4.0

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
