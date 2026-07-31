"""Disposable plastic and paper cup assets and dynamics checks."""

from __future__ import annotations

import mujoco
import numpy as np
import trimesh

from tasktol.config import PROJECT_ROOT
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.scenes import SceneManager


ALL_CUPS = {
    "ycb_cup_small": (0.013, 1.00),
    "ycb_cup_medium": (0.019, 1.00),
    "ycb_cup_large": (0.035, 1.00),
    "disposable_plastic_cup": (0.012, 0.30),
    "disposable_paper_cup": (0.010, 1.00),
}
MESH_SPECS = {
    "ycb_cup_small.obj": (0.0615, 0.0285, 0.0012),
    "ycb_cup_medium.obj": (0.0690, 0.0353, 0.0014),
    "ycb_cup_large.obj": (0.0755, 0.0490, 0.0017),
    "plastic_cup.obj": (0.1050, 0.0386, 0.0010),
    "paper_cup.obj": (0.1000, 0.0450, 0.0011),
}


def _body_geoms(model: mujoco.MjModel, body_name: str) -> np.ndarray:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    assert body_id >= 0
    return np.flatnonzero(model.geom_bodyid == body_id)


def test_all_cups_use_mesh_visuals_and_open_shell_collisions() -> None:
    model = load_scene_model("Cups")
    data = mujoco.MjData(model)
    SceneManager(model, loaded_scene="Cups").activate(data, "Cups")
    for body_name, (expected_mass, expected_alpha) in ALL_CUPS.items():
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        assert np.isclose(model.body_mass[body_id], expected_mass)

        geom_ids = _body_geoms(model, body_name)
        visual_ids = geom_ids[model.geom_type[geom_ids] == mujoco.mjtGeom.mjGEOM_MESH]
        collision_ids = geom_ids[model.geom_type[geom_ids] != mujoco.mjtGeom.mjGEOM_MESH]
        assert visual_ids.size == 1
        assert collision_ids.size == 17  # bottom plus two eight-sided wall rings
        np.testing.assert_allclose(
            model.geom_friction[collision_ids],
            np.tile((0.32, 0.003, 0.0005), (collision_ids.size, 1)),
        )
        assert np.all(model.geom_priority[collision_ids] == 2)
        assert np.all(model.geom_contype[visual_ids] == 0)
        assert np.all(model.geom_conaffinity[visual_ids] == 0)
        material_id = int(model.geom_matid[visual_ids[0]])
        assert material_id >= 0
        assert np.isclose(model.mat_rgba[material_id, 3], expected_alpha)

        # Only the thin bottom disc intersects the central axis; the wall
        # boxes remain off-axis so the simulated cup interior is not filled.
        wall_ids = collision_ids[model.geom_type[collision_ids] == mujoco.mjtGeom.mjGEOM_BOX]
        assert wall_ids.size == 16
        assert np.all(np.linalg.norm(model.geom_pos[wall_ids, :2], axis=1) > 0.02)


def test_all_cup_meshes_have_plain_open_rims() -> None:
    asset_dir = PROJECT_ROOT / "assets" / "objects" / "disposable_cups"
    for filename, (height, top_radius, wall_thickness) in MESH_SPECS.items():
        mesh = trimesh.load(asset_dir / filename, force="mesh", process=False)
        top_mask = np.isclose(mesh.vertices[:, 2], height, atol=1e-7)
        top_radii = np.linalg.norm(mesh.vertices[top_mask, :2], axis=1)
        unique_radii = np.unique(np.round(top_radii, decimals=7))
        np.testing.assert_allclose(
            unique_radii,
            (top_radius - wall_thickness, top_radius),
            atol=1e-7,
        )

        # Top-facing triangles must stay in the narrow annulus. A lid would
        # introduce top triangles whose centroids enter the cup opening.
        face_z = mesh.vertices[mesh.faces, 2]
        rim_faces = mesh.faces[np.all(np.isclose(face_z, height, atol=1e-7), axis=1)]
        assert rim_faces.size > 0
        rim_centroid_radii = np.linalg.norm(
            mesh.vertices[rim_faces].mean(axis=1)[:, :2], axis=1,
        )
        assert np.min(rim_centroid_radii) > top_radius - 1.1 * wall_thickness


def test_disposable_cups_settle_upright() -> None:
    model = load_scene_model("Cups")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene="Cups")
    manager.activate(data, "Cups")
    body_ids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in ALL_CUPS
    }
    initial = {name: data.xpos[body_id].copy() for name, body_id in body_ids.items()}
    for _ in range(750):
        mujoco.mj_step(model, data)
    for name, body_id in body_ids.items():
        movement = data.xpos[body_id] - initial[name]
        assert np.linalg.norm(movement[:2]) < 0.008
        assert abs(float(movement[2])) < 0.008
        assert data.xmat[body_id].reshape(3, 3)[2, 2] > 0.98
