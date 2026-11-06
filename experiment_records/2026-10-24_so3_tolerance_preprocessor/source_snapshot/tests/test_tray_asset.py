"""Reference tray geometry, registration and container collision checks."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import body_planar_footprint
from tasktol.simulation.scenes import SceneManager


SCENE = "Trays"
BODY = "tray_khaki_medium"


def _id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    result = mujoco.mj_name2id(model, kind, name)
    assert result >= 0, name
    return result


def test_reference_tray_has_measured_outer_and_inner_dimensions() -> None:
    model = load_scene_model(SCENE)
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)

    body_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, BODY)
    visual_id = _id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{BODY}_visual")
    mesh_id = int(model.geom_dataid[visual_id])
    start = int(model.mesh_vertadr[mesh_id])
    vertices = model.mesh_vert[start:start + int(model.mesh_vertnum[mesh_id])]
    # MuJoCo recentres mesh vertices on their principal axes and stores the
    # inverse transform on the geom.  Measure the authored/world orientation.
    rotation = data.geom_xmat[visual_id].reshape(3, 3)
    oriented_vertices = vertices @ rotation.T
    np.testing.assert_allclose(
        np.ptp(oriented_vertices, axis=0), (0.310, 0.230, 0.020), atol=1e-6,
    )
    assert model.geom_contype[visual_id] == 0
    assert model.geom_conaffinity[visual_id] == 0

    interior_id = _id(
        model, mujoco.mjtObj.mjOBJ_SITE, f"{BODY}_interior_site",
    )
    np.testing.assert_allclose(2.0 * model.site_size[interior_id, :2], (0.280, 0.200))

    footprint = body_planar_footprint(model, data, body_id)
    np.testing.assert_allclose(np.ptp(footprint, axis=0), (0.310, 0.230), atol=1e-6)


def test_reference_tray_is_a_registered_fixed_receptacle() -> None:
    assert SCENE in SceneManager.UI_NAMES
    assert SceneManager.body_names(SCENE) == (BODY,)

    model = load_scene_model(SCENE)
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)
    assert manager.active_body_names == (BODY,)

    body_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, BODY)
    assert model.body_jntnum[body_id] == 0
    bottom_id = _id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{BODY}_bottom")
    assert model.geom_contype[bottom_id] != 0
    assert model.geom_conaffinity[bottom_id] != 0
