"""Check visible target corners, independently of layout footprint metadata."""

import mujoco
import numpy as np
import pytest

from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import (
    ObjectLayoutRandomizer, body_planar_footprint,
)
from tasktol.simulation.randomization.table import TableRandomizer
from tasktol.simulation.scenes import (
    SceneManager, TOLERANCE_DISCRIMINATION_BOX_LYING_SCENE,
    UNSEEN_BOX_REGION_SCENE,
)


WHITE_SCENES = tuple(
    name for name in SceneManager.NAMES if name.startswith("Geometry Region -")
) + ("Paper Placement", "Ball + Paper Placement",
     TOLERANCE_DISCRIMINATION_BOX_LYING_SCENE, UNSEEN_BOX_REGION_SCENE)


def target(manager, data):
    return next(item for item in manager.layout_objects(data)
                if item.body_name.startswith("paper_decal_")
                or item.body_name == "unseen_box_white_region")


def visible_corners(model, data, item):
    # Do not use rbound, body_planar_footprint, or the recorded layout polygon.
    geom = int(item.geom_ids[0])
    x, y = model.geom_size[geom, :2]
    local = np.array(((-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)))
    return (local @ data.geom_xmat[geom].reshape(3, 3).T
            + data.geom_xpos[geom])[:, :2]


@pytest.mark.parametrize("robot", ("panda", "ur5e", "xarm7"))
@pytest.mark.parametrize("scene", WHITE_SCENES)
def test_rotated_white_region_stays_on_domain_randomized_table(robot, scene):
    model = load_scene_model(scene, robot)
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    table = model.body("work_surface").id
    table_randomizer = TableRandomizer(model.body_pos[table].copy())
    randomizer = ObjectLayoutRandomizer(model, manager)
    for seed in range(100):
        pose = table_randomizer.sample(seed)
        # Include opposite extremes, as well as independent seeded offsets.
        offset = (TableRandomizer.MAX_OFFSET_M * (1 if seed == 98 else -1)
                  if seed in (98, 99) else pose.offset)
        model.body_pos[table] = table_randomizer.center_position + offset
        manager.set_workspace_offset(data, offset)
        layout = randomizer.apply(data, seed)
        item = target(manager, data)
        corners = visible_corners(model, data, item)
        geom = randomizer._table_geom_id
        center = data.geom_xpos[geom, :2]
        half = np.abs(data.geom_xmat[geom].reshape(3, 3)[:2]) @ model.geom_size[geom]
        margin = randomizer.limits.table_edge_margin_m
        assert np.all(corners >= center - half + margin - 1e-9), (scene, seed)
        assert np.all(corners <= center + half - margin + 1e-9), (scene, seed)
        recorded = next(p for p in layout.placements if item.body_name in p.names)
        np.testing.assert_allclose(recorded.footprint.min(axis=0), corners.min(axis=0), atol=1e-12)
        np.testing.assert_allclose(recorded.footprint.max(axis=0), corners.max(axis=0), atol=1e-12)
        if seed == 3:
            first = corners.copy()
            randomizer.apply(data, seed)
            np.testing.assert_allclose(visible_corners(model, data, target(manager, data)), first, atol=1e-12)


def test_finite_plane_footprint_and_final_guard_do_not_accept_only_center():
    scene = "Geometry Region - Lying Cylinder"
    model = load_scene_model(scene, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=scene)
    randomizer = ObjectLayoutRandomizer(model, manager)
    layout = randomizer.apply(data, 3)
    item = target(manager, data)
    geom = int(item.geom_ids[0])
    assert model.geom_rbound[geom] == 0.0
    actual = visible_corners(model, data, item)
    computed = body_planar_footprint(model, data, model.body(item.body_name).id,
                                     include_visual_geoms=True)
    assert computed.shape == (4, 2)
    np.testing.assert_allclose(computed.min(axis=0), actual.min(axis=0))
    np.testing.assert_allclose(computed.max(axis=0), actual.max(axis=0))
    position = item.position.copy()
    # Centre remains inside the table; the white rectangle extends past it.
    position[0] = layout.table_bounds_xy[0, 1] - .001
    manager.set_layout_pose(data, item.body_name, position, item.quaternion)
    with pytest.raises(RuntimeError, match="White region.*beyond the tabletop"):
        randomizer._validate_initial_clearance(data, layout)
