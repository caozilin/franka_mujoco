"""Both glass/wood lids share physical geometry and semantic grasp markers."""
import mujoco
import numpy as np
import pytest
from assets.objects.pot_lids.build_handles import (
    ROOT, bridge, BRIDGE_SCALE, BRIDGE_MOUNT_Z, BRIDGE_BASE_MASS,
    BRIDGE_BAR_CENTER_Z, BRIDGE_BAR_HALF_SIZE,
)

from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.nominal_plan_table import selection_identity
from tasktol.tasks.catalog import CLOSE_HANDLE_POT_LID_TASK


@pytest.mark.parametrize("scene,prefix,radius,mass", (
    ("Open Cylindrical Pot Lid", "teleop_pot_lid", .09167, .08704),
    ("Open Handle Pot Lid", "teleop_pot_lift_lid", .0824,
     .06656 + .03028 * BRIDGE_SCALE**3 + BRIDGE_BASE_MASS),
))
def test_glass_is_transparent_without_an_opaque_disk_behind_it(scene, prefix, radius, mass):
    model = load_scene_model(scene, "panda")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = model.body(prefix).id
    assert model.site(f"{prefix}_footprint").size[0] == radius
    assert model.body_mass[body] == pytest.approx(mass, abs=1e-7)
    glass = model.geom(f"{prefix}_glass").id
    assert model.mat_rgba[model.geom_matid[glass], 3] == pytest.approx(.22)
    assert model.geom_contype[glass] == 0
    collision = model.geom(f"{prefix}_plate_collision").id
    assert model.geom_type[collision] == mujoco.mjtGeom.mjGEOM_CYLINDER
    assert model.geom_contype[collision] != 0
    assert model.geom_rgba[collision, 3] == 0  # no opaque disk behind the glass
    np.testing.assert_allclose(model.geom_size[collision, :2], (radius, .0032))
    hits = []
    origin = data.body(prefix).xpos + (.050, 0., .020)
    for g in np.flatnonzero(model.geom_bodyid == body):
        if not model.geom_contype[g]:
            continue
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            distance = mujoco.mj_rayMesh(model, data, int(g), origin, np.array((0., 0., -1.)))
        else:
            distance = mujoco.mju_rayGeom(data.geom_xpos[g], data.geom_xmat[g], model.geom_size[g],
                origin, np.array((0., 0., -1.)), int(model.geom_type[g]))
        if distance >= 0.:
            hits.append((distance, int(g)))
    assert [g for _, g in hits] == [collision]
    assert hits[0][0] == pytest.approx(.0168)
    walls = [g for g in np.flatnonzero(model.geom_bodyid == body)
             if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or "").startswith(f"{prefix}_rim_collision_")]
    assert not walls
    assert model.geom_contype[model.geom(f"{prefix}_rim").id] == 0


def test_bridge_handle_has_an_actual_open_window_and_a_wooden_solid_bar():
    model = load_scene_model("Open Handle Pot Lid", "panda")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = model.body("teleop_pot_lift_lid").id
    window_z = BRIDGE_MOUNT_Z + (.026 - BRIDGE_MOUNT_Z) * BRIDGE_SCALE
    origin = data.body("teleop_pot_lift_lid").xpos + (0., -.080, window_z)
    direction = np.array((0., 1., 0.))
    for g in np.flatnonzero(model.geom_bodyid == body):
        if not model.geom_contype[g]:
            continue
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            distance = mujoco.mj_rayMesh(model, data, int(g), origin, direction)
        else:
            distance = mujoco.mju_rayGeom(data.geom_xpos[g], data.geom_xmat[g], model.geom_size[g],
                                         origin, direction, int(model.geom_type[g]))
        assert distance < 0.
    bar = model.geom("teleop_pot_lift_lid_handle_bar")
    assert bar.type[0] == mujoco.mjtGeom.mjGEOM_BOX
    assert np.any(model.mat_texid[bar.matid[0]] >= 0)
    np.testing.assert_allclose(model.site("teleop_pot_lift_lid_grasp_site").size, BRIDGE_BAR_HALF_SIZE)


def test_handle_lid_nominal_cache_rejects_pre_wood_geometry():
    identity = selection_identity(scene="Close Handle Pot Lid", task=CLOSE_HANDLE_POT_LID_TASK,
        robot_uid="panda", episode_seed=0, candidates=[dict(candidate_id="grasp0_place0")],
        domain_randomization_enabled=True)
    assert len(identity["pot_lid_model_sha256"]) == 64
    assert identity["pot_lid_layout_policy"]["initializer"] == "shared_tabletop_uniform_xy_full_yaw"
    assert "round_pot_model_sha256" not in identity


def test_refined_handle_is_smooth_watertight_and_keeps_its_visual_window():
    import trimesh

    handle = bridge()
    mesh = trimesh.Trimesh(handle.vertices, handle.faces, process=False)
    assert mesh.is_watertight
    assert len(mesh.faces) > 2000
    assert np.all(np.isfinite(mesh.vertex_normals))
    # Explicit triangle ray check rather than the convex hull of a mesh.
    # At the window centre, the front/back annulus must contain no triangle.
    tri = np.asarray(mesh.triangles)[:, :, (0, 2)]
    query = np.array((0., BRIDGE_MOUNT_Z + (.027 - BRIDGE_MOUNT_Z) * BRIDGE_SCALE))
    edges = np.roll(tri, -1, axis=1) - tri
    delta = query - tri
    cross = edges[:, :, 0] * delta[:, :, 1] - edges[:, :, 1] * delta[:, :, 0]
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    contains = np.all(cross >= -1e-12, axis=1) | np.all(cross <= 1e-12, axis=1)
    assert not np.any(contains & (area > 1e-12))


def test_compact_visual_contact_geometry_and_grasp_reference_are_consistent():
    model = load_scene_model("Open Handle Pot Lid", "panda")
    visual = model.geom("teleop_pot_lift_lid_handle_bar_visual")
    collision = model.geom("teleop_pot_lift_lid_handle_bar")
    assert visual.type[0] == mujoco.mjtGeom.mjGEOM_MESH
    assert visual.contype[0] == 0 and visual.conaffinity[0] == 0
    assert collision.contype[0] != 0 and collision.rgba[3] == 0
    np.testing.assert_allclose(collision.pos, (0., 0., BRIDGE_BAR_CENTER_Z))
    np.testing.assert_allclose(collision.size, BRIDGE_BAR_HALF_SIZE)
    np.testing.assert_allclose(model.site("teleop_pot_lift_lid_grasp_site").pos, (0., 0., BRIDGE_BAR_CENTER_Z))
    import trimesh
    visual_mesh = trimesh.load(ROOT / "wood_bridge_base_refined.obj", force="mesh", process=False)
    enlargement = 1.5 ** (1. / 3.)
    assert np.ptp(visual_mesh.vertices[:, 0]) == pytest.approx(.04048 * enlargement)
    assert np.ptp(visual_mesh.vertices[:, 1]) == pytest.approx(.04048 * enlargement)
    assert np.ptp(visual_mesh.vertices[:, 2]) == pytest.approx(.00517 * enlargement)
    assert np.max(np.asarray(bridge().vertices)[:, 2]) == pytest.approx(
        BRIDGE_MOUNT_Z + (.0302 - BRIDGE_MOUNT_Z) * enlargement)
    # The graspable solid bar must gain 50% volume along with the visuals.
    assert np.prod(collision.size / (.0132, .00352, .00352)) == pytest.approx(1.5)
    base_collision = model.geom("teleop_pot_lift_lid_handle_base")
    base_visual = model.geom("teleop_pot_lift_lid_handle_base_visual")
    assert base_collision.type[0] == mujoco.mjtGeom.mjGEOM_MESH
    assert base_collision.dataid[0] == base_visual.dataid[0]
    for name in ("wood_bridge_refined", "wood_bridge_base_refined", "wood_knob_refined"):
        contents = (ROOT / f"{name}.obj").read_text()
        assert "\nvt " in contents and "\nvn " in contents
