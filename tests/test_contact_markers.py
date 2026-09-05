from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np

from tasktol.teleop.contact_markers import (
    CONTACT_MARKER_COLOR,
    GripperTableContactMarkers,
)


_MODEL_XML = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="robot">
      <body name="hand">
        <geom name="palm" type="box" size="0.02 0.02 0.02"/>
        <body name="left_finger">
          <joint name="left_finger_joint" type="slide"/>
          <geom name="left_finger_geom" type="box" size="0.01 0.01 0.02"/>
        </body>
        <body name="right_finger">
          <joint name="right_finger_joint" type="slide"/>
          <geom name="right_finger_geom" type="box" size="0.01 0.01 0.02"/>
        </body>
      </body>
    </body>
    <body name="work_surface">
      <geom name="table_geom" type="box" size="0.2 0.2 0.02"/>
    </body>
    <body name="object">
      <freejoint/>
      <geom name="object_geom" type="box" size="0.02 0.02 0.02"/>
    </body>
  </worldbody>
</mujoco>
"""


def _id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    result = mujoco.mj_name2id(model, kind, name)
    assert result >= 0
    return int(result)


def _markers() -> tuple[mujoco.MjModel, GripperTableContactMarkers]:
    model = mujoco.MjModel.from_xml_string(_MODEL_XML)
    handles = SimpleNamespace(finger_joint_ids=np.array((
        _id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_finger_joint"),
        _id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_finger_joint"),
    )))
    return model, GripperTableContactMarkers(
        model, handles, persistence_s=0.1,
    )


def test_only_gripper_table_contacts_are_retained() -> None:
    model, markers = _markers()
    left = _id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_geom")
    table = _id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_geom")
    object_geom = _id(model, mujoco.mjtObj.mjOBJ_GEOM, "object_geom")
    contacts = (
        SimpleNamespace(
            geom1=left, geom2=table, dist=-0.001,
            pos=np.array((0.1, 0.2, 0.3)),
        ),
        SimpleNamespace(
            geom1=left, geom2=object_geom, dist=-0.001,
            pos=np.array((0.4, 0.5, 0.6)),
        ),
        SimpleNamespace(
            geom1=left, geom2=table, dist=0.001,
            pos=np.array((0.7, 0.8, 0.9)),
        ),
    )

    markers.observe(SimpleNamespace(ncon=len(contacts), contact=contacts, time=1.0))

    np.testing.assert_allclose(markers.points, ((0.1, 0.2, 0.3),))
    markers.observe(SimpleNamespace(ncon=0, contact=(), time=1.05))
    assert len(markers.points) == 1
    markers.observe(SimpleNamespace(ncon=0, contact=(), time=1.11))
    assert len(markers.points) == 0


def test_marker_overlay_preserves_existing_user_geometries() -> None:
    model, markers = _markers()
    left = _id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_geom")
    table = _id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_geom")
    contact = SimpleNamespace(
        geom1=table, geom2=left, dist=0.0,
        pos=np.array((0.1, 0.2, 0.3)),
    )
    markers.observe(SimpleNamespace(ncon=1, contact=(contact,), time=1.0))
    scene = mujoco.MjvScene(model, maxgeom=8)
    scene.ngeom = 2

    appended = markers.append_to_scene(scene, 2)

    assert appended == 1
    assert scene.ngeom == 3
    assert scene.geoms[2].type == mujoco.mjtGeom.mjGEOM_SPHERE
    np.testing.assert_allclose(scene.geoms[2].pos, (0.1, 0.2, 0.3))
    np.testing.assert_allclose(scene.geoms[2].rgba, CONTACT_MARKER_COLOR)
