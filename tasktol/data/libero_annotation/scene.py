"""Restore the recorded native robot and table without reset or physics."""

from dataclasses import replace
import importlib.util
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ...simulation.robot import find_handles
from ...simulation.robots import PANDA


def resolve_assets(xml, openpi_root, robosuite_assets=None):
    root = ET.fromstring(xml)
    if robosuite_assets is None:
        module = importlib.util.find_spec("robosuite")
        if module is None:
            raise ValueError("Pass --robosuite-assets for recorded robot meshes")
        robosuite_assets = Path(module.origin).parent / "models/assets"
    libero_assets = Path(openpi_root) / "third_party/libero/libero/libero/assets"
    files = {}
    for element in root.iter():
        old = element.get("file")
        if not old:
            continue
        if "/robosuite/" in old:
            suffix = old.rsplit("/robosuite/", 1)[1]
            if not suffix.startswith("models/assets/"):
                raise ValueError(f"Unsupported robot asset: {old}")
            path = Path(robosuite_assets) / suffix.removeprefix("models/assets/")
        elif "/assets/" in old:
            path = libero_assets / old.split("/assets/", 1)[1]
        else:
            path = Path(old)
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Recorded mesh/texture missing: {path}")
        element.set("file", str(path))
        files[old] = str(path)
    return ET.tostring(root, encoding="unicode"), files


def native_handles(model, data):
    spec = replace(
        PANDA,
        joint_names=tuple(f"robot0_joint{i}" for i in range(1, 8)),
        actuator_names=tuple(f"robot0_torq_j{i}" for i in range(1, 8)),
        finger_joint_names=("gripper0_finger_joint1", "gripper0_finger_joint2"),
        gripper_actuator="gripper0_gripper_finger_joint1",
        ee_site="gripper0_grip_site",
        link_body_names=tuple(f"robot0_link{i}" for i in range(8)),
        base_body="robot0_link0",
    )
    handles = find_handles(model, spec)
    site = handles.ee_site_id
    hand = model.body("robot0_right_hand").id
    offset = data.site_xmat[site].reshape(3, 3).T @ data.xmat[hand].reshape(3, 3)
    return replace(handles, ee_rotation_offset=offset)


def robot_and_table_xml(episode, openpi_root, robosuite_assets=None):
    """Keep robot geometry plus a finite numeric tabletop; no task scene."""
    from copy import deepcopy
    from .recorded_geometry import RecordedGeometry

    geometry = RecordedGeometry(episode["xml"])
    tabletop = geometry.tabletop(episode["states"][0])
    root = deepcopy(geometry.root)
    world = root.find("worldbody")
    robot = next(b for b in world.findall("body") if b.get("name") == "robot0_base")
    for child in list(world):
        if child is not robot:
            world.remove(child)
    for parent in robot.iter():
        for child in list(parent):
            if child.tag in ("camera", "light") or (child.tag == "body" and child.get("name", "").startswith("mount")):
                parent.remove(child)
    height = tabletop["height_m"]
    if tabletop.get("geometry_type") == "plane":
        table = ET.SubElement(world, "body", name="work_surface", pos=f"0 0 {height}")
        ET.SubElement(table, "geom", name="annotation_tabletop", type="plane", size="3 3 .125",
                      contype="1", conaffinity="1")
    else:
        lower = np.asarray(tabletop["xy_lower_m"])
        upper = np.asarray(tabletop["xy_upper_m"])
        center = (lower + upper) / 2
        half = (upper - lower) / 2
        # A worktop half-space clipped to its XY rectangle. There is no furniture
        # model or task object, and this geometry is used only by mj_forward /
        # mj_geomDistance. Its bottom lies below every possible robot joint pose.
        bottom = min(-2.0, height - 2.0)
        half_z = (height - bottom) / 2
        table = ET.SubElement(world, "body", name="work_surface", pos=f"{center[0]} {center[1]} {(height + bottom) / 2}")
        ET.SubElement(
            table,
            "geom",
            name="annotation_tabletop",
            type="box",
            size=f"{half[0]} {half[1]} {half_z}",
            contype="1",
            conaffinity="1",
        )
    kept_bodies = {b.get("name") for b in root.find("worldbody").iter("body")}
    joints = {j.get("name") for j in robot.iter("joint")}
    for child in list(root):
        if child.tag not in ("compiler", "option", "size", "default", "asset", "worldbody", "actuator", "contact"):
            root.remove(child)
    for actuator in list(root.find("actuator")):
        if actuator.get("joint") not in joints:
            root.find("actuator").remove(actuator)
    contact = root.find("contact")
    if contact is not None:
        for item in list(contact):
            if item.tag != "exclude" or item.get("body1") not in kept_bodies or item.get("body2") not in kept_bodies:
                contact.remove(item)
    # No task assets are even loaded: strip material references, then keep only
    # mesh assets named by retained robot geoms.
    meshes = {g.get("mesh") for g in robot.iter("geom") if g.get("mesh")}
    for element in root.iter():
        element.attrib.pop("material", None)
    assets = root.find("asset")
    for asset in list(assets):
        if asset.tag != "mesh" or asset.get("name") not in meshes:
            assets.remove(asset)
    xml, files = resolve_assets(ET.tostring(root, encoding="unicode"), openpi_root, robosuite_assets)
    return xml, files, tabletop


def prepare_scene(episode, openpi_root, robosuite_assets=None):
    xml, files, tabletop = robot_and_table_xml(episode, openpi_root, robosuite_assets)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    # Only the robot exists in this model. Native object/free-joint state is
    # never imported into its simulation state.
    row = episode["rows"][0]["pre_action"]
    for i, value in enumerate(row["joint_position_rad"], 1):
        data.qpos[model.joint(f"robot0_joint{i}").qposadr[0]] = value
    for i, value in enumerate(row["finger_qpos_m"], 1):
        data.qpos[model.joint(f"gripper0_finger_joint{i}").qposadr[0]] = value
    mujoco.mj_forward(model, data)
    handles = native_handles(model, data)
    from ...control.task_space.kinematics import RobotKinematics
    from ...geometry import rotation_matrix, rotation_vector

    fk = RobotKinematics(model, handles).evaluate(data.qpos[handles.qpos_ids])
    position_delta = float(np.linalg.norm(fk.position - np.asarray(row["position_m"])))
    rotation_delta = float(np.linalg.norm(rotation_vector(fk.rotation @ rotation_matrix(row["rotation_vector_rad"]).T)))
    if position_delta > 1e-8 or rotation_delta > 1e-6:
        raise ValueError(f"Robot-only FK differs from source: {position_delta}m/{rotation_delta}rad")
    metadata = dict(
        physics_steps=0,
        task_scene_instantiated=False,
        task_objects_loaded=False,
        scene_source="robot subtree + numeric tabletop height/XY bounds only",
        assets=files,
        asset_sha256={path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in set(files.values())},
        initial_fk_position_error_m=position_delta,
        initial_fk_rotation_error_rad=rotation_delta,
        table_bodies=["work_surface"],
        tabletop=tabletop,
        robot_xml=xml,
    )
    return model, data, handles, metadata
