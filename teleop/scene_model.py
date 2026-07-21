"""Build a MuJoCo model containing exactly one object scene."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import mujoco

from .config import PROJECT_ROOT, SCENE_PATH
from .scenes import SceneManager


_PANDA_INCLUDE = "assets/mujoco_menagerie/franka_emika_panda/panda.xml"
_SCENE_INCLUDES = {
    "Water bottles": "assets/objects/water_bottles/model.xml",
    "Fruits": "assets/objects/fruits/model.xml",
    "Packaged food": "assets/objects/ycb_selected/model.xml",
    "Tableware": "assets/objects/ycb_selected/model.xml",
    "Screwdrivers": "assets/objects/ycb_selected/model.xml",
    "Sports balls": "assets/objects/ycb_selected/model.xml",
    "Cups": "assets/objects/ycb_selected/model.xml",
    "Cylindrical containers": "assets/objects/gso_cylindrical/model.xml",
    "Rectangular objects": "assets/objects/gso_rectangular/model.xml",
    "RoboCasa saucepans": "assets/objects/robocasa_saucepans/model.xml",
}


def _remove_inactive_bodies(root: ET.Element, active_names: set[str], known_names: set[str]) -> None:
    worldbody = root.find("worldbody")
    if worldbody is None:
        return
    for body in list(worldbody.findall("body")):
        name = body.get("name")
        if name in known_names and name not in active_names:
            worldbody.remove(body)


def _prune_object_assets(root: ET.Element) -> None:
    """Remove unused mesh/material/texture declarations from an object include."""
    asset = root.find("asset")
    if asset is None:
        return
    asset_nodes = set(asset.iter())
    mesh_names: set[str] = set()
    material_names: set[str] = set()
    for element in root.iter():
        if element in asset_nodes:
            continue
        if element.get("mesh"):
            mesh_names.add(element.get("mesh", ""))
        if element.get("material"):
            material_names.add(element.get("material", ""))

    texture_names = {
        material.get("texture", "")
        for material in asset.findall("material")
        if material.get("name") in material_names and material.get("texture")
    }
    for element in list(asset):
        name = element.get("name", "")
        if element.tag == "mesh" and name not in mesh_names:
            asset.remove(element)
        elif element.tag == "material" and name not in material_names:
            asset.remove(element)
        elif element.tag == "texture" and name not in texture_names:
            asset.remove(element)


def _temporary_xml(root: ET.Element) -> Path:
    handle, raw_path = tempfile.mkstemp(prefix=".active_scene_", suffix=".xml", dir=PROJECT_ROOT)
    os.close(handle)
    path = Path(raw_path)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=False)
    return path


def build_scene_xml(scene_name: str) -> tuple[Path, list[Path]]:
    """Generate temporary XML beside the master so relative paths stay valid."""
    if scene_name not in SceneManager.NAMES:
        raise ValueError(f"Unknown scene: {scene_name}")
    root = ET.parse(SCENE_PATH).getroot()
    active_names = set(SceneManager.body_names(scene_name))
    known_names = set(SceneManager.body_names())
    _remove_inactive_bodies(root, active_names, known_names)

    wanted_include = _SCENE_INCLUDES.get(scene_name)
    temporary_paths: list[Path] = []
    for include in list(root.findall("include")):
        include_file = include.get("file", "").replace("\\", "/")
        if include_file == _PANDA_INCLUDE:
            continue
        if include_file != wanted_include:
            root.remove(include)
            continue

        # Category files can contain several logical scenes (notably YCB).
        # Prune them too, otherwise their unused meshes and textures would
        # still consume RAM/VRAM despite the master-model body filtering.
        include_root = ET.parse(PROJECT_ROOT / include_file).getroot()
        _remove_inactive_bodies(include_root, active_names, known_names)
        _prune_object_assets(include_root)
        include_path = _temporary_xml(include_root)
        temporary_paths.append(include_path)
        include.set("file", include_path.name)

    model_path = _temporary_xml(root)
    temporary_paths.append(model_path)
    return model_path, temporary_paths


def load_scene_model(scene_name: str) -> mujoco.MjModel:
    """Compile one scene and delete its transient XML immediately afterward."""
    model_path, temporary_paths = build_scene_xml(scene_name)
    try:
        return mujoco.MjModel.from_xml_path(str(model_path))
    finally:
        for path in temporary_paths:
            path.unlink(missing_ok=True)

