"""Extract six representative paired RoboCasa saucepans and generate MJCF."""

from __future__ import annotations

import argparse
from copy import deepcopy
import math
from pathlib import Path
import shutil
from urllib.request import urlretrieve
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "assets" / "objects" / "robocasa_source"
OUTPUT_ROOT = ROOT / "assets" / "objects" / "robocasa" / "saucepans"
MODEL_PATH = ROOT / "assets" / "objects" / "robocasa_saucepans" / "model.xml"
ARCHIVE_URL = (
    "https://huggingface.co/datasets/IIFAN/robocasa365-lightwheel-objects/"
    "resolve/main/objects_lightwheel.zip?download=true"
)
SELECTED = ("Saucepan002", "Saucepan003", "Saucepan004", "Saucepan006", "Saucepan008", "Saucepan013")
SCALE = 0.5
TABLE_Z = 0.275
POT_MASS = 0.180
LID_MASS = 0.060
# RoboCasa's anchor_site is a task-placement reference, not a seated-lid
# transform.  These poses were obtained by settling each paired lid under
# gravity with the generated collision geometry, then recording the stable
# free-joint pose.  Keeping them explicit also makes regeneration deterministic.
LID_SEATED_QPOS = {
    "002": (0.42138211, -0.23993880, 0.34092745, 0.70736910, -0.00404686, 0.00365721, -0.70682332),
    "003": (0.41980703, 0.00006922, 0.36773891, 0.70734408, 0.00393882, -0.00391417, -0.70684759),
    "004": (0.41973659, 0.23948385, 0.35501841, 0.73669940, -0.00039316, -0.00065884, -0.67621994),
    "006": (0.63016060, -0.23995283, 0.34028003, 0.70715346, 0.00018732, -0.00001235, 0.70706007),
    "008": (0.63011829, 0.00014086, 0.37162051, 0.70717253, 0.00000073, 0.00035361, 0.70704094),
    "013": (0.63042156, 0.23967746, 0.36787542, 0.70409183, 0.00052488, 0.00024553, 0.71010870),
}


def _download_archive() -> Path:
    SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    archive = SOURCE_ROOT / "objects_lightwheel.zip"
    if not archive.exists():
        print("Downloading the 755 MiB RoboCasa LightWheel object archive")
        urlretrieve(ARCHIVE_URL, archive)
    return archive


def _extract_selected(archive: Path) -> None:
    prefixes = tuple(f"lightwheel/saucepan/{name}/" for name in SELECTED)
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    OUTPUT_ROOT.mkdir(parents=True)
    with ZipFile(archive) as source:
        for member in source.infolist():
            prefix = next((item for item in prefixes if member.filename.startswith(item)), None)
            if prefix is None or member.is_dir():
                continue
            relative = Path(member.filename[len("lightwheel/saucepan/"):])
            destination = OUTPUT_ROOT / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as source_file, destination.open("wb") as output_file:
                shutil.copyfileobj(source_file, output_file)


def _numbers(value: str) -> np.ndarray:
    return np.asarray([float(item) for item in value.split()], dtype=float)


def _inertia(mass: float, half_size: np.ndarray) -> np.ndarray:
    x, y, z = 2.0 * SCALE * half_size
    return mass / 12.0 * np.asarray((y * y + z * z, x * x + z * z, x * x + y * y))


def _asset_file(path: Path, source_xml: Path, mesh: bool) -> str:
    relative = path.relative_to(OUTPUT_ROOT).as_posix()
    if mesh:
        return f"../../../objects/robocasa/saucepans/{relative}"
    return f"assets/objects/robocasa/saucepans/{relative}"


def _copy_model(
    source_xml: Path,
    prefix: str,
    generated_asset: ET.Element,
) -> tuple[ET.Element, np.ndarray, np.ndarray, np.ndarray | None]:
    source_root = ET.parse(source_xml).getroot()
    source_asset = source_root.find("asset")
    assert source_asset is not None
    mesh_names: dict[str, str] = {}
    texture_names: dict[str, str] = {}
    material_names: dict[str, str] = {}

    for source_mesh in source_asset.findall("mesh"):
        output = deepcopy(source_mesh)
        old_name = source_mesh.attrib["name"]
        new_name = f"{prefix}_{old_name}"
        mesh_names[old_name] = new_name
        output.set("name", new_name)
        output.set("file", _asset_file(source_xml.parent / source_mesh.attrib["file"], source_xml, True))
        output.set("scale", f"{SCALE} {SCALE} {SCALE}")
        generated_asset.append(output)

    for source_texture in source_asset.findall("texture"):
        output = deepcopy(source_texture)
        old_name = source_texture.attrib["name"]
        new_name = f"{prefix}_{old_name}"
        texture_names[old_name] = new_name
        output.set("name", new_name)
        output.set("file", _asset_file(source_xml.parent / source_texture.attrib["file"], source_xml, False))
        generated_asset.append(output)

    for source_material in source_asset.findall("material"):
        output = deepcopy(source_material)
        old_name = source_material.attrib["name"]
        new_name = f"{prefix}_{old_name}"
        material_names[old_name] = new_name
        output.set("name", new_name)
        if "texture" in output.attrib:
            output.set("texture", texture_names[output.attrib["texture"]])
        output.set("specular", str(min(float(output.attrib.get("specular", "0.2")), 0.4)))
        generated_asset.append(output)

    source_object = source_root.find(".//body[@name='object']")
    assert source_object is not None
    output_object = deepcopy(source_object)
    output_object.set("name", f"{prefix}_model")
    for parent in output_object.iter():
        for child in list(parent):
            if child.tag == "site" or (
                child.tag == "geom" and child.attrib.get("class") in {"region", "spawn"}
            ):
                parent.remove(child)
    for body in output_object.iter("body"):
        if "name" in body.attrib:
            body.set("name", f"{prefix}_{body.attrib['name']}")
        if "pos" in body.attrib:
            body.set("pos", " ".join(f"{value * SCALE:.9g}" for value in _numbers(body.attrib["pos"])))
    for geom_index, geom in enumerate(output_object.iter("geom")):
        if "name" in geom.attrib:
            geom.set("name", f"{prefix}_{geom.attrib['name']}")
        if "mesh" in geom.attrib:
            geom.set("mesh", mesh_names[geom.attrib["mesh"]])
        if "material" in geom.attrib:
            geom.set("material", material_names[geom.attrib["material"]])
        if geom.attrib.get("class") == "visual":
            geom.set("class", "robocasa_saucepan_visual")
        elif geom.attrib.get("class") == "collision":
            geom.set("class", "robocasa_saucepan_contact")
            geom.set("name", f"{prefix}_collision_{geom_index}")

    bbox = source_root.find(".//geom[@name='reg_bbox']")
    assert bbox is not None
    bbox_pos = _numbers(bbox.attrib["pos"])
    bbox_size = _numbers(bbox.attrib["size"])
    anchor = source_root.find(".//site[@name='anchor_site']")
    anchor_pos = None if anchor is None else _numbers(anchor.attrib["pos"])
    return output_object, bbox_pos, bbox_size, anchor_pos


def _format(values: np.ndarray) -> str:
    return " ".join(f"{value:.9g}" for value in values)


def _add_dynamic_body(
    worldbody: ET.Element,
    name: str,
    position: np.ndarray,
    yaw: float,
    mass: float,
    com: np.ndarray,
    half_size: np.ndarray,
    model_body: ET.Element,
) -> None:
    quaternion = np.asarray((math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)))
    body = ET.SubElement(
        worldbody, "body", name=name, pos=_format(position), quat=_format(quaternion),
    )
    ET.SubElement(body, "freejoint")
    ET.SubElement(
        body,
        "inertial",
        pos=_format(SCALE * com),
        mass=f"{mass:.6g}",
        diaginertia=_format(_inertia(mass, half_size)),
    )
    body.append(model_body)


def _generate_model() -> None:
    root = ET.Element("mujoco", model="Six representative RoboCasa saucepan sets")
    asset = ET.SubElement(root, "asset")
    default = ET.SubElement(root, "default")
    contact = ET.SubElement(default, "default", {"class": "robocasa_saucepan_contact"})
    ET.SubElement(
        contact,
        "geom",
        rgba="0 0 0 0",
        friction="1.15 0.012 0.0025",
        solref="0.008 1",
        solimp="0.95 0.99 0.002",
        mass="0",
    )
    visual = ET.SubElement(default, "default", {"class": "robocasa_saucepan_visual"})
    ET.SubElement(visual, "geom", contype="0", conaffinity="0", group="1", type="mesh")
    worldbody = ET.SubElement(root, "worldbody")

    placements = (
        (0.42, -0.24, -math.pi / 2),
        (0.42, 0.00, -math.pi / 2),
        (0.42, 0.24, -math.pi / 2),
        (0.63, -0.24, math.pi / 2),
        (0.63, 0.00, math.pi / 2),
        (0.63, 0.24, math.pi / 2),
    )
    for set_index, (model_name, (x, y, yaw)) in enumerate(
        zip(SELECTED, placements, strict=True)
    ):
        number = model_name[-3:]
        directory = OUTPUT_ROOT / model_name
        pot_model, pot_bbox_pos, pot_bbox_size, anchor = _copy_model(
            directory / "model.xml", f"rc_sp{number}", asset,
        )
        assert anchor is not None
        pot_position = np.asarray((x, y, TABLE_Z - SCALE * (pot_bbox_pos[2] - pot_bbox_size[2])))
        # Keep detailed collision meshes away from every other scene during
        # MuJoCo's initial mj_forward. SceneManager installs the visible qpos
        # only when this scene is selected.
        hidden_pot_position = np.asarray((-12.0 - 2.0 * set_index, -10.0, -10.0))
        hidden_lid_qpos = LID_SEATED_QPOS[number]
        hidden_lid_position = hidden_pot_position + np.asarray((0.8, 0.0, 0.0))
        _add_dynamic_body(
            worldbody, f"robocasa_saucepan_{number}", hidden_pot_position, yaw,
            POT_MASS, pot_bbox_pos, pot_bbox_size, pot_model,
        )

        lid_directory = directory / f"{model_name}_Lid"
        lid_model, lid_bbox_pos, lid_bbox_size, _ = _copy_model(
            lid_directory / "model.xml", f"rc_lid{number}", asset,
        )
        lid_quaternion = np.asarray(hidden_lid_qpos[3:], dtype=float)
        lid_yaw = 2.0 * math.atan2(lid_quaternion[3], lid_quaternion[0])
        _add_dynamic_body(
            worldbody, f"robocasa_lid_{number}", hidden_lid_position, lid_yaw,
            LID_MASS, lid_bbox_pos, lid_bbox_size, lid_model,
        )

    ET.indent(root, space="  ")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(MODEL_PATH, encoding="unicode", xml_declaration=False)
    with MODEL_PATH.open("a", encoding="utf-8") as output:
        output.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, help="Existing objects_lightwheel.zip")
    args = parser.parse_args()
    archive = args.archive if args.archive is not None else _download_archive()
    _extract_selected(archive)
    _generate_model()
    print(f"Prepared {len(SELECTED)} paired saucepan sets in {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
