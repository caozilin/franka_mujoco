"""Download and convert the selected CC BY 4.0 YCB assets for MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from PIL import Image
import trimesh
from trimesh.exchange.obj import export_obj


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "assets" / "objects" / "ycb_source"
OUTPUT_ROOT = ROOT / "assets" / "objects" / "ycb"
HF_BASE = "https://huggingface.co/datasets/ai-habitat/ycb/resolve/main/meshes"
MAX_TEXTURE_SIZE = 1024


@dataclass(frozen=True)
class YCBAsset:
    object_id: str
    mass_kg: float
    rotation_axis: tuple[float, float, float] | None = None
    rotation_deg: float = 0.0
    color_variants: bool = False
    align_longest_xy: bool = False


ASSETS = (
    YCBAsset("002_master_chef_can", 0.414),
    YCBAsset("003_cracker_box", 0.411),
    YCBAsset("004_sugar_box", 0.514),
    YCBAsset("005_tomato_soup_can", 0.349),
    YCBAsset("006_mustard_bottle", 0.603),
    YCBAsset("007_tuna_fish_can", 0.171),
    YCBAsset("011_banana", 0.066, (0.0, 0.0, 1.0), 90.0),
    YCBAsset("012_strawberry", 0.018),
    YCBAsset("013_apple", 0.068),
    YCBAsset("014_lemon", 0.029),
    YCBAsset("015_peach", 0.033),
    YCBAsset("016_pear", 0.049, (1.0, 0.0, 0.0), 90.0),
    YCBAsset("017_orange", 0.047),
    YCBAsset("018_plum", 0.025),
    YCBAsset("021_bleach_cleanser", 1.131),
    YCBAsset("024_bowl", 0.147, color_variants=True),
    YCBAsset("025_mug", 0.118, color_variants=True),
    YCBAsset("029_plate", 0.279, color_variants=True),
    YCBAsset("043_phillips_screwdriver", 0.097, align_longest_xy=True),
    YCBAsset("044_flat_screwdriver", 0.0984, align_longest_xy=True),
    YCBAsset("055_baseball", 0.148),
    YCBAsset("056_tennis_ball", 0.058),
    YCBAsset("058_golf_ball", 0.046),
    YCBAsset("065-a_cups", 0.013),
    YCBAsset("065-d_cups", 0.019),
    YCBAsset("065-i_cups", 0.035),
)


def _load_single_mesh(path: Path) -> trimesh.Trimesh:
    scene = trimesh.load(path, force="scene")
    if len(scene.geometry) != 1:
        raise RuntimeError(f"Expected one geometry in {path}, found {len(scene.geometry)}")
    return next(iter(scene.geometry.values())).copy()


def _orient_and_ground(mesh: trimesh.Trimesh, asset: YCBAsset) -> np.ndarray:
    transform = np.eye(4)
    if asset.rotation_axis is not None:
        transform = trimesh.transformations.rotation_matrix(
            np.radians(asset.rotation_deg), asset.rotation_axis,
        )
        mesh.apply_transform(transform)
    if asset.align_longest_xy:
        covariance = np.cov(mesh.vertices[:, :2], rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        principal = eigenvectors[:, int(np.argmax(eigenvalues))]
        angle = -np.arctan2(principal[1], principal[0])
        alignment = trimesh.transformations.rotation_matrix(angle, (0.0, 0.0, 1.0))
        mesh.apply_transform(alignment)
        transform = alignment @ transform
    center_xy = 0.5 * (mesh.bounds[0, :2] + mesh.bounds[1, :2])
    translation = np.array((-center_xy[0], -center_xy[1], -mesh.bounds[0, 2]))
    mesh.apply_translation(translation)
    translation_transform = trimesh.transformations.translation_matrix(translation)
    transform = translation_transform @ transform
    return transform


def _save_color_variants(image: Image.Image, output_dir: Path) -> None:
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    luminance = rgb @ np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)
    white_luminance = np.clip(0.66 + 0.34 * luminance, 0.0, 1.0)
    white = np.repeat(white_luminance[..., None], 3, axis=-1)
    red = np.stack((
        0.58 + 0.34 * luminance,
        0.018 + 0.055 * luminance,
        0.014 + 0.040 * luminance,
    ), axis=-1)
    Image.fromarray(np.uint8(np.round(255.0 * white))).save(output_dir / "albedo_white.png")
    Image.fromarray(np.uint8(np.round(255.0 * red))).save(output_dir / "albedo_red.png")


def _export_mujoco_obj(
    mesh: trimesh.Trimesh,
    output_dir: Path,
    color_variants: bool,
) -> None:
    material = mesh.visual.material
    image = getattr(material, "baseColorTexture", None)
    if image is None:
        raise RuntimeError("YCB source GLB does not contain an embedded base-color texture")
    image = image.convert("RGB")
    image.thumbnail((MAX_TEXTURE_SIZE, MAX_TEXTURE_SIZE), Image.Resampling.LANCZOS)
    mesh.visual.material = material.to_simple()
    obj_text, _ = export_obj(mesh, include_texture=True, return_texture=True)
    # MuJoCo materials are declared explicitly in XML, so avoid MTL side files.
    obj_lines = [
        line for line in obj_text.splitlines()
        if not line.startswith(("mtllib ", "usemtl "))
    ]
    (output_dir / "visual.obj").write_text(
        "\n".join(obj_lines).rstrip() + "\n", encoding="utf-8",
    )
    image.save(output_dir / "albedo.png")
    if color_variants:
        _save_color_variants(image, output_dir)


def prepare(asset: YCBAsset) -> None:
    source_dir = SOURCE_ROOT / asset.object_id
    source_dir.mkdir(parents=True, exist_ok=True)
    source_path = source_dir / "textured_source.glb"
    source_url = f"{HF_BASE}/{asset.object_id}/google_16k/textured.glb.orig?download=true"
    if not source_path.exists():
        urlretrieve(source_url, source_path)

    mesh = _load_single_mesh(source_path)
    source_bounds = mesh.bounds.copy()
    source_faces = int(len(mesh.faces))
    transform = _orient_and_ground(mesh, asset)
    output_dir = OUTPUT_ROOT / asset.object_id
    output_dir.mkdir(parents=True, exist_ok=True)
    _export_mujoco_obj(mesh, output_dir, asset.color_variants)
    metadata = {
        "object_id": asset.object_id,
        "source": source_url,
        "license": "CC BY 4.0",
        "mass_kg": asset.mass_kg,
        "texture_size": [MAX_TEXTURE_SIZE, MAX_TEXTURE_SIZE],
        "color_variants": asset.color_variants,
        "triangle_count": source_faces,
        "source_bounds_m": source_bounds.tolist(),
        "mujoco_bounds_m": mesh.bounds.tolist(),
        "source_to_mujoco_transform": transform.tolist(),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Prepared {asset.object_id}: {source_faces} triangles, bounds={mesh.extents}")


def main() -> None:
    for asset in ASSETS:
        prepare(asset)


if __name__ == "__main__":
    main()
