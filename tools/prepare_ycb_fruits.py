"""Download and convert four CC BY 4.0 YCB fruit assets for MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import trimesh
from trimesh.exchange.obj import export_obj


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "assets" / "objects" / "fruits" / "ycb_source"
OUTPUT_ROOT = ROOT / "assets" / "objects" / "fruits" / "ycb"
HF_BASE = "https://huggingface.co/datasets/ai-habitat/ycb/resolve/main/meshes"


@dataclass(frozen=True)
class FruitAsset:
    object_id: str
    mass_kg: float
    rotation_axis: tuple[float, float, float] | None = None
    rotation_deg: float = 0.0


ASSETS = (
    FruitAsset("011_banana", 0.066, (0.0, 0.0, 1.0), 90.0),
    FruitAsset("012_strawberry", 0.018),
    FruitAsset("013_apple", 0.068),
    FruitAsset("016_pear", 0.049, (1.0, 0.0, 0.0), 90.0),
)


def _load_single_mesh(path: Path) -> trimesh.Trimesh:
    scene = trimesh.load(path, force="scene")
    if len(scene.geometry) != 1:
        raise RuntimeError(f"Expected one geometry in {path}, found {len(scene.geometry)}")
    return next(iter(scene.geometry.values())).copy()


def _orient_and_ground(mesh: trimesh.Trimesh, asset: FruitAsset) -> np.ndarray:
    transform = np.eye(4)
    if asset.rotation_axis is not None:
        transform = trimesh.transformations.rotation_matrix(
            np.radians(asset.rotation_deg), asset.rotation_axis,
        )
        mesh.apply_transform(transform)
    center_xy = 0.5 * (mesh.bounds[0, :2] + mesh.bounds[1, :2])
    translation = np.array((-center_xy[0], -center_xy[1], -mesh.bounds[0, 2]))
    mesh.apply_translation(translation)
    transform[:3, 3] = translation
    return transform


def _export_mujoco_obj(mesh: trimesh.Trimesh, output_dir: Path) -> None:
    material = mesh.visual.material
    image = getattr(material, "baseColorTexture", None)
    if image is None:
        raise RuntimeError("YCB source GLB does not contain an embedded base-color texture")
    mesh.visual.material = material.to_simple()
    obj_text, texture_files = export_obj(mesh, include_texture=True, return_texture=True)
    # MuJoCo materials are declared explicitly in XML, so avoid MTL side files.
    obj_lines = [
        line for line in obj_text.splitlines()
        if not line.startswith(("mtllib ", "usemtl "))
    ]
    (output_dir / "visual.obj").write_text(
        "\n".join(obj_lines).rstrip() + "\n", encoding="utf-8",
    )
    png_files = [content for name, content in texture_files.items() if name.lower().endswith(".png")]
    if len(png_files) != 1:
        raise RuntimeError(f"Expected one embedded PNG texture, found {len(png_files)}")
    (output_dir / "albedo.png").write_bytes(png_files[0])


def prepare(asset: FruitAsset) -> None:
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
    _export_mujoco_obj(mesh, output_dir)
    metadata = {
        "object_id": asset.object_id,
        "source": source_url,
        "license": "CC BY 4.0",
        "mass_kg": asset.mass_kg,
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
