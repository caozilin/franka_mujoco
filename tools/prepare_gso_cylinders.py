"""Download and normalize selected CC BY 4.0 Google Scanned Objects for MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlretrieve

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "assets" / "objects" / "gso_source"
OUTPUT_ROOT = ROOT / "assets" / "objects" / "gso" / "cylindrical_containers"
RAW_BASE = "https://raw.githubusercontent.com/kevinzakka/mujoco_scanned_objects/main/models"
MAX_TEXTURE_SIZE = 1024


@dataclass(frozen=True)
class GSOAsset:
    slug: str
    model_name: str
    role: str
    mass_kg: float


ASSETS = (
    GSOAsset(
        "probiotic_bottle", "JarroDophilusFOS_Value_Size",
        "wide supplement bottle", 0.100,
    ),
    GSOAsset(
        "allergen_free_bottle", "AllergenFree_JarroDophilus",
        "standard medicine bottle", 0.075,
    ),
    GSOAsset("5_htp", "5_HTP", "short container", 0.060),
    GSOAsset(
        "borage_gla", "Borage_GLA240Gamma_Tocopherol",
        "standard slender container", 0.075,
    ),
    GSOAsset(
        "elderberry_syrup", "Black_Elderberry_Syrup_54_oz_Gaia_Herbs",
        "thicker container", 0.200,
    ),
    GSOAsset(
        "pet_dophilus_powder", "Pet_Dophilus_powder",
        "cylindrical variant", 0.100,
    ),
    GSOAsset("beta_glucan", "Beta_Glucan", "cylindrical variant", 0.075),
    GSOAsset(
        "bifidus_balance", "Bifidus_Balance_FOS",
        "cylindrical variant", 0.075,
    ),
)


def _source_url(asset: GSOAsset, filename: str) -> str:
    return f"{RAW_BASE}/{quote(asset.model_name)}/{filename}"


def _download(asset: GSOAsset, filename: str) -> Path:
    source_dir = SOURCE_ROOT / asset.slug
    source_dir.mkdir(parents=True, exist_ok=True)
    destination = source_dir / filename
    if not destination.exists():
        print(f"Downloading {asset.model_name}/{filename}")
        urlretrieve(_source_url(asset, filename), destination)
    return destination


def _normalize_obj(source: Path, destination: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lines = source.read_text(encoding="utf-8", errors="strict").splitlines()
    vertices = np.asarray([
        [float(value) for value in line.split()[1:4]]
        for line in lines if line.startswith("v ")
    ])
    source_bounds = np.stack((vertices.min(axis=0), vertices.max(axis=0)))
    translation = np.array((
        -0.5 * (source_bounds[0, 0] + source_bounds[1, 0]),
        -0.5 * (source_bounds[0, 1] + source_bounds[1, 1]),
        -source_bounds[0, 2],
    ))
    output_lines: list[str] = []
    vertex_index = 0
    for line in lines:
        if line.startswith("mtllib ") or line.startswith("usemtl "):
            continue
        if line.startswith("v "):
            vertex = vertices[vertex_index] + translation
            output_lines.append(f"v {vertex[0]:.9g} {vertex[1]:.9g} {vertex[2]:.9g}")
            vertex_index += 1
        else:
            output_lines.append(line)
    destination.write_text("\n".join(output_lines).rstrip() + "\n", encoding="utf-8")
    normalized_bounds = source_bounds + translation
    return source_bounds, normalized_bounds, translation


def prepare(asset: GSOAsset) -> None:
    source_obj = _download(asset, "model.obj")
    source_texture = _download(asset, "texture.png")
    output_dir = OUTPUT_ROOT / asset.slug
    output_dir.mkdir(parents=True, exist_ok=True)
    source_bounds, bounds, translation = _normalize_obj(source_obj, output_dir / "visual.obj")
    with Image.open(source_texture) as source_image:
        image = source_image.convert("RGB")
        image.thumbnail((MAX_TEXTURE_SIZE, MAX_TEXTURE_SIZE), Image.Resampling.LANCZOS)
        image.save(output_dir / "albedo.png")
        texture_size = list(image.size)
    metadata = {
        "object_id": asset.model_name,
        "role": asset.role,
        "source_mesh": _source_url(asset, "model.obj"),
        "source_texture": _source_url(asset, "texture.png"),
        "source_project": "Google Scanned Objects MuJoCo Models",
        "license": "CC BY 4.0",
        "mass_kg": asset.mass_kg,
        "source_bounds_m": source_bounds.tolist(),
        "mujoco_bounds_m": bounds.tolist(),
        "translation_m": translation.tolist(),
        "texture_size": texture_size,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Prepared {asset.slug}: {np.round(bounds[1] - bounds[0], 6)} m")


def main() -> None:
    for asset in ASSETS:
        prepare(asset)


if __name__ == "__main__":
    main()
