"""Download and normalize selected rectangular GSO scans for MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlretrieve

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "assets" / "objects" / "gso_source" / "rectangular"
OUTPUT_ROOT = ROOT / "assets" / "objects" / "gso" / "rectangular_prisms"
RAW_BASE = "https://raw.githubusercontent.com/kevinzakka/mujoco_scanned_objects/main/models"
MAX_TEXTURE_SIZE = 1024


@dataclass(frozen=True)
class GSOAsset:
    slug: str
    model_name: str
    role: str
    mass_kg: float


ASSETS = (
    GSOAsset("cardboard_package", "Google_Cardboard_Original_package", "wide flat box", 0.200),
    GSOAsset(
        "cracker_box", "VANS_FIRE_ROASTED_VEGGIE_CRACKERS_GLUTEN_FREE",
        "wide tall food box", 0.250,
    ),
    GSOAsset(
        "fondant_box", "ReadytoUse_Rolled_Fondant_Pure_White_24_oz_box",
        "medium slender food box", 0.680,
    ),
    GSOAsset(
        "sponge_pack", "Big_O_Sponges_Assorted_Cellulose_12_pack",
        "small flat pack", 0.080,
    ),
    GSOAsset(
        "ink_cartridge", "Epson_273XL_Ink_Cartridge_Magenta",
        "narrow cartridge box", 0.080,
    ),
    GSOAsset("invitation_kit", "HP_Card_Invitation_Kit", "broad thin box", 0.250),
    GSOAsset(
        "three_ink_pack", "Brother_LC_1053PKS_Ink_Cartridge_CyanMagentaYellow_1pack",
        "compact rectangular box", 0.150,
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
    return source_bounds, source_bounds + translation, translation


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
