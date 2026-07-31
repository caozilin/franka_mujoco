"""Generate convex collision sections directly from YCB fruit scan vertices."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from trimesh.exchange.obj import export_obj


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets" / "objects" / "ycb" / "016_pear" / "visual.obj"
OUTPUT = ROOT / "assets" / "objects" / "fruit_receptacles"

# Overlap adjacent sections slightly so the compound surface has no contact
# seam.  Short Z spans keep each convex hull close to the scanned silhouette,
# including the pear neck's lateral offset.
PEAR_SECTIONS = {
    "pear_collision_bulb": (0.000, 0.064),
    "pear_collision_neck": (0.052, 0.087),
    "pear_collision_top": (0.077, 0.101),
}


def _collision_obj(
    source: trimesh.Trimesh,
    lower: float,
    upper: float,
) -> tuple[str, trimesh.Trimesh]:
    centroids_z = np.asarray(source.triangles_center)[:, 2]
    face_mask = (centroids_z >= lower) & (centroids_z <= upper)
    section = source.submesh([face_mask], append=True, repair=False)
    if section is None or len(section.vertices) < 4:
        raise RuntimeError(f"Not enough scan surface for Z=[{lower}, {upper}]")
    text = export_obj(
        section,
        include_normals=False,
        include_color=False,
        include_texture=False,
    )
    return text, section


def main() -> None:
    source = trimesh.load_mesh(SOURCE, process=False)
    vertices = np.asarray(source.vertices, dtype=float)
    metadata: dict[str, object] = {
        "source": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "sections": {},
    }
    for name, (lower, upper) in PEAR_SECTIONS.items():
        points = vertices[
            (vertices[:, 2] >= lower) & (vertices[:, 2] <= upper)
        ]
        if len(points) < 4:
            raise RuntimeError(f"Not enough scan vertices for {name}")
        obj_text, section = _collision_obj(source, lower, upper)
        path = OUTPUT / f"{name}.obj"
        path.write_text(obj_text, encoding="utf-8")
        metadata["sections"][name] = {
            "source_z_range_m": [lower, upper],
            "source_vertex_count": int(len(points)),
            "section_vertex_count": int(len(section.vertices)),
            "section_triangle_count": int(len(section.faces)),
            "bounds_m": np.asarray(section.bounds).tolist(),
        }
    (OUTPUT / "pear_collision_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
