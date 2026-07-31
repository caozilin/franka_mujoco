"""Generate open thin-wall cup meshes with unthickened straight rims."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh


@dataclass(frozen=True)
class CupSpec:
    filename: str
    height: float
    bottom_radius: float
    top_radius: float
    wall_thickness: float
    base_thickness: float


SPECS = (
    CupSpec("ycb_cup_small.obj", 0.0615, 0.0240, 0.0285, 0.0012, 0.0018),
    CupSpec("ycb_cup_medium.obj", 0.0690, 0.0285, 0.0353, 0.0014, 0.0020),
    CupSpec("ycb_cup_large.obj", 0.0755, 0.0390, 0.0490, 0.0017, 0.0022),
    CupSpec("plastic_cup.obj", 0.1050, 0.0305, 0.0386, 0.0010, 0.0015),
    CupSpec("paper_cup.obj", 0.1000, 0.0320, 0.0450, 0.0011, 0.0018),
)


def build_cup(spec: CupSpec, segments: int = 128) -> trimesh.Trimesh:
    """Build a straight-profile outer wall, inner wall, rim and closed base."""
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)

    def ring(radius: float, z: float) -> np.ndarray:
        return np.column_stack((
            radius * np.cos(angles),
            radius * np.sin(angles),
            np.full(segments, z),
        ))

    vertices = np.vstack((
        ring(spec.bottom_radius, 0.0),
        ring(spec.top_radius, spec.height),
        ring(spec.top_radius - spec.wall_thickness, spec.height),
        ring(spec.bottom_radius - spec.wall_thickness, spec.base_thickness),
        np.array(((0.0, 0.0, 0.0), (0.0, 0.0, spec.base_thickness))),
    ))
    outer_bottom = 0
    outer_top = segments
    inner_top = 2 * segments
    inner_bottom = 3 * segments
    underside_center = 4 * segments
    inside_center = underside_center + 1
    faces: list[tuple[int, int, int]] = []
    for index in range(segments):
        nxt = (index + 1) % segments
        ob0, ob1 = outer_bottom + index, outer_bottom + nxt
        ot0, ot1 = outer_top + index, outer_top + nxt
        it0, it1 = inner_top + index, inner_top + nxt
        ib0, ib1 = inner_bottom + index, inner_bottom + nxt

        faces.extend((
            (ob0, ob1, ot1), (ob0, ot1, ot0),       # outer wall
            (ib0, it1, ib1), (ib0, it0, it1),       # inner wall
            (ot0, ot1, it1), (ot0, it1, it0),       # plain rim
            (ob0, underside_center, ob1),            # underside
            (ib0, ib1, inside_center),               # inside floor
        ))
    return trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces), process=False)


def main() -> None:
    output_dir = Path(__file__).resolve().parents[1] / "assets" / "objects" / "disposable_cups"
    output_dir.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        mesh = build_cup(spec)
        obj = trimesh.exchange.obj.export_obj(
            mesh, include_color=False, include_texture=False, include_normals=False,
        )
        path = output_dir / spec.filename
        path.write_text(obj, encoding="utf-8")
        print(f"{path.name}: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")


if __name__ == "__main__":
    main()
