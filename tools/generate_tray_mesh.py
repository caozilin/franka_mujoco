"""Generate the rounded, shallow rectangular tray visual mesh."""

from __future__ import annotations

import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "assets" / "objects" / "trays" / "meshes" / "khaki_medium_tray.obj"
SEGMENTS_PER_CORNER = 8


def _rounded_rectangle(
    half_x: float,
    half_y: float,
    radius: float,
    z: float,
) -> list[tuple[float, float, float]]:
    points: list[tuple[float, float, float]] = []
    for center_x, center_y, start_angle in (
        (half_x - radius, half_y - radius, 0.0),
        (-half_x + radius, half_y - radius, 0.5 * math.pi),
        (-half_x + radius, -half_y + radius, math.pi),
        (half_x - radius, -half_y + radius, 1.5 * math.pi),
    ):
        for step in range(SEGMENTS_PER_CORNER + 1):
            angle = start_angle + step * (0.5 * math.pi / SEGMENTS_PER_CORNER)
            points.append((
                center_x + radius * math.cos(angle),
                center_y + radius * math.sin(angle),
                z,
            ))
    return points


def _quad_strip(
    faces: list[tuple[int, int, int]],
    first: int,
    second: int,
    count: int,
    *,
    inward: bool = False,
) -> None:
    for index in range(count):
        following = (index + 1) % count
        quad = (
            (first + index, second + index, second + following, first + following)
            if not inward
            else (first + index, first + following, second + following, second + index)
        )
        faces.extend(((quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])))


def main() -> None:
    # Product dimensions from the reference image are 31 x 23 x 2 cm, with
    # an approximately 28 x 20 cm opening.  The lower rings are inset to
    # reproduce the photographed rolled rim and shallow sloped bowl.
    rings = (
        _rounded_rectangle(0.150, 0.110, 0.020, 0.000),
        _rounded_rectangle(0.155, 0.115, 0.025, 0.020),
        _rounded_rectangle(0.140, 0.100, 0.015, 0.018),
        _rounded_rectangle(0.135, 0.095, 0.010, 0.003),
    )
    count = len(rings[0])
    vertices = [point for ring in rings for point in ring]
    faces: list[tuple[int, int, int]] = []
    _quad_strip(faces, 0, count, count)
    _quad_strip(faces, count, 2 * count, count, inward=True)
    _quad_strip(faces, 2 * count, 3 * count, count, inward=True)

    underside_center = len(vertices)
    vertices.append((0.0, 0.0, 0.0))
    floor_center = len(vertices)
    vertices.append((0.0, 0.0, 0.003))
    for index in range(count):
        following = (index + 1) % count
        faces.append((underside_center, following, index))
        faces.append((floor_center, 3 * count + index, 3 * count + following))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Rounded khaki tray: 310 x 230 x 20 mm; opening 280 x 200 mm"]
    lines.extend(f"v {x:.9f} {y:.9f} {z:.9f}" for x, y, z in vertices)
    lines.extend(f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
