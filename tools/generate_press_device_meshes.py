"""Generate compact rounded-prism meshes used by native press devices."""

from __future__ import annotations

import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "assets" / "objects" / "press_devices" / "meshes"


def rounded_prism(
    path: Path,
    size_x: float,
    size_y: float,
    size_z: float,
    radius: float,
    corner_segments: int = 6,
) -> None:
    """Write a convex rounded rectangle extruded symmetrically about Z."""
    half_x = 0.5 * size_x
    half_y = 0.5 * size_y
    radius = min(radius, half_x, half_y)
    perimeter: list[tuple[float, float]] = []
    corners = (
        (half_x - radius, half_y - radius, 0.0),
        (-half_x + radius, half_y - radius, math.pi / 2.0),
        (-half_x + radius, -half_y + radius, math.pi),
        (half_x - radius, -half_y + radius, 3.0 * math.pi / 2.0),
    )
    for center_x, center_y, start in corners:
        for index in range(corner_segments + 1):
            angle = start + index * math.pi / (2.0 * corner_segments)
            perimeter.append((
                center_x + radius * math.cos(angle),
                center_y + radius * math.sin(angle),
            ))

    vertices = [
        (x, y, z)
        for z in (-0.5 * size_z, 0.5 * size_z)
        for x, y in perimeter
    ]
    bottom_center = len(vertices) + 1
    vertices.append((0.0, 0.0, -0.5 * size_z))
    top_center = len(vertices) + 1
    vertices.append((0.0, 0.0, 0.5 * size_z))
    count = len(perimeter)
    faces: list[tuple[int, ...]] = []
    for index in range(count):
        next_index = (index + 1) % count
        bottom_a = index + 1
        bottom_b = next_index + 1
        top_a = count + index + 1
        top_b = count + next_index + 1
        faces.append((bottom_center, bottom_b, bottom_a))
        faces.append((top_center, top_a, top_b))
        faces.append((bottom_a, bottom_b, top_b, top_a))

    lines = ["# Generated rounded rectangular prism"]
    lines.extend(f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in vertices)
    lines.extend("f " + " ".join(map(str, face)) for face in faces)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, size_x, size_y, size_z, radius in (
        ("power_strip_2_body.obj", 0.190, 0.072, 0.028, 0.010),
        ("power_strip_3_body.obj", 0.245, 0.072, 0.028, 0.010),
        ("power_strip_4_body.obj", 0.300, 0.072, 0.028, 0.010),
        ("power_strip_rocker.obj", 0.032, 0.024, 0.008, 0.005),
        ("power_strip_rocker_bezel.obj", 0.037, 0.029, 0.003, 0.006),
        ("power_strip_socket_plate.obj", 0.050, 0.043, 0.0015, 0.004),
        ("power_strip_socket_bezel.obj", 0.054, 0.047, 0.0010, 0.005),
    ):
        rounded_prism(
            OUTPUT / name,
            size_x,
            size_y,
            size_z,
            radius,
        )


if __name__ == "__main__":
    main()
