"""Generate colored insertion objects and matching open container variants."""

from __future__ import annotations

import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "assets" / "objects" / "object_insert" / "model.xml"
MESH_DIRECTORY = OUTPUT.parent

SIZES = (
    ("medium", 0.080, 0.030),
    ("large", 0.100, 0.050),
    ("small", 0.090, 0.040),
)
SHAPES = ("box", "cylinder")
COLORS = ("red", "green", "blue")
MODES = ("up", "front_left", "front_right")
OUTER_HALF = 0.070
UP_DEPTH_HALF = 0.0325
SIDE_DEPTH_HALF = UP_DEPTH_HALF
BACK_WALL_HALF = 0.0025


def _quat_from_axes(
    x_axis: tuple[float, float, float],
    y_axis: tuple[float, float, float],
    z_axis: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    matrix = (
        (x_axis[0], y_axis[0], z_axis[0]),
        (x_axis[1], y_axis[1], z_axis[1]),
        (x_axis[2], y_axis[2], z_axis[2]),
    )
    trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quat = (
            0.25 * scale,
            (matrix[2][1] - matrix[1][2]) / scale,
            (matrix[0][2] - matrix[2][0]) / scale,
            (matrix[1][0] - matrix[0][1]) / scale,
        )
    else:
        diagonal = (matrix[0][0], matrix[1][1], matrix[2][2])
        index = max(range(3), key=diagonal.__getitem__)
        if index == 0:
            scale = math.sqrt(
                1.0 + matrix[0][0] - matrix[1][1] - matrix[2][2],
            ) * 2.0
            quat = (
                (matrix[2][1] - matrix[1][2]) / scale,
                0.25 * scale,
                (matrix[0][1] + matrix[1][0]) / scale,
                (matrix[0][2] + matrix[2][0]) / scale,
            )
        elif index == 1:
            scale = math.sqrt(
                1.0 + matrix[1][1] - matrix[0][0] - matrix[2][2],
            ) * 2.0
            quat = (
                (matrix[0][2] - matrix[2][0]) / scale,
                (matrix[0][1] + matrix[1][0]) / scale,
                0.25 * scale,
                (matrix[1][2] + matrix[2][1]) / scale,
            )
        else:
            scale = math.sqrt(
                1.0 + matrix[2][2] - matrix[0][0] - matrix[1][1],
            ) * 2.0
            quat = (
                (matrix[1][0] - matrix[0][1]) / scale,
                (matrix[0][2] + matrix[2][0]) / scale,
                (matrix[1][2] + matrix[2][1]) / scale,
                0.25 * scale,
            )
    norm = math.sqrt(sum(value * value for value in quat))
    return tuple(value / norm for value in quat)


def _mode_pose(mode: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if mode == "up":
        # The upward-facing holder is 6.5 cm tall: 6 cm tunnel plus
        # a 0.5 cm closed bottom.
        return (0.57, 0.13, 0.3075), (1.0, 0.0, 0.0, 0.0)
    side_y = 0.22 if mode == "front_left" else -0.22
    center = (0.52, side_y, 0.345)
    # Nominal side-facing pose points along +/-Y toward the table centre.
    # Domain randomization may add an X component within 15 degrees.
    z_axis = (
        (0.0, -1.0, 0.0)
        if mode == "front_left"
        else (0.0, 1.0, 0.0)
    )
    y_axis = (0.0, 0.0, 1.0)
    x_axis = (-z_axis[1], z_axis[0], 0.0)
    return center, _quat_from_axes(x_axis, y_axis, z_axis)


def _box_tunnel(hole_half: float, depth_outer_half: float) -> str:
    outer = OUTER_HALF
    tunnel_back = -depth_outer_half + 2.0 * BACK_WALL_HALF
    depth_center = 0.5 * (depth_outer_half + tunnel_back)
    depth_half = 0.5 * (depth_outer_half - tunnel_back)
    wall_half = 0.5 * (outer - hole_half)
    wall_center = hole_half + wall_half
    return f"""
        <geom class="insert_container_wall" type="box"
              pos="{-wall_center:.6f} 0 {depth_center:.6f}"
              size="{wall_half:.6f} {outer:.6f} {depth_half:.6f}"/>
        <geom class="insert_container_wall" type="box"
              pos="{wall_center:.6f} 0 {depth_center:.6f}"
              size="{wall_half:.6f} {outer:.6f} {depth_half:.6f}"/>
        <geom class="insert_container_wall" type="box"
              pos="0 {-wall_center:.6f} {depth_center:.6f}"
              size="{hole_half:.6f} {wall_half:.6f} {depth_half:.6f}"/>
        <geom class="insert_container_wall" type="box"
              pos="0 {wall_center:.6f} {depth_center:.6f}"
              size="{hole_half:.6f} {wall_half:.6f} {depth_half:.6f}"/>
        <geom class="insert_container_wall" type="box"
              pos="0 0 {-depth_outer_half + BACK_WALL_HALF:.6f}"
              size="{outer:.6f} {outer:.6f} {BACK_WALL_HALF:.6f}"/>"""


def _cylinder_tunnel(
    size_name: str,
    hole_radius: float,
    depth_outer_half: float,
) -> str:
    outer = OUTER_HALF
    tunnel_back = -depth_outer_half + 2.0 * BACK_WALL_HALF
    depth_center = 0.5 * (depth_outer_half + tunnel_back)
    depth_half = 0.5 * (depth_outer_half - tunnel_back)
    pieces: list[str] = []
    # MuJoCo primitives do not support boolean subtraction.  A dense ring
    # of radial collision panels creates one circular annular holder without
    # the former square recess around the hole.
    segments = 48
    radial_half = 0.5 * (outer - hole_radius)
    radius = hole_radius + radial_half
    tangent_half = radius * math.pi / segments * 1.18
    for index in range(segments):
        angle = 2.0 * math.pi * index / segments
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        pieces.append(f"""
        <geom class="insert_container_collision" type="box"
              euler="0 0 {angle:.9f}"
              pos="{x:.6f} {y:.6f} {depth_center:.6f}"
              size="{radial_half:.6f} {tangent_half:.6f} {depth_half:.6f}"/>""")
    pieces.append("""
        <geom class="insert_container_collision" type="cylinder"
              pos="0 0 {back_center:.6f}"
              size="{outer:.6f} {back_half:.6f}"/>""".format(
                  back_center=-depth_outer_half + BACK_WALL_HALF,
                  outer=outer,
                  back_half=BACK_WALL_HALF,
              ))
    pieces.append(f"""
        <geom type="mesh" mesh="insert_cylinder_holder_{size_name}"
              material="insert_container_tan"
              contype="0" conaffinity="0"/>
        <geom type="cylinder"
              pos="0 0 {-depth_outer_half + 2.0 * BACK_WALL_HALF - 0.0005:.6f}"
              size="{hole_radius:.6f} 0.0005"
              material="insert_container_tan"
              contype="0" conaffinity="0"/>""")
    return "".join(pieces)


def _write_cylinder_holder_mesh(
    size_name: str,
    hole_radius: float,
) -> None:
    """Write a smooth visual-only blind cylindrical holder."""
    segments = 96
    outer_radius = OUTER_HALF
    front_z = UP_DEPTH_HALF
    outer_back_z = -UP_DEPTH_HALF
    cavity_back_z = outer_back_z + 2.0 * BACK_WALL_HALF
    vertices: list[tuple[float, float, float]] = []
    for radius, z in (
        (outer_radius, front_z),
        (outer_radius, outer_back_z),
        (hole_radius, front_z),
        (hole_radius, cavity_back_z),
    ):
        vertices.extend(
            (
                radius * math.cos(2.0 * math.pi * index / segments),
                radius * math.sin(2.0 * math.pi * index / segments),
                z,
            )
            for index in range(segments)
        )
    back_center = len(vertices)
    vertices.append((0.0, 0.0, outer_back_z))
    cavity_center = len(vertices)
    vertices.append((0.0, 0.0, cavity_back_z))

    faces: list[tuple[int, ...]] = []
    outer_front = 0
    outer_back = segments
    inner_front = 2 * segments
    inner_back = 3 * segments
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.extend((
            (
                outer_front + index,
                outer_back + index,
                outer_back + nxt,
            ),
            (
                outer_front + index,
                outer_back + nxt,
                outer_front + nxt,
            ),
            (
                outer_front + index,
                outer_front + nxt,
                inner_front + nxt,
            ),
            (
                outer_front + index,
                inner_front + nxt,
                inner_front + index,
            ),
            (
                inner_front + index,
                inner_back + nxt,
                inner_back + index,
            ),
            (
                inner_front + index,
                inner_front + nxt,
                inner_back + nxt,
            ),
            (back_center, outer_back + nxt, outer_back + index),
            (cavity_center, inner_back + index, inner_back + nxt),
        ))

    lines = [
        "# Smooth cylindrical blind-hole holder",
        *(
            f"v {x:.9f} {y:.9f} {z:.9f}"
            for x, y, z in vertices
        ),
        *(
            "f " + " ".join(str(vertex + 1) for vertex in face)
            for face in faces
        ),
        "",
    ]
    (MESH_DIRECTORY / f"cylinder_holder_{size_name}.obj").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def _container(
    shape: str,
    size_name: str,
    width: float,
    mode: str,
) -> str:
    root = f"insert_container_{shape}_{size_name}_{mode}"
    position, quaternion = _mode_pose(mode)
    hole_width = width + 0.005
    depth_outer_half = (
        UP_DEPTH_HALF if mode == "up" else SIDE_DEPTH_HALF
    )
    tunnel = (
        _box_tunnel(0.5 * hole_width, depth_outer_half)
        if shape == "box"
        else _cylinder_tunnel(
            size_name,
            0.5 * hole_width,
            depth_outer_half,
        )
    )
    return f"""
    <body name="{root}"
          pos="{' '.join(f'{value:.6f}' for value in position)}"
          quat="{' '.join(f'{value:.9f}' for value in quaternion)}">
      {tunnel}
      <site name="{root}_hole_site" pos="0 0 {depth_outer_half + 0.001:.6f}"
            size="0.004" rgba="0 0 0 0"/>
    </body>"""


def _object(
    shape: str,
    size_name: str,
    length: float,
    width: float,
    color: str,
) -> str:
    root = f"insert_object_{shape}_{size_name}_{color}"
    if shape == "box":
        geometry = (
            f'type="box" size="{0.5 * width:.6f} '
            f'{0.5 * width:.6f} {0.5 * length:.6f}"'
        )
    else:
        geometry = (
            f'type="cylinder" size="{0.5 * width:.6f} '
            f'{0.5 * length:.6f}"'
        )
    center_z = 0.275 + 0.5 * width
    return f"""
    <body name="{root}" pos="0.40 -0.05 {center_z:.6f}"
          quat="0.707106781 0 0.707106781 0">
      <freejoint name="{root}_joint"/>
      <geom name="{root}_geom" {geometry}
            material="insert_object_{color}" density="600"
            condim="6" friction="0.8 0.03 0.002"/>
      <site name="{root}_tip_site" pos="0 0 {0.5 * length:.6f}"
            size="0.003" rgba="0 0 0 0"/>
    </body>"""


def main() -> None:
    MESH_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for size_name, _, width in SIZES:
        _write_cylinder_holder_mesh(
            size_name,
            0.5 * (width + 0.005),
        )
    containers = "".join(
        _container(shape, size_name, width, mode)
        for shape in SHAPES
        for size_name, _, width in SIZES
        for mode in MODES
    )
    objects = "".join(
        _object(shape, size_name, length, width, color)
        for shape in SHAPES
        for size_name, length, width in SIZES
        for color in COLORS
    )
    xml = f"""<mujoco model="Insert object">
  <asset>
    <mesh name="insert_cylinder_holder_medium"
          file="assets/objects/object_insert/cylinder_holder_medium.obj"/>
    <mesh name="insert_cylinder_holder_large"
          file="assets/objects/object_insert/cylinder_holder_large.obj"/>
    <mesh name="insert_cylinder_holder_small"
          file="assets/objects/object_insert/cylinder_holder_small.obj"/>
    <material name="insert_container_tan" rgba="0.82 0.64 0.36 1"
              specular="0.18" shininess="0.12"/>
    <material name="insert_object_red" rgba="0.88 0.16 0.10 1"
              specular="0.28" shininess="0.22"/>
    <material name="insert_object_green" rgba="0.12 0.68 0.24 1"
              specular="0.25" shininess="0.20"/>
    <material name="insert_object_blue" rgba="0.10 0.34 0.88 1"
              specular="0.28" shininess="0.22"/>
  </asset>
  <default>
    <default class="insert_container_wall">
      <geom material="insert_container_tan"
            friction="0.35 0.015 0.001"
            solref="0.004 1" solimp="0.98 0.995 0.002"/>
    </default>
    <default class="insert_container_collision">
      <geom rgba="0 0 0 0"
            friction="0.35 0.015 0.001"
            solref="0.004 1" solimp="0.98 0.995 0.002"/>
    </default>
  </default>
  <worldbody>
{containers}
{objects}
  </worldbody>
</mujoco>
"""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(xml, encoding="utf-8")


if __name__ == "__main__":
    main()
