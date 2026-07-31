"""Generate the six power-strip variants and two charger heads."""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "assets" / "objects" / "charger_insert" / "model.xml"

COUNTS = (2, 3, 4)
BUTTON_SHAPES = ("round", "rocker")
OUTLET_OFFSETS = {
    2: (-0.050, 0.005),
    3: (-0.080, -0.025, 0.030),
    4: (-0.105, -0.050, 0.005, 0.060),
}
BODY_HALF_LENGTHS = {2: 0.095, 3: 0.1225, 4: 0.150}
BUTTON_X = {2: 0.070, 3: 0.095, 4: 0.125}


def _five_hole_outlet(root: str, index: int, center_x: float) -> str:
    return f"""
      <body name="{root}_outlet_{index}" pos="{center_x:.3f} 0 0.028">
        <geom class="insert_visual" type="mesh"
              mesh="insert_socket_bezel" pos="0 0 0.0002"
              material="insert_seam"/>
        <geom class="insert_visual" type="mesh"
              mesh="insert_socket_plate" pos="0 0 0.0005"
              material="insert_socket_blue"/>
        <geom class="insert_visual" type="box"
              pos="-0.011 -0.010 0.0013" size="0.0022 0.0055 0.0005"
              material="insert_recess"/>
        <geom class="insert_visual" type="box"
              pos="0 -0.010 0.0013" size="0.0022 0.0055 0.0005"
              material="insert_recess"/>
        <geom class="insert_visual" type="box"
              pos="0.011 -0.010 0.0013" size="0.0022 0.0055 0.0005"
              material="insert_recess"/>
        <geom class="insert_visual" type="box" euler="0 0 -0.610865238198"
              pos="-0.008 0.010 0.0013" size="0.006 0.002 0.0005"
              material="insert_recess"/>
        <geom class="insert_visual" type="box" euler="0 0 0.610865238198"
              pos="0.008 0.010 0.0013" size="0.006 0.002 0.0005"
              material="insert_recess"/>
      </body>"""


def _target_collision(center_x: float, half_length: float) -> str:
    pieces = [
        '<geom class="insert_strip_collision" type="box" '
        f'pos="0 0 0.004" size="{half_length:.4f} 0.034 0.004"/>',
        '<geom class="insert_strip_collision" type="box" '
        f'pos="{center_x - 0.024:.4f} 0 0.027" size="0.003 0.023 0.003"/>',
        '<geom class="insert_strip_collision" type="box" '
        f'pos="{center_x + 0.024:.4f} 0 0.027" size="0.003 0.023 0.003"/>',
        '<geom class="insert_strip_collision" type="box" '
        f'pos="{center_x:.4f} -0.020 0.027" size="0.021 0.003 0.003"/>',
        '<geom class="insert_strip_collision" type="box" '
        f'pos="{center_x:.4f} 0.020 0.027" size="0.021 0.003 0.003"/>',
    ]
    return "\n      ".join(pieces)


def _button(shape: str, x: float) -> str:
    if shape == "round":
        return f"""
      <geom class="insert_visual" type="cylinder"
            pos="{x:.3f} 0 0.031" size="0.016 0.003"
            material="insert_seam"/>
      <geom class="insert_visual" type="cylinder"
            pos="{x:.3f} 0 0.035" size="0.014 0.004"
            material="insert_socket_blue"/>
      <geom class="insert_visual" type="capsule"
            fromto="{x:.3f} -0.004 0.0392 {x:.3f} 0.004 0.0392"
            size="0.0009" material="insert_recess"/>"""
    return f"""
      <geom class="insert_visual" type="mesh" mesh="insert_rocker_bezel"
            euler="0 0 1.57079632679" pos="{x:.3f} 0 0.031"
            material="insert_seam"/>
      <geom class="insert_visual" type="mesh" mesh="insert_rocker"
            euler="0 0 1.57079632679" pos="{x:.3f} 0 0.035"
            material="insert_socket_blue"/>
      <geom class="insert_visual" type="capsule"
            fromto="{x:.3f} -0.005 0.0392 {x:.3f} 0.005 0.0392"
            size="0.0009" material="insert_recess"/>"""


def _strip(count: int, shape: str) -> str:
    root = f"insert_strip_{count}_{shape}"
    target_x = OUTLET_OFFSETS[count][0]
    root_x = 0.46 - target_x
    outlets = "".join(
        _five_hole_outlet(root, index, x)
        for index, x in enumerate(OUTLET_OFFSETS[count])
    )
    return f"""
    <body name="{root}" pos="{root_x:.3f} 0.08 0.275">
      <geom class="insert_visual" name="{root}_base"
            type="mesh" mesh="insert_strip_{count}_body"
            pos="0 0 0.014" material="insert_white"/>
      {_target_collision(target_x, BODY_HALF_LENGTHS[count])}
      {outlets}
      {_button(shape, BUTTON_X[count])}
      <site name="{root}_socket_2pin_site"
            pos="{target_x:.3f} -0.010 0.030"
            size="0.003" rgba="0 0 0 0"/>
      <site name="{root}_socket_3pin_site"
            pos="{target_x:.3f} 0 0.030"
            size="0.003" rgba="0 0 0 0"/>
    </body>"""


def _charger(pin_count: int) -> str:
    root = f"charger_{pin_count}pin"
    if pin_count == 2:
        pins = """
      <geom name="charger_2pin_pin_left" type="box"
            pos="-0.011 0 0.050" size="0.0017 0.0048 0.010"
            material="charger_metal" mass="0.0005"/>
      <geom name="charger_2pin_pin_right" type="box"
            pos="0.011 0 0.050" size="0.0017 0.0048 0.010"
            material="charger_metal" mass="0.0005"/>"""
    else:
        pins = """
      <geom name="charger_3pin_pin_ground" type="box"
            pos="0 -0.010 0.050" size="0.0017 0.0048 0.010"
            material="charger_metal" mass="0.0005"/>
      <geom name="charger_3pin_pin_left" type="box"
            euler="0 0 0.610865238198"
            pos="-0.008 0.010 0.050" size="0.0048 0.0015 0.010"
            material="charger_metal" mass="0.0005"/>
      <geom name="charger_3pin_pin_right" type="box"
            euler="0 0 -0.610865238198"
            pos="0.008 0.010 0.050" size="0.0048 0.0015 0.010"
            material="charger_metal" mass="0.0005"/>"""
    return f"""
    <body name="{root}" pos="0.40 -0.12 0.300"
          quat="0.707106781 0 0.707106781 0">
      <freejoint name="{root}_joint"/>
      <geom name="{root}_body_geom" type="box"
            size="0.025 0.010 0.040" material="charger_body"
            mass="0.035" friction="3.5 0.05 0.004"/>
      <geom class="insert_visual" type="box" pos="0 0 -0.0402"
            size="0.020 0.012 0.0006" material="charger_seam"/>
      {pins}
    </body>"""


def main() -> None:
    strips = "".join(
        _strip(count, shape)
        for count in COUNTS
        for shape in BUTTON_SHAPES
    )
    chargers = _charger(2) + _charger(3)
    xml = f"""<mujoco model="Insert charger">
  <asset>
    <mesh name="insert_strip_2_body"
          file="assets/objects/press_devices/meshes/power_strip_2_body.obj"/>
    <mesh name="insert_strip_3_body"
          file="assets/objects/press_devices/meshes/power_strip_3_body.obj"/>
    <mesh name="insert_strip_4_body"
          file="assets/objects/press_devices/meshes/power_strip_4_body.obj"/>
    <mesh name="insert_rocker"
          file="assets/objects/press_devices/meshes/power_strip_rocker.obj"/>
    <mesh name="insert_rocker_bezel"
          file="assets/objects/press_devices/meshes/power_strip_rocker_bezel.obj"/>
    <mesh name="insert_socket_plate"
          file="assets/objects/press_devices/meshes/power_strip_socket_plate.obj"/>
    <mesh name="insert_socket_bezel"
          file="assets/objects/press_devices/meshes/power_strip_socket_bezel.obj"/>
    <material name="insert_white" rgba="0.955 0.960 0.965 1"
              specular="0.24" shininess="0.20"/>
    <material name="insert_socket_blue" rgba="0.57 0.77 0.90 1"
              specular="0.18" shininess="0.15"/>
    <material name="insert_recess" rgba="0.16 0.17 0.18 1"
              specular="0.12" shininess="0.10"/>
    <material name="insert_seam" rgba="0.62 0.64 0.65 1"
              specular="0.14" shininess="0.12"/>
    <material name="charger_body" rgba="0.91 0.92 0.93 1"
              specular="0.30" shininess="0.28"/>
    <material name="charger_seam" rgba="0.35 0.37 0.39 1"/>
    <material name="charger_metal" rgba="0.58 0.60 0.62 1"
              specular="0.80" shininess="0.72"/>
  </asset>
  <default>
    <default class="insert_visual">
      <geom contype="0" conaffinity="0" group="1"/>
    </default>
    <default class="insert_strip_collision">
      <geom rgba="0 0 0 0" friction="1.3 0.02 0.001"
            solref="0.004 1" solimp="0.98 0.995 0.002"/>
    </default>
  </default>
  <worldbody>
{strips}
{chargers}
  </worldbody>
</mujoco>
"""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(xml, encoding="utf-8")


if __name__ == "__main__":
    main()
