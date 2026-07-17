"""Generate lightweight lathed visual meshes for the 550 mL water bottle."""

from __future__ import annotations

import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "assets" / "objects" / "nongfu_water_bottle"
SEGMENTS = 64

# (height, radius) in metres. Small radius changes reproduce the grip ribs
# and the tapered shoulder of a common 550 mL Nongfu Spring PET bottle.
PROFILE = (
    (0.000, 0.0245),
    (0.003, 0.0285),
    (0.008, 0.0310),
    (0.016, 0.0320),
    (0.027, 0.0320),
    (0.034, 0.0308),
    (0.040, 0.0320),
    (0.055, 0.0320),
    (0.062, 0.0310),
    (0.069, 0.0320),
    (0.146, 0.0320),
    (0.153, 0.0312),
    (0.160, 0.0305),
    (0.167, 0.0285),
    (0.174, 0.0255),
    (0.181, 0.0215),
    (0.187, 0.0170),
    (0.193, 0.0140),
    (0.204, 0.0140),
)


def _normal(profile_index: int, theta: float) -> tuple[float, float, float]:
    before = PROFILE[max(0, profile_index - 1)]
    after = PROFILE[min(len(PROFILE) - 1, profile_index + 1)]
    dr_dz = (after[1] - before[1]) / max(1e-9, after[0] - before[0])
    scale = 1.0 / math.sqrt(1.0 + dr_dz * dr_dz)
    return math.cos(theta) * scale, math.sin(theta) * scale, -dr_dz * scale


def write_bottle() -> None:
    lines = ["# Procedural 550 mL PET bottle shell; units are metres"]
    for z, radius in PROFILE:
        for column in range(SEGMENTS + 1):
            theta = 2.0 * math.pi * column / SEGMENTS
            lines.append(f"v {radius * math.cos(theta):.8f} {radius * math.sin(theta):.8f} {z:.8f}")
    for row in range(len(PROFILE)):
        for column in range(SEGMENTS + 1):
            lines.append(f"vt {column / SEGMENTS:.8f} {row / (len(PROFILE) - 1):.8f}")
    for row in range(len(PROFILE)):
        for column in range(SEGMENTS + 1):
            theta = 2.0 * math.pi * column / SEGMENTS
            nx, ny, nz = _normal(row, theta)
            lines.append(f"vn {nx:.8f} {ny:.8f} {nz:.8f}")
    stride = SEGMENTS + 1
    for row in range(len(PROFILE) - 1):
        for column in range(SEGMENTS):
            a = row * stride + column + 1
            b, c, d = a + 1, a + stride + 1, a + stride
            lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
            lines.append(f"f {a}/{a}/{a} {c}/{c}/{c} {d}/{d}/{d}")
    (OUTPUT / "bottle_shell.obj").write_text("\n".join(lines) + "\n", encoding="ascii")


def write_label_sleeve() -> None:
    radius, lower, upper = 0.03235, 0.073, 0.147
    lines = ["# Open label sleeve with wraparound UV coordinates"]
    for z in (lower, upper):
        for column in range(SEGMENTS + 1):
            # Put the centre of the printed label on the +X face, which is
            # presented to the calibrated front camera in the workcell.
            theta = 2.0 * math.pi * column / SEGMENTS - math.pi
            lines.append(f"v {radius * math.cos(theta):.8f} {radius * math.sin(theta):.8f} {z:.8f}")
    for row in range(2):
        for column in range(SEGMENTS + 1):
            lines.append(f"vt {column / SEGMENTS:.8f} {row:.8f}")
            theta = 2.0 * math.pi * column / SEGMENTS - math.pi
            lines.append(f"vn {math.cos(theta):.8f} {math.sin(theta):.8f} 0.00000000")
    stride = SEGMENTS + 1
    for column in range(SEGMENTS):
        a, b = column + 1, column + 2
        d, c = a + stride, b + stride
        lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
        lines.append(f"f {a}/{a}/{a} {c}/{c}/{c} {d}/{d}/{d}")
    (OUTPUT / "label_sleeve.obj").write_text("\n".join(lines) + "\n", encoding="ascii")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_bottle()
    write_label_sleeve()
