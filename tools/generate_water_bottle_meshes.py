"""Generate lightweight visual meshes for the project's water-bottle library."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "assets" / "objects" / "water_bottles"


@dataclass(frozen=True)
class BottleSpec:
    name: str
    profile: tuple[tuple[float, float], ...]
    label_lower: float
    label_upper: float
    shape_power: float = 2.0
    segments: int = 64


SPECS = (
    BottleSpec(
        "nongfu_550",
        (
            (0.000, 0.0245), (0.003, 0.0285), (0.008, 0.0310),
            (0.016, 0.0320), (0.027, 0.0320), (0.034, 0.0308),
            (0.040, 0.0320), (0.055, 0.0320), (0.062, 0.0310),
            (0.069, 0.0320), (0.146, 0.0320), (0.153, 0.0312),
            (0.160, 0.0305), (0.167, 0.0285), (0.174, 0.0255),
            (0.181, 0.0215), (0.187, 0.0170), (0.193, 0.0140),
            (0.204, 0.0140),
        ),
        0.073,
        0.147,
    ),
    BottleSpec(
        "cestbon_555",
        (
            (0.000, 0.0250), (0.004, 0.0295), (0.010, 0.0320),
            (0.020, 0.0325), (0.032, 0.0325), (0.039, 0.0310),
            (0.046, 0.0325), (0.058, 0.0325), (0.065, 0.0312),
            (0.072, 0.0325), (0.146, 0.0325), (0.154, 0.0315),
            (0.162, 0.0295), (0.170, 0.0260), (0.178, 0.0215),
            (0.185, 0.0170), (0.191, 0.0140), (0.202, 0.0140),
        ),
        0.073,
        0.145,
    ),
    BottleSpec(
        "ganten_570",
        (
            (0.000, 0.0260), (0.004, 0.0305), (0.011, 0.0335),
            (0.021, 0.0340), (0.037, 0.0340), (0.047, 0.0325),
            (0.057, 0.0340), (0.157, 0.0340), (0.166, 0.0325),
            (0.175, 0.0300), (0.184, 0.0265), (0.193, 0.0220),
            (0.201, 0.0175), (0.208, 0.0145), (0.215, 0.0145),
        ),
        0.067,
        0.157,
        shape_power=3.6,
        segments=64,
    ),
)


def _superellipse(theta: float, power: float) -> tuple[float, float]:
    exponent = 2.0 / power
    cosine, sine = math.cos(theta), math.sin(theta)
    x = math.copysign(abs(cosine) ** exponent, cosine)
    y = math.copysign(abs(sine) ** exponent, sine)
    return x, y


def _normal(spec: BottleSpec, index: int, theta: float) -> tuple[float, float, float]:
    before = spec.profile[max(0, index - 1)]
    after = spec.profile[min(len(spec.profile) - 1, index + 1)]
    dr_dz = (after[1] - before[1]) / max(1e-9, after[0] - before[0])
    exponent = 2.0 / spec.shape_power
    cosine, sine = math.cos(theta), math.sin(theta)
    dx = -exponent * max(abs(cosine), 1e-8) ** (exponent - 1.0) * sine
    dy = exponent * max(abs(sine), 1e-8) ** (exponent - 1.0) * cosine
    x, y = _superellipse(theta, spec.shape_power)
    radius = spec.profile[index][1]
    tangent_theta = (radius * dx, radius * dy, 0.0)
    tangent_z = (dr_dz * x, dr_dz * y, 1.0)
    nx = tangent_theta[1] * tangent_z[2]
    ny = -tangent_theta[0] * tangent_z[2]
    nz = tangent_theta[0] * tangent_z[1] - tangent_theta[1] * tangent_z[0]
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    return nx / norm, ny / norm, nz / norm


def _write_surface(spec: BottleSpec, *, label: bool) -> None:
    profile = (
        ((spec.label_lower, spec.profile[3][1] + 0.00035),
         (spec.label_upper, spec.profile[3][1] + 0.00035))
        if label else spec.profile
    )
    lines = [f"# Procedural {'label sleeve' if label else 'PET shell'} for {spec.name}"]
    for z, radius in profile:
        for column in range(spec.segments + 1):
            theta = 2.0 * math.pi * column / spec.segments - (math.pi if label else 0.0)
            x, y = _superellipse(theta, spec.shape_power)
            lines.append(f"v {radius * x:.8f} {radius * y:.8f} {z:.8f}")
    for row in range(len(profile)):
        for column in range(spec.segments + 1):
            lines.append(f"vt {column / spec.segments:.8f} {row / (len(profile) - 1):.8f}")
    for row in range(len(profile)):
        source_index = min(len(spec.profile) - 1, 3 if label else row)
        for column in range(spec.segments + 1):
            theta = 2.0 * math.pi * column / spec.segments - (math.pi if label else 0.0)
            nx, ny, nz = _normal(spec, source_index, theta)
            lines.append(f"vn {nx:.8f} {ny:.8f} {nz:.8f}")
    stride = spec.segments + 1
    for row in range(len(profile) - 1):
        for column in range(spec.segments):
            a = row * stride + column + 1
            b, c, d = a + 1, a + stride + 1, a + stride
            lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
            lines.append(f"f {a}/{a}/{a} {c}/{c}/{c} {d}/{d}/{d}")
    filename = "label_sleeve.obj" if label else "bottle_shell.obj"
    path = OUTPUT / spec.name / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


if __name__ == "__main__":
    for bottle in SPECS:
        _write_surface(bottle, label=False)
        _write_surface(bottle, label=True)
