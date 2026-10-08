"""Render recorded PRE grids with actual tolerance-cap XY and local drag 3D.

No simulations, network requests or external scripts are used. Mesh cells must
have four successful corners; failed runs have no displayed velocity or height.
Other PRE sides and POST bounds remain fixed; raw records are not modified.
Four Opt 10 Hz metrics (velocity, acceleration, mean Yoshikawa mY and trajectory
minimum full-Jacobian sigma_min) can be
selected independently. A single metric uses its dimensional delta; overlays
use percent change from each metric's successful zero-tolerance nominal trial.
Left drag turns clockwise viewed from above; right drag reverses it.
Up/down drag changes elevation, including below the XY plane, without flipping.
Shift/right-button drag pans; the wheel zooms. Controls are embedded locally.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from tasktol.config import TELEOP_DT

METRICS = (
    ("velocity", "速度", "rad/s", "mean_joint_movement_rad", False),
    ("acceleration", "加速度", "rad/s²", "mean_joint_acceleration_rad_s2", False),
    ("manipulability", "mY", "", "mean_manipulability", True),
    ("sigma_min", "σmin", "", "minimum_sigma_min_full", True),
)


def metric_values(result: dict) -> dict:
    summary = result["trajectory_metric_domains"]["optimized_10hz"]
    for _, label, _, field, _ in METRICS:
        if summary.get(field) is None:
            raise ValueError(f"Missing recorded metric: {label} ({field})")
    values = {key: float(summary[field]) / (TELEOP_DT if key == "velocity" else 1)
              for key, _, _, field, _ in METRICS}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Non-finite kinematic metric")
    return values


def load_nominal_metrics(config: dict) -> dict:
    trials = Path(config["source_config"]["custom_layout_path"]).parent / "trials"
    candidates = [json.loads(path.read_text()) for path in sorted(trials.glob("trial_*.json"))]
    nominal = [trial for trial in candidates
               if not any(value for stage in trial["bounds_deg"] for value in stage)]
    if len(nominal) != 1 or not nominal[0]["success"] or nominal[0]["optimizer_rejected_frames"]:
        raise ValueError("Expected exactly one successful, zero-tolerance nominal trial")
    values = metric_values(nominal[0])
    if not math.isclose(values["velocity"], config["nominal_velocity_rad_s"], abs_tol=1e-10):
        raise ValueError("Nominal metrics do not match the recorded grid baseline")
    return values


def panel(source: dict, identifier: str, nominal: dict) -> dict:
    directions = source["direction_indices"]
    points = [{"x": p["pre_bounds_deg"][directions[0]],
               "y": p["pre_bounds_deg"][directions[1]],
               "z": p["velocity_change_rad_s"] if p["success"] else None,
               "v": p["mean_joint_velocity_rad_s"] if p["success"] else None,
               "success": p["success"], "reason": p["termination_reason"],
               "index": p["grid_index"]} for p in source["points"]]
    if len(points) != source["grid_shape"][0]*source["grid_shape"][1]:
        raise ValueError("Incomplete grid")
    valid = [p for p in points if p["success"] and p["z"] is not None]
    indices = {tuple(p["index"]): i for i, p in enumerate(valid)}
    mesh = {key: [] for key in ("i", "j", "k")}
    for ix in range(source["grid_shape"][0]-1):
        for iy in range(source["grid_shape"][1]-1):
            corners = [(ix, iy), (ix+1, iy), (ix+1, iy+1), (ix, iy+1)]
            if not all(c in indices for c in corners):
                continue
            ids = [indices[c] for c in corners]
            for triangle in ((ids[0], ids[1], ids[2]), (ids[0], ids[2], ids[3])):
                for key, index in zip(("i", "j", "k"), triangle):
                    mesh[key].append(index)
    best = min(valid, key=lambda p: p["v"]) if valid else None
    sides = ("Rx−", "Rx+", "Ry−", "Ry+", "Rz−", "Rz+")
    fixed = [f"{sides[i]}={v:.3f}°" for i, v in enumerate(source["initial_pre_bounds_deg"])
             if i not in directions and v > 1e-6]
    fixed_label = "固定 PRE：" + ("，".join(fixed) if fixed else "其余方向均为 0°")
    post_label = "POST=[" + ",".join(f"{v:g}" for v in source["post_bounds_deg"]) + "]°"
    series = []
    for key, label, unit, _, higher_is_better in METRICS:
        baseline = nominal[key]
        samples = []
        for raw, point in zip(source["points"], points):
            if not point["success"] or point["z"] is None:
                continue
            value = metric_values(raw["rollout"])[key]
            delta = value - baseline
            samples.append({**point, "v": value, "z": delta,
                            "relative": 100 * delta / abs(baseline) if baseline != 0 else None})
        optimum = (max if higher_is_better else min)(samples, key=lambda p: p["v"]) if samples else None
        series.append({"key": key, "label": label, "unit": unit, "nominal": baseline,
                       "higher_is_better": higher_is_better, "points": samples, "best": optimum})
    return {"id": identifier, "axes": source["directions"], "points": points,
            "metrics": series,
            "mesh": mesh, "best": best, "success_count": len(valid),
            "nominal": source["nominal_velocity_rad_s"],
            "xs": sorted(set(p["x"] for p in points)),
            "ys": sorted(set(p["y"] for p in points)),
            "fixed": fixed_label + "；" + post_label}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("analysis_results/coupled_pre_grids_20260927"))
    parser.add_argument("--output", type=Path,
                        help="defaults to <source>/coupled-pre-selected-caps.html")
    args = parser.parse_args()
    if args.output is None:
        args.output = args.source / "coupled-pre-selected-caps.html"
    cases = [("geometry_region_cylinder_upright", "layout_03", "coupled-upright"),
             ("geometry_region_cylinder_lying", "layout_01", "coupled-lying")]
    payload = [panel(json.loads((args.source/task/layout/"summary.json").read_text()), identifier,
                     load_nominal_metrics(json.loads((args.source/task/layout/"config.json").read_text())))
               for task, layout, identifier in cases]
    template = Path(__file__).parent / "tasktol/teleop/templates/coupled_pre_grid.html"
    markup = template.read_text().replace(
        "@@ORBIT_CONTROLS@@", template.with_name("coupled_orbit_controls.js").read_text(),
    ).replace(
        "@@METRIC_SURFACES@@", template.with_name("coupled_metric_surfaces.js").read_text(),
    ).replace("@@DATA@@", json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markup)
    print(args.output)


if __name__ == "__main__":
    main()
