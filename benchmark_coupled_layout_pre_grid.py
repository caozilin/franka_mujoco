"""Scan the two failed custom-layout PRE slices through the formal backend.

The dominant signed direction of each active axis is varied. Other PRE sides
stay at measured peaks; POST stays at its finalized annotation-search bounds.
Align each selected cap down to a step multiple, then simulate to exact zero.
Every point, including failures, is persisted; resume requires identical config.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _run_condition
from benchmark_lying_cylinder_layout_pre_grid import _dominant_directions, _velocity
from benchmark_upright_cylinder_pre_tolerance_greedy_velocity import DIRECTION_ORDER
from tasktol.control.ipopt import IpoptSettings
from tasktol.control.task_space.objective import ObjectiveSettings
from tasktol.tolerance.frame import TOLERANCE_FRAME_MODE_REALTIME_NOMINAL
from tasktol.tolerance.grid import descending_aligned_caps

CASES = (("geometry_region_cylinder_upright", "layout_03"),
         ("geometry_region_cylinder_lying", "layout_01"))


def prepare(source: Path, task_id: str, layout: str, output: Path, step: float) -> dict[str, Any]:
    root = source / task_id / layout
    config = json.loads((root / "config.json").read_text())
    failure = json.loads((root / "annotation/tolerance_annotation_failure.json").read_text())
    stage = next(h for h in failure["search_history"]
                 if h["purpose"] == "subtask_0_pregrasp_masked_axes_30deg")
    requested = np.array([[v for pair in zip(s["negative"], s["positive"]) for v in pair]
                          for s in (stage["bounds_deg"][0]["pregrasp"], stage["bounds_deg"][0]["postgrasp"])])
    trials = [json.loads(p.read_text()) for p in sorted((root / "trials").glob("trial_*.json"))]
    baseline = next(t for t in trials if np.allclose(t["bounds_deg"], requested))
    nominal = next(t for t in trials if not np.any(t["bounds_deg"]))
    directions = _dominant_directions(baseline["release_statistics"]["pregrasp"])
    initial = np.array(baseline["release_statistics"]["pregrasp"]["peak_directional_deg"])
    # A hard 30-degree wall can be reported a few microdegrees below 30 by
    # IPOPT. Snap only numerical wall contact, not ordinary measured peaks.
    initial[np.isclose(initial, 30, atol=1e-5, rtol=0)] = 30.0
    destination = output / task_id / layout
    snapshot = destination / "layout.json"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    layout_payload = json.loads((root / "layout.json").read_text())
    if snapshot.exists() and json.loads(snapshot.read_text()) != layout_payload:
        raise ValueError(f"Changed layout snapshot: {snapshot}")
    write_json(snapshot, layout_payload)
    caps = [list(descending_aligned_caps(initial[d], step)) for d in directions]
    return {
        "task_id": task_id, "layout": layout, "root": str(destination.resolve()),
        "source_config": config, "custom_layout_path": str(snapshot.resolve()),
        "step_deg": step, "direction_indices": list(directions),
        "directions": [DIRECTION_ORDER[d] for d in directions],
        "initial_pre_bounds_deg": initial.tolist(),
        "post_bounds_deg": requested[1].tolist(), "caps_deg": caps,
        "nominal_velocity_rad_s": _velocity(nominal),
        "nominal_success": nominal["success"], "baseline": baseline,
        "grid_shape": [len(c) for c in caps],
        "objective": "squared_delta_q_only; EMA=0; same as source annotation",
        "frame_mode": TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
        "robot_table_clearance_failure_m": 0.005,
        "solver_failure_policy": "any non-publishable optimizer frame fails",
    }


def point_worker(config: dict[str, Any], ix: int, iy: int) -> dict[str, Any]:
    root = Path(config["root"]) / "points" / f"{ix:02d}_{iy:02d}"
    path = root / "point.json"
    if path.exists():
        return json.loads(path.read_text())
    pre = np.array(config["initial_pre_bounds_deg"])
    directions = config["direction_indices"]
    for index, grid_index in enumerate((ix, iy)):
        pre[directions[index]] = config["caps_deg"][index][grid_index]
    reduction = [config["initial_pre_bounds_deg"][d] - pre[d] for d in directions]
    record = {"grid_index": [ix, iy], "reduction_x_deg": reduction[0],
              "reduction_y_deg": reduction[1], "pre_bounds_deg": pre.tolist(),
              "post_bounds_deg": config["post_bounds_deg"]}
    original = config["source_config"]
    try:
        result = _run_condition(
            original["scene_id"], original["runtime_scene"], original["task_id"],
            original["runtime_task"], original["instruction"], original["seed"],
            "directional_grid", root / "rollout", robot_uid=original["robot"],
            oracle_stage_tolerance_bounds_rad=tuple(tuple(float(v) for v in np.radians(b))
                                                   for b in (pre, config["post_bounds_deg"])),
            custom_layout_path=config["custom_layout_path"],
            objective_settings_override=replace(ObjectiveSettings.delta_q_squared_only(),
                                                ema_release_loss_weight=0.0),
            tolerance_frame_mode=config["frame_mode"],
            robot_table_clearance_failure_m=0.005,
            ipopt_settings=IpoptSettings(max_iterations=20, max_cpu_time_s=1e6),
        )
        velocity = _velocity(result)
        record.update(
            success=bool(result["task_success"] and not result["optimizer_rejected_frames"]),
            task_success=result["task_success"],
            optimizer_success=not result["optimizer_rejected_frames"],
            termination_reason="optimizer_failure" if result["optimizer_rejected_frames"] else result["termination_reason"],
            mean_joint_velocity_rad_s=velocity,
            velocity_change_rad_s=velocity-config["nominal_velocity_rad_s"],
            rollout=result,
        )
    except Exception as error:
        record.update(success=False, task_success=False, optimizer_success=False,
                      termination_reason=f"runner_error: {type(error).__name__}: {error}",
                      mean_joint_velocity_rad_s=None, velocity_change_rad_s=None)
    write_json(path, record)
    return record


def save_summary(config: dict[str, Any], points: list[dict[str, Any]]) -> None:
    valid = [p for p in points if p["success"]]
    best = min(valid, key=lambda p: p["mean_joint_velocity_rad_s"]) if valid else None
    write_json(Path(config["root"]) / "summary.json", {
        **config, "points": sorted(points, key=lambda p: p["grid_index"]),
        "point_count": len(points), "success_count": len(valid),
        "best_successful_point": best,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("analysis_results/custom_layout_annotations_20260927"))
    parser.add_argument("--output", type=Path, default=Path("analysis_results/coupled_pre_grids_20260927"))
    parser.add_argument("--step-deg", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    configs = [prepare(args.source, t, l, args.output, args.step_deg) for t, l in CASES]
    points: list[list[dict[str, Any]]] = [[], []]
    jobs = []
    for ci, config in enumerate(configs):
        path = Path(config["root"]) / "config.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError(f"Existing grid has different config: {path}")
        write_json(path, config)
        for ix in range(config["grid_shape"][0]):
            for iy in range(config["grid_shape"][1]):
                jobs.append((ci, ix, iy))
        print(f'{config["task_id"]}/{config["layout"]}: {config["directions"]}, {config["grid_shape"]}', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(point_worker, configs[ci], ix, iy): ci for ci, ix, iy in jobs}
        for n, future in enumerate(as_completed(futures), 1):
            ci = futures[future]
            points[ci].append(future.result())
            if n % 10 == 0 or n == len(jobs):
                for config, rows in zip(configs, points):
                    save_summary(config, rows)
                print(f'completed {n}/{len(jobs)}; success={[sum(p["success"] for p in rows) for rows in points]}', flush=True)


if __name__ == "__main__":
    main()
