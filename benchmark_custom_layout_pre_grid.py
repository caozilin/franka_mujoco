"""Exhaustive 6-direction PRE grids and zero/full-background axis slices."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from tasktol.data.annotation_io import discover, write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV, _run_condition
from tasktol.control.ipopt import IpoptSettings
from tasktol.control.task_space.objective import ObjectiveSettings
from tasktol.counterfactual.runner import CounterfactualTrialSpec, run_counterfactual_trial
from tasktol.tolerance.frame import TOLERANCE_FRAME_MODE_REALTIME_NOMINAL
from tasktol.tolerance.grid import descending_aligned_caps

DIRECTIONS = ("Rx-", "Rx+", "Ry-", "Ry+", "Rz-", "Rz+")


def grid_levels(peaks: list[float], step: float) -> list[list[float]]:
    if len(peaks) != 6 or not 0 < step <= 30:
        raise ValueError("Require six peaks and a positive step no greater than 30")
    values = np.asarray(peaks, dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Release peaks must be finite and nonnegative")
    values[np.isclose(values, 30, atol=1e-5, rtol=0)] = 30
    return [list(reversed(descending_aligned_caps(min(float(v), 30), step))) for v in values]


def point_key(caps: list[float] | tuple[float, ...]) -> str:
    return "pre_" + "_".join(f"{float(v):g}" for v in caps)


def effective_caps(caps, mask) -> list[float]:
    return [float(v) if mask[i // 2] else 0.0 for i, v in enumerate(caps)]


def slice_requests(config: dict) -> dict[str, list[dict]]:
    result = {}
    for background in (0, 30):
        curves = []
        for dimension, levels in enumerate(config["levels_deg"]):
            points = []
            for value in levels:
                requested = [float(background)] * 6
                requested[dimension] = value
                actual = effective_caps(requested, config["pre_mask"])
                points.append({"selected_cap_deg": value, "requested_pre_caps_deg": requested,
                               "pre_caps_deg": actual, "point_key": point_key(actual)})
            curves.append({"direction": DIRECTIONS[dimension], "dimension": dimension,
                           "background_deg": background, "points": points})
        result[str(background)] = curves
    return result


def point_requests(config: dict) -> dict[str, list[float]]:
    requests = {point_key(cap): list(cap) for cap in product(*config["levels_deg"])}
    for curves in slice_requests(config).values():
        for curve in curves:
            for p in curve["points"]:
                requests[p["point_key"]] = p["pre_caps_deg"]
    # The full background anchor can lie outside every measured peak range.
    anchor = effective_caps([30] * 6, config["pre_mask"])
    requests[point_key(anchor)] = anchor
    return requests


def run_trial(config: dict, caps: list[float] | None, *, strict: bool = False,
              retry_runtime_errors: bool = False) -> dict:
    os.environ.update(_THREAD_ENV)
    root = Path(config["root"])
    key = "nominal_strict" if strict else ("baseline_30" if caps is None else point_key(caps))
    selected_stage = config.get("search_stage")
    if selected_stage is not None:
        if selected_stage not in ("pregrasp", "postgrasp"):
            raise ValueError("Invalid search stage")
        selected_caps = effective_caps([30.0] * 6, config["stage_mask"]) if caps is None else list(caps)
        pre_caps = selected_caps if selected_stage == "pregrasp" else config["fixed_pre_caps_deg"]
        post_caps = selected_caps if selected_stage == "postgrasp" else config["fixed_post_caps_deg"]
        if any(len(stage) != 6 or any(not math.isfinite(v) or not 0 <= v <= 30 for v in stage) for stage in (pre_caps, post_caps)):
            raise ValueError("Explicit stage bounds must remain within 0..30 degrees")
        if not strict and caps is not None:
            key = selected_stage + "_" + "_".join(f"{float(v):g}" for v in caps)
    path = root / "trials" / f"{key}.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if cached["config_sha256"] != config["config_sha256"]:
            raise ValueError(f"Changed trial configuration: {path}")
        if not retry_runtime_errors or not cached["runtime_error"]:
            return cached
        attempt = 1
        while (archive := root / "trials" / f"{key}_runtime_error_{attempt:03d}.json").exists():
            attempt += 1
        write_json(archive, cached)
    case = config["case"]
    row = {"point_key": key, "config_sha256": config["config_sha256"],
           "pre_caps_deg": [0.0] * 6 if strict else caps,
           "post_caps_deg": [0.0] * 6 if strict else config.get("post_caps_deg"),
           "runtime_error": False}
    if selected_stage is not None:
        row.update(search_stage=selected_stage,
                   selected_caps_deg=[0.0]*6 if strict else selected_caps,
                   pre_caps_deg=[0.0]*6 if strict else list(pre_caps),
                   post_caps_deg=[0.0]*6 if strict else list(post_caps))
    try:
        constraint_only = config.get("constraint_only_clearance_recording", False)
        if config.get("kinematic_continue_after_table_contact", False) and (
            not constraint_only or config.get("execution_mode") != "kinematic"
        ):
            raise ValueError("Uncensored table trajectories require kinematic constraint-only annotation")
        if constraint_only and not config.get("record_robot_table_clearance", False):
            raise ValueError("Constraint-only clearance requires the full-trajectory recorder")
        bounds = None if caps is None or strict or selected_stage is not None else tuple(
            tuple(float(v) for v in np.radians(stage))
            for stage in (caps, config["post_caps_deg"])
        )
        if selected_stage is not None and not strict:
            bounds = tuple(tuple(float(v) for v in np.radians(stage)) for stage in (pre_caps, post_caps))
        runtime_path = root / "runtime" / key
        attempt = 1
        while runtime_path.exists():
            runtime_path = root / "runtime" / f"{key}_attempt_{attempt:03d}"
            attempt += 1
        if config.get("execution_mode", "simulation") == "kinematic":
            if selected_stage is None:
                raise ValueError("Kinematic grid trials require explicit PRE/POST bounds")
            payload = _run_kinematic_condition(config, row["pre_caps_deg"], row["post_caps_deg"])
        else:
            payload = _run_condition(
            case["scene_id"], case["runtime_scene"], case["task_id"],
            case["runtime_task"], case["instruction"], case["seed"],
            "strict" if strict else "custom_pre_grid", runtime_path,
            robot_uid=case["robot"], custom_layout_path=config["snapshot"],
            oracle_stage_tolerance_limits_rad=(math.radians(30), math.radians(30)) if caps is None and not strict and selected_stage is None else None,
            oracle_stage_tolerance_bounds_rad=bounds,
            objective_settings_override=replace(ObjectiveSettings.delta_q_squared_only(), ema_release_loss_weight=0.0),
            tolerance_frame_mode=TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
            environment_randomization=False, preset_horizon=1,
            record_robot_table_clearance=config.get("record_robot_table_clearance", False),
            robot_table_clearance_failure_m=0.0 if constraint_only else config["clearance_m"],
            ipopt_settings=IpoptSettings(max_iterations=20, max_cpu_time_s=1e6),
            )
        success = bool(payload["task_success"] and not payload["optimizer_rejected_frames"])
        reason = "optimizer_failure" if payload["optimizer_rejected_frames"] else payload["termination_reason"]
        if constraint_only:
            minimum = payload["robot_table_clearance"]["distribution"]["minimum_m"]
            complete = bool(payload["executor_finished"] and not payload["optimizer_rejected_frames"] and
                            payload["frames"] > 0 and payload["trajectory_metric_domains"]["optimized_10hz"]["samples"] == payload["frames"])
            finite_minimum = minimum is not None and math.isfinite(minimum)
            if complete and not finite_minimum:
                raise ValueError("Complete recording needs a finite clearance minimum")
            clearance_pass = minimum >= config["clearance_m"] if finite_minimum else None
            success = success and clearance_pass and complete
            success = bool(success)
            if complete and not clearance_pass:
                reason = "robot_table_clearance"
            elif not complete and reason == "success":
                reason = "incomplete_trajectory"
            row.update(constraint_only_clearance_recording=True, annotation_clearance_pass=clearance_pass,
                       trajectory_complete=complete,
                       solver_completed=payload.get("solver_completed", not bool(payload["optimizer_rejected_frames"])))
        raw_speed = payload["standard_metrics"]["velocity_rad_s"]
        if success and (raw_speed is None or not math.isfinite(raw_speed)):
            raise ValueError("Successful rollout has invalid velocity")
        row.update(success=success, task_success=bool(payload["task_success"]),
                   reason=reason,
                   velocity_rad_s=float(raw_speed) if success else None, rollout=payload)
    except Exception as error:
        row.update(success=False, task_success=False, reason="runtime_error",
                   runtime_error=True, error=f"{type(error).__name__}: {error}", velocity_rad_s=None)
    write_json(path, row)
    return row


def _run_kinematic_condition(config, pre_caps, post_caps):
    """Configure the existing FK backend; only translate its result schema."""
    case = config["case"]
    stages = (pre_caps, post_caps)
    negative = tuple(tuple(caps[::2]) for caps in stages)
    positive = tuple(tuple(caps[1::2]) for caps in stages)
    masks = tuple(tuple(int(negative[s][a] > 0 or positive[s][a] > 0)
                        for a in range(3)) for s in range(2))
    # Search one semantic subtask, keeping every other subtask strict.  The
    # production backend still executes the entire authored plan; no new loop.
    selected = config.get("semantic_subtask_index", 0)
    count = config.get("semantic_subtask_count", 1)
    if type(selected) is not int or type(count) is not int or not 0 <= selected < count:
        raise ValueError("Invalid semantic subtask index/count")
    zero = ((0, 0, 0), (0, 0, 0))
    all_masks = tuple(masks if i == selected else zero for i in range(count))
    all_negative = tuple(negative if i == selected else zero for i in range(count))
    all_positive = tuple(positive if i == selected else zero for i in range(count))
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=case["runtime_scene"], task=case["runtime_task"], robot_uid=case["robot"],
        seed=case["seed"], environment_seed=config.get("environment_seed", -1),
        environment_randomization_probability=config.get("environment_randomization_probability", 0.0),
        angle_deg=0, maximum_frames=600,
        custom_layout_path=config["snapshot"], execution_mode="kinematic",
        kinematic_record_robot_table_clearance=config.get("record_robot_table_clearance", False),
        kinematic_continue_after_table_contact=config.get("kinematic_continue_after_table_contact", False),
        controller_mode="sqp_release" if any(any(m) for m in masks) else "sqp_specific",
        sqp_subtask_stage_rotation_masks=all_masks,
        sqp_subtask_stage_negative_limits_deg=all_negative,
        sqp_subtask_stage_positive_limits_deg=all_positive,
        sqp_loss_profile="delta_q_squared_only", sqp_loss_weights=(1.0, 0.0, 0.0),
        ipopt_max_iterations=config["ipopt_max_iterations"], sqp_max_time_s=0,
    ))
    evaluation = result.evaluation
    if result.termination_reason.startswith("runner_error:"):
        raise RuntimeError(f"{result.termination_reason}: {evaluation.get('error', 'unknown backend exception')}")
    if len(evaluation["sqp_subtask_stage_release_extrema_deg"]) != count:
        raise ValueError("Semantic subtask count differs from the authored plan")
    extrema = evaluation["sqp_subtask_stage_release_extrema_deg"][selected]
    counts = evaluation["sqp_subtask_stage_release_sample_counts"][selected]
    statistics = {
        stage: dict(samples=counts[stage], peak_directional_deg=[
            extrema[stage][side][axis] for axis in range(3) for side in ("negative", "positive")
        ]) for stage in ("pregrasp", "postgrasp")
    }
    metrics = result.trajectory_kinematics
    continue_table = config.get("kinematic_continue_after_table_contact", False)
    non_table_success = (evaluation["kinematic_feasible_without_table"] if continue_table
                         else result.task_success)
    return dict(
        execution_mode="kinematic", backend=evaluation["backend"], physics_steps=evaluation["physics_steps"],
        task_success=non_table_success,
        task_success_semantics=("complete kinematic feasibility without table acceptance; not physical placement"
                                if continue_table else "kinematic feasibility, not physical placement"),
        backend_task_success=result.task_success,
        termination_reason=result.termination_reason,
        executor_finished=evaluation["trajectory_complete"], frames=evaluation["executed_frames"],
        optimizer_rejected_frames=(0 if evaluation.get("planning_feasible") is False
                                   else 0 if evaluation["optimizer_feasible"] else 1),
        solver_completed=False if evaluation.get("planning_feasible") is False else evaluation["optimizer_feasible"],
        release_statistics=statistics, declared_stage_rotation_masks=evaluation["declared_subtask_stage_rotation_masks"][selected],
        semantic_subtask_index=selected,
        subtask_release_statistics=evaluation["sqp_subtask_stage_release_extrema_deg"],
        rotation_release=evaluation.get("sqp_rotation_release"),
        trajectory_metric_domains={"optimized_10hz": metrics},
        standard_metrics={"velocity_rad_s": metrics["mean_joint_velocity_rad_s"],
                          "acceleration_rad_s2": metrics["mean_joint_acceleration_rad_s2"],
                          "mY": metrics["mean_manipulability"],
                          "sigma_min": metrics.get("minimum_sigma_min_velocity_normalized")},
        robot_table_clearance=evaluation.get("robot_table_clearance"),
        clearance_domain=evaluation.get("clearance_domain"), counterfactual_result=asdict(result),
    )


def prepare_grid(config: dict, baseline: dict) -> dict:
    if baseline["runtime_error"]:
        raise RuntimeError(baseline["error"])
    payload = baseline["rollout"]
    pre_mask, post_mask = payload["declared_stage_rotation_masks"]
    peaks = payload["release_statistics"]["pregrasp"]["peak_directional_deg"]
    levels = grid_levels(effective_caps(peaks, pre_mask), config["step_deg"])
    result = {**config, "pre_mask": list(pre_mask), "post_mask": list(post_mask),
              "measured_peak_directional_deg": peaks, "levels_deg": levels,
              "aligned_maximum_deg": [x[-1] for x in levels],
              "post_caps_deg": effective_caps([30] * 6, post_mask),
              "grid_point_count": math.prod(len(x) for x in levels),
              "baseline_success": baseline["success"], "baseline_reason": baseline["reason"]}
    full_caps = effective_caps([30] * 6, pre_mask)
    # The same effective 30-degree point is reused by the upper-background slices.
    copy = {**baseline, "point_key": point_key(full_caps), "pre_caps_deg": full_caps,
            "post_caps_deg": result["post_caps_deg"]}
    write_json(Path(config["root"]) / "trials" / f"{copy['point_key']}.json", copy)
    return result


def compact(row: dict) -> dict:
    return {k: row[k] for k in ("point_key", "pre_caps_deg", "success", "reason",
                               "runtime_error", "velocity_rad_s")}


def fit_slices(config: dict, grid: list[dict], slices: dict, points: dict[str, dict]) -> dict:
    """Predict using slice measurements only; grid outcomes are used for scoring."""
    anchors, curves = {}, {}
    for background in (0, 30):
        anchor_key = point_key(effective_caps([background] * 6, config["pre_mask"]))
        anchor = points[anchor_key]
        anchors[background] = anchor["velocity_rad_s"] if anchor["success"] else None
        curves[background] = [
            {p["selected_cap_deg"]: points[p["point_key"]]["velocity_rad_s"]
             for p in curve["points"]} for curve in slices[str(background)]
        ]
    exact = min((p for p in grid if p["success"]), key=lambda p: (p["velocity_rad_s"], p["point_key"]), default=None)
    predictions = {"zero_background": {}, "full_background": {}, "mean_backgrounds": {}}
    for point in grid:
        caps = point["pre_caps_deg"]
        values = {}
        for background, label in ((0, "zero_background"), (30, "full_background")):
            base = anchors[background]
            terms = [curves[background][i].get(caps[i]) for i in range(6)]
            if base is not None and all(v is not None for v in terms):
                values[label] = base + sum(v - base for v in terms)
                predictions[label][point["point_key"]] = values[label]
        if len(values) == 2:
            predictions["mean_backgrounds"][point["point_key"]] = sum(values.values()) / 2
    results = {}
    by_key = {p["point_key"]: p for p in grid}
    for label, estimates in predictions.items():
        if not estimates:
            results[label] = {"status": "unavailable", "predicted_point_count": 0,
                              "reason": "No complete successful slice support for a grid combination"}
            continue
        key = min(estimates, key=lambda k: (estimates[k], k))
        chosen = by_key[key]
        valid_keys = [k for k in estimates if by_key[k]["success"]]
        errors = [estimates[k] - by_key[k]["velocity_rad_s"] for k in valid_keys]
        regret = chosen["velocity_rad_s"] - exact["velocity_rad_s"] if chosen["success"] and exact else None
        results[label] = {"status": "available", "predicted_point_count": len(estimates),
                          "scored_successful_point_count": len(valid_keys),
                          "predicted_best": {**compact(chosen), "predicted_velocity_rad_s": estimates[key]},
                          "mae_rad_s": float(np.mean(np.abs(errors))) if errors else None,
                          "rmse_rad_s": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                          "speed_regret_rad_s": regret,
                          "relative_speed_regret": regret / exact["velocity_rad_s"] if regret is not None and exact["velocity_rad_s"] else None,
                          "same_optimal_speed": abs(regret) <= 1e-9 if regret is not None else False}
    return results


def finish_case(config: dict) -> dict:
    root = Path(config["root"])
    caps_grid = list(product(*config["levels_deg"]))
    slices = slice_requests(config)
    requests = point_requests(config)
    points = {k: json.loads((root / "trials" / f"{k}.json").read_text()) for k in requests}
    grid = [compact(points[point_key(cap)]) for cap in caps_grid]
    best = min((p for p in grid if p["success"]), key=lambda p: (p["velocity_rad_s"], p["point_key"]), default=None)
    write_json(root / "grid_points.json", {"direction_order": DIRECTIONS, "points": grid})
    saved_slices = {background: [{**curve, "points": [
        {**p, **{k: points[p["point_key"]][k] for k in ("success", "reason", "velocity_rad_s")}}
        for p in curve["points"]]} for curve in curves] for background, curves in slices.items()}
    write_json(root / "axis_slices.json", saved_slices)
    result = {"task_id": config["case"]["task_id"], "layout_name": config["case"]["layout_name"],
              "direction_order": DIRECTIONS, "measured_peak_directional_deg": config["measured_peak_directional_deg"],
              "aligned_maximum_deg": config["aligned_maximum_deg"], "grid_point_count": len(grid),
              "grid_success_count": sum(p["success"] for p in grid),
              "unique_effective_simulations": len(points), "baseline_success": config["baseline_success"],
              "baseline_reason": config["baseline_reason"], "best_successful_grid_point": best,
              "runtime_errors": sum(p["runtime_error"] for p in points.values()),
              "fit_validation": fit_slices(config, grid, slices, points)}
    write_json(root / "summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-root", type=Path, default=Path("custom_layouts"))
    parser.add_argument("--output", type=Path, default=Path("analysis_results/custom_layout_pre_grid_5deg_20261007"))
    parser.add_argument("--step-deg", type=float, default=5)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--clearance-m", type=float, default=0.005)
    args = parser.parse_args()
    if args.workers < 1 or args.step_deg <= 0 or not math.isclose(30 / args.step_deg, round(30 / args.step_deg)) or args.clearance_m < 0:
        parser.error("Require positive workers, a step dividing 30, and nonnegative clearance")
    cases = discover(args.layout_root)
    configs = []
    for case in cases:
        root = (args.output / case["task_id"] / case["layout_name"]).resolve()
        snapshot = root / "layout.json"
        layout = json.loads(Path(case["source_path"]).read_text())
        if snapshot.exists() and json.loads(snapshot.read_text()) != layout:
            raise ValueError(f"Changed layout: {snapshot}")
        write_json(snapshot, layout)
        config = {"case": case, "root": str(root), "snapshot": str(snapshot),
                  "step_deg": args.step_deg, "clearance_m": args.clearance_m,
                  "frame_mode": TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
                  "objective": "squared_delta_q_only; EMA release=0", "ipopt_max_iterations": 20,
                  "ipopt_max_cpu_time_s": 1e6, "post_policy": "declared axes at 30 degrees",
                  "direction_order": DIRECTIONS, "grid_peak_statistic": "pregrasp.peak_directional_deg"}
        config["config_sha256"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        path = root / "base_config.json"
        normalized = json.loads(json.dumps(config))
        if path.exists() and json.loads(path.read_text()) != normalized:
            raise ValueError(f"Changed experiment config: {path}")
        write_json(path, config)
        configs.append(config)
    write_json(args.output / "manifest.json", {"configs": configs, "workers": args.workers})
    prepared, errors = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        baselines = {pool.submit(run_trial, c, None): c for c in configs}
        for future in as_completed(baselines):
            config = baselines[future]
            try:
                ready = prepare_grid(config, future.result())
                write_json(Path(ready["root"]) / "grid_config.json", ready)
                prepared.append(ready)
                print(f"BASE {ready['case']['task_id']}/{ready['case']['layout_name']} "
                      f"peaks={ready['measured_peak_directional_deg']} grid={ready['grid_point_count']} "
                      f"success={ready['baseline_success']}", flush=True)
            except Exception as error:
                record = {"task_id": config["case"]["task_id"], "layout_name": config["case"]["layout_name"],
                          "error": f"{type(error).__name__}: {error}"}
                errors.append(record)
                write_json(Path(config["root"]) / "preparation_error.json", record)
                print(f"PREPARATION ERROR {record}", flush=True)
        jobs = []
        for config in prepared:
            requests = point_requests(config)
            jobs.extend((config, caps) for caps in requests.values())
        print(f"GRID AND SLICES {len(jobs)} unique effective points across {len(prepared)} cases", flush=True)
        pending = [pool.submit(run_trial, config, caps) for config, caps in jobs]
        failures = 0
        for n, future in enumerate(as_completed(pending), 1):
            row = future.result()
            failures += not row["success"]
            if n % 10 == 0 or n == len(jobs):
                write_json(args.output / "progress.json", {"completed": n, "expected": len(jobs), "failed": failures})
                print(f"POINTS {n}/{len(jobs)} failed={failures}", flush=True)
    results = [finish_case(config) for config in sorted(prepared, key=lambda c: (c["case"]["task_id"], c["case"]["layout_name"]))]
    write_json(args.output / "summary.json", {"layout_count": len(cases), "completed_cases": len(results),
                                               "preparation_errors": errors, "results": results})
    print(f"COMPLETE {args.output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
