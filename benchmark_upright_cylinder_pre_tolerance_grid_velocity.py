"""Evaluate a two-axis PRE tolerance grid with the shared task backend.

The two varied axes are selected from the positive directional PRE release
maxima recorded by an earlier greedy experiment.  Each grid coordinate is an
independent reduction from that observed maximum.  The exact fully-reduced
endpoint is always included even when it is not an integer multiple of the
requested grid step.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from benchmark_full_trajectory_block_sqp_delta_q import _run_episode
from benchmark_pre_tolerance_velocity_search import _write_json
from benchmark_upright_cylinder_pre_tolerance_greedy_velocity import (
    DIRECTION_ORDER,
    TASK_SUBCATEGORIES,
    velocity_only_objective,
)
from benchmark_white_region_pre_tolerance_velocity_search import _task


_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def _reduction_values(maximum_deg: float, step_deg: float) -> list[float]:
    """Return 0, step, ... and the exact maximum without duplicates."""
    if maximum_deg <= 0.0:
        return [0.0]
    values = np.arange(0.0, maximum_deg, step_deg, dtype=float).tolist()
    if not values or not np.isclose(values[-1], maximum_deg, atol=1.0e-12):
        values.append(float(maximum_deg))
    return values


def _run_point(
    task: Any,
    seed: int,
    layout_path: str,
    output_dir: str,
    initial_bounds_deg: list[float],
    axis_x: int,
    axis_y: int,
    reduction_x_deg: float,
    reduction_y_deg: float,
    reference_velocity_rad_s: float,
    solver_max_iterations: int,
) -> dict[str, Any]:
    os.environ.update(_THREAD_ENV)
    bounds = np.asarray(initial_bounds_deg, dtype=float)
    bounds[axis_x] = max(0.0, bounds[axis_x] - reduction_x_deg)
    bounds[axis_y] = max(0.0, bounds[axis_y] - reduction_y_deg)
    point_name = (
        f"x_{reduction_x_deg:08.4f}_y_{reduction_y_deg:08.4f}"
        .replace(".", "p")
    )
    point_dir = Path(output_dir) / "points" / point_name
    try:
        result = _run_episode(
            task,
            seed,
            30.0,
            0,
            point_dir,
            "single",
            1,
            pre_tolerance_bounds_deg=bounds,
            objective_settings=velocity_only_objective(),
            custom_layout_path=layout_path,
            single_max_iterations=solver_max_iterations,
        )
        success = bool(result.get("single_sqp_success"))
        velocity = (
            float(result["single_sqp_metrics"]["mean_joint_velocity_rad_s"])
            if success else None
        )
        return {
            "success": success,
            "reduction_x_deg": float(reduction_x_deg),
            "reduction_y_deg": float(reduction_y_deg),
            "pre_tolerance_bounds_deg": bounds.tolist(),
            "mean_joint_velocity_rad_s": velocity,
            "velocity_delta_from_reference_rad_s": (
                velocity - reference_velocity_rad_s
                if velocity is not None else None
            ),
            "failed_knot": result.get("single_sqp_failed_knot"),
            "failure_status": result.get("single_sqp_failure_status"),
            "artifact": str(point_dir / "result.json"),
        }
    except Exception as error:
        return {
            "success": False,
            "reduction_x_deg": float(reduction_x_deg),
            "reduction_y_deg": float(reduction_y_deg),
            "pre_tolerance_bounds_deg": bounds.tolist(),
            "mean_joint_velocity_rad_s": None,
            "velocity_delta_from_reference_rad_s": None,
            "failed_knot": None,
            "failure_status": f"{type(error).__name__}: {error}",
            "artifact": str(point_dir / "result.json"),
        }


def _load_cases(summary_path: Path) -> list[dict[str, Any]]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cases = []
    for row in summary["seed_results"]:
        initial = np.asarray(
            row["initial_observed_pre_directional_max_deg"], dtype=float,
        )
        positive = np.flatnonzero(initial > 1.0e-12)
        if len(positive) != 2:
            raise ValueError(
                f"{row['case_name']} must have exactly two positive PRE "
                f"directional maxima, got {positive.tolist()}"
            )
        reference = row.get("kinematic_reference")
        if reference is None:
            raise ValueError(f"{row['case_name']} has no kinematic reference")
        cases.append({
            "case_name": row["case_name"],
            "seed": int(row["seed"]),
            "custom_layout_path": row["custom_layout_path"],
            "initial_bounds_deg": initial.tolist(),
            "axes": positive.tolist(),
            "reference": reference,
            "nominal_zero_tolerance_success": row.get(
                "nominal_zero_tolerance_success"
            ),
            "nominal_zero_tolerance_velocity_rad_s": row.get(
                "nominal_zero_tolerance_velocity_rad_s"
            ),
        })
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-summary", type=Path, required=True,
        help="summary.json from the preceding greedy experiment",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
    )
    parser.add_argument("--step-deg", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--solver-max-iterations", type=int, default=200)
    args = parser.parse_args()
    if args.step_deg <= 0.0 or args.workers <= 0:
        raise ValueError("step-deg and workers must be positive")
    if args.solver_max_iterations <= 0:
        raise ValueError("solver-max-iterations must be positive")

    cases = _load_cases(args.source_summary)
    task_id = "geometry_region_cylinder_upright"
    task = _task(task_id, TASK_SUBCATEGORIES[task_id])
    case_records: list[dict[str, Any]] = []
    for case_index, case in enumerate(cases, start=1):
        axis_x, axis_y = case["axes"]
        initial = case["initial_bounds_deg"]
        x_values = _reduction_values(initial[axis_x], args.step_deg)
        y_values = _reduction_values(initial[axis_y], args.step_deg)
        case_root = args.output_dir / case["case_name"]
        jobs = [
            (x_value, y_value)
            for x_value in x_values
            for y_value in y_values
        ]
        points: list[dict[str, Any]] = []
        reference_velocity = float(
            case["reference"]["mean_joint_velocity_rad_s"]
        )
        pending_jobs: list[tuple[float, float]] = []
        for x_value, y_value in jobs:
            point_name = (
                f"x_{x_value:08.4f}_y_{y_value:08.4f}".replace(".", "p")
            )
            artifact = case_root / "points" / point_name / "result.json"
            worker_failure = (
                case_root / "points" / point_name / "worker_failure.json"
            )
            if worker_failure.is_file():
                points.append(json.loads(worker_failure.read_text(encoding="utf-8")))
                continue
            if not artifact.is_file():
                pending_jobs.append((x_value, y_value))
                continue
            result = json.loads(artifact.read_text(encoding="utf-8"))
            success = bool(result.get("single_sqp_success"))
            velocity = (
                float(result["single_sqp_metrics"]["mean_joint_velocity_rad_s"])
                if success else None
            )
            bounds = np.asarray(initial, dtype=float)
            bounds[axis_x] = max(0.0, bounds[axis_x] - x_value)
            bounds[axis_y] = max(0.0, bounds[axis_y] - y_value)
            points.append({
                "success": success,
                "reduction_x_deg": float(x_value),
                "reduction_y_deg": float(y_value),
                "pre_tolerance_bounds_deg": bounds.tolist(),
                "mean_joint_velocity_rad_s": velocity,
                "velocity_delta_from_reference_rad_s": (
                    velocity - reference_velocity
                    if velocity is not None else None
                ),
                "failed_knot": result.get("single_sqp_failed_knot"),
                "failure_status": result.get("single_sqp_failure_status"),
                "artifact": str(artifact),
            })
        if points:
            print(
                f"[{case_index}/{len(cases)}] {case['case_name']} "
                f"reused={len(points)} pending={len(pending_jobs)}",
                flush=True,
            )
        if args.workers == 1:
            for completed, (x_value, y_value) in enumerate(
                pending_jobs, start=1,
            ):
                with ProcessPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(
                        _run_point,
                        task,
                        case["seed"],
                        case["custom_layout_path"],
                        str(case_root),
                        initial,
                        axis_x,
                        axis_y,
                        x_value,
                        y_value,
                        reference_velocity,
                        args.solver_max_iterations,
                    )
                    try:
                        point = future.result()
                    except BrokenProcessPool:
                        bounds = np.asarray(initial, dtype=float)
                        bounds[axis_x] = max(0.0, bounds[axis_x] - x_value)
                        bounds[axis_y] = max(0.0, bounds[axis_y] - y_value)
                        point_name = (
                            f"x_{x_value:08.4f}_y_{y_value:08.4f}"
                            .replace(".", "p")
                        )
                        failure_path = (
                            case_root / "points" / point_name
                            / "worker_failure.json"
                        )
                        point = {
                            "success": False,
                            "reduction_x_deg": float(x_value),
                            "reduction_y_deg": float(y_value),
                            "pre_tolerance_bounds_deg": bounds.tolist(),
                            "mean_joint_velocity_rad_s": None,
                            "velocity_delta_from_reference_rad_s": None,
                            "failed_knot": None,
                            "failure_status": "worker_process_terminated",
                            "artifact": str(failure_path),
                        }
                        _write_json(failure_path, point)
                points.append(point)
                print(
                    f"[{case_index}/{len(cases)}] {case['case_name']} "
                    f"[{completed:02d}/{len(pending_jobs):02d}] "
                    f"dx={point['reduction_x_deg']:.4f} "
                    f"dy={point['reduction_y_deg']:.4f} "
                    f"success={point['success']}",
                    flush=True,
                )
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures = {
                    executor.submit(
                        _run_point,
                        task,
                        case["seed"],
                        case["custom_layout_path"],
                        str(case_root),
                        initial,
                        axis_x,
                        axis_y,
                        x_value,
                        y_value,
                        reference_velocity,
                        args.solver_max_iterations,
                    ): (x_value, y_value)
                    for x_value, y_value in pending_jobs
                }
                for completed, future in enumerate(
                    as_completed(futures), start=1,
                ):
                    point = future.result()
                    points.append(point)
                    print(
                        f"[{case_index}/{len(cases)}] {case['case_name']} "
                        f"[{completed:02d}/{len(pending_jobs):02d}] "
                        f"dx={point['reduction_x_deg']:.4f} "
                        f"dy={point['reduction_y_deg']:.4f} "
                        f"success={point['success']}",
                        flush=True,
                    )
        points.sort(key=lambda point: (
            point["reduction_x_deg"], point["reduction_y_deg"]
        ))
        feasible = [point for point in points if point["success"]]
        best = min(
            feasible,
            key=lambda point: point["mean_joint_velocity_rad_s"],
            default=None,
        )
        record = {
            **case,
            "axis_x_index": axis_x,
            "axis_x_direction": DIRECTION_ORDER[axis_x],
            "axis_y_index": axis_y,
            "axis_y_direction": DIRECTION_ORDER[axis_y],
            "x_reductions_deg": x_values,
            "y_reductions_deg": y_values,
            "shape": [len(x_values), len(y_values)],
            "point_count": len(points),
            "feasible_point_count": len(feasible),
            "failed_point_count": len(points) - len(feasible),
            "best_point": best,
            "points": points,
        }
        _write_json(case_root / "grid.json", record)
        case_records.append(record)

    payload = {
        "experiment": "upright_cylinder_two_layout_pre_tolerance_2d_grid",
        "task_id": task_id,
        "source_summary": str(args.source_summary.resolve()),
        "step_deg": args.step_deg,
        "endpoint_policy": "include_exact_full_reduction",
        "workers": args.workers,
        "solver_max_iterations_per_knot": args.solver_max_iterations,
        "objective_weights": asdict(velocity_only_objective()),
        "direction_order": list(DIRECTION_ORDER),
        "cases": case_records,
    }
    _write_json(args.output_dir / "summary.json", payload)
    print(f"Saved: {args.output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
