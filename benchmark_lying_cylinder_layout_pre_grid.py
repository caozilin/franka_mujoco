"""Annotate one imported lying-cylinder layout and scan its PRE release grid.

Every point uses :class:`MuJoCoVLABenchmarkEnvironment`, the same formal
execution backend as the UI.  The two varied coordinates are the dominant
signed directions of the two most active PRE rotation axes in the 30-degree
baseline rollout.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from benchmark_geometry_metric_diagnostics import _run_condition
from benchmark_upright_cylinder_pre_tolerance_greedy_velocity import (
    DIRECTION_ORDER,
    velocity_only_objective,
)
from tasktol.config import TELEOP_DT
from tasktol.data.task_sets import training_tasks
from tasktol.tasks.evaluation.predicates import ROBOT_TABLE_CLEARANCE_M
from tasktol.tolerance.grid import aligned_reduction_values


TASK_ID = "geometry_region_cylinder_lying"
LAYOUT_PATH = Path(
    "custom_layouts/Geometry_Region_-_Lying_Cylinder/layout_01.json"
)
_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _task() -> tuple[Any, Any]:
    for scene, task in training_tasks():
        if task.task_id == TASK_ID:
            return scene, task
    raise RuntimeError(f"Training task is not registered: {TASK_ID}")


def _velocity(result: dict[str, Any]) -> float:
    movement = result["trajectory_metric_domains"]["optimized_10hz"][
        "mean_joint_movement_rad"
    ]
    return float(movement) / TELEOP_DT


def _reduction_values(maximum_deg: float, step_deg: float) -> list[float]:
    return list(aligned_reduction_values(maximum_deg, step_deg))


def _bounds_tuple(values: np.ndarray) -> tuple[float, float, float, float, float, float]:
    radians = np.radians(np.asarray(values, dtype=float))
    return tuple(float(value) for value in radians)  # type: ignore[return-value]


def _run(
    output_dir: Path,
    condition: str,
    *,
    pre_bounds_deg: np.ndarray | None = None,
    post_bounds_deg: np.ndarray | None = None,
) -> dict[str, Any]:
    scene, task = _task()
    exact_bounds = None
    if pre_bounds_deg is not None and post_bounds_deg is not None:
        exact_bounds = (
            _bounds_tuple(pre_bounds_deg),
            _bounds_tuple(post_bounds_deg),
        )
    return _run_condition(
        scene.scene_id,
        scene.runtime_scene,
        task.task_id,
        task.runtime_task,
        task.instructions[0],
        -1,
        condition,
        output_dir,
        robot_uid="panda",
        oracle_stage_tolerance_bounds_rad=exact_bounds,
        custom_layout_path=LAYOUT_PATH.resolve(),
        objective_settings_override=velocity_only_objective(),
        record_robot_table_clearance=True,
        robot_table_clearance_failure_m=ROBOT_TABLE_CLEARANCE_M,
    )


def _point_worker(payload: dict[str, Any]) -> dict[str, Any]:
    os.environ.update(_THREAD_ENV)
    root = Path(payload["root"])
    pre = np.asarray(payload["initial_pre_bounds_deg"], dtype=float)
    post = np.asarray(payload["post_bounds_deg"], dtype=float)
    axis_x = int(payload["direction_x"])
    axis_y = int(payload["direction_y"])
    reduction_x = float(payload["reduction_x_deg"])
    reduction_y = float(payload["reduction_y_deg"])
    pre[axis_x] = max(0.0, pre[axis_x] - reduction_x)
    pre[axis_y] = max(0.0, pre[axis_y] - reduction_y)
    name = f"x_{reduction_x:08.4f}_y_{reduction_y:08.4f}".replace(".", "p")
    artifact = root / "points" / name
    record_path = artifact / "point.json"
    if record_path.exists():
        return json.loads(record_path.read_text(encoding="utf-8"))
    try:
        result = _run(
            artifact / "rollout",
            "directional_grid",
            pre_bounds_deg=pre,
            post_bounds_deg=post,
        )
        task_success = bool(result["task_success"])
        optimizer_status_counts = result["optimizer_status_counts"]
        optimizer_success = all(
            "terminated successfully" in status.lower()
            or "acceptable" in status.lower()
            for status in optimizer_status_counts
        )
        success = bool(task_success and optimizer_success)
        velocity = _velocity(result)
        record = {
            "success": success,
            "task_success": task_success,
            "optimizer_success": optimizer_success,
            "termination_reason": (
                result["termination_reason"]
                if optimizer_success else "optimizer_failure"
            ),
            "reduction_x_deg": reduction_x,
            "reduction_y_deg": reduction_y,
            "pre_tolerance_bounds_deg": pre.tolist(),
            "mean_joint_velocity_rad_s": velocity,
            "optimizer_status_counts": optimizer_status_counts,
            "robot_table_clearance": result["robot_table_clearance"],
            "release_statistics": result["release_statistics"],
        }
    except Exception as error:
        record = {
            "success": False,
            "task_success": False,
            "optimizer_success": False,
            "termination_reason": f"{type(error).__name__}: {error}",
            "reduction_x_deg": reduction_x,
            "reduction_y_deg": reduction_y,
            "pre_tolerance_bounds_deg": pre.tolist(),
            "mean_joint_velocity_rad_s": None,
            "optimizer_status_counts": {},
            "robot_table_clearance": None,
            "release_statistics": None,
        }
    _write_json(record_path, record)
    return record


def _dominant_directions(release: dict[str, Any]) -> tuple[int, int]:
    cumulative = np.asarray(release["cumulative_directional_deg"], dtype=float)
    axis_scores = cumulative.reshape(3, 2).sum(axis=1)
    axes = np.argsort(axis_scores)[-2:][::-1]
    directions = []
    for axis in axes:
        pair = cumulative[2 * axis:2 * axis + 2]
        directions.append(2 * int(axis) + int(np.argmax(pair)))
    return int(directions[0]), int(directions[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step-deg", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.step_deg) or args.step_deg <= 0.0:
        parser.error("--step-deg must be positive")
    root = args.output_dir or Path("benchmark_results") / (
        "lying_cylinder_layout01_pre_grid_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    root.mkdir(parents=True, exist_ok=False)

    baseline = _run(root / "baseline_30deg", "release_30deg")
    nominal = _run(root / "nominal_strict", "strict")
    pre_release = baseline["release_statistics"]["pregrasp"]
    directions = _dominant_directions(pre_release)
    initial_pre = np.asarray(pre_release["peak_directional_deg"], dtype=float)
    post_bounds = np.asarray(
        baseline["stage_tolerance_bounds_deg"]["postgrasp"], dtype=float,
    )
    annotation = {
        "task_id": TASK_ID,
        "robot_uid": "panda",
        "seed": -1,
        "custom_layout_path": str(LAYOUT_PATH.resolve()),
        "grid_step_deg": float(args.step_deg),
        "direction_order": list(DIRECTION_ORDER),
        "selected_direction_indices": list(directions),
        "selected_directions": [DIRECTION_ORDER[index] for index in directions],
        "initial_pre_directional_bounds_deg": initial_pre.tolist(),
        "post_directional_bounds_deg": post_bounds.tolist(),
        "baseline_30deg": baseline,
        "nominal_strict": nominal,
        "baseline_velocity_rad_s": _velocity(baseline),
        "nominal_velocity_rad_s": _velocity(nominal),
    }
    _write_json(root / "annotation.json", annotation)
    if args.baseline_only:
        print(json.dumps({
            "output_dir": str(root),
            "selected_directions": annotation["selected_directions"],
            "initial_pre_directional_bounds_deg": initial_pre.tolist(),
            "baseline_success": baseline["task_success"],
            "nominal_success": nominal["task_success"],
        }, ensure_ascii=False, indent=2))
        return

    reductions_x = _reduction_values(initial_pre[directions[0]], args.step_deg)
    reductions_y = _reduction_values(initial_pre[directions[1]], args.step_deg)
    payloads = [{
        "root": str(root),
        "initial_pre_bounds_deg": initial_pre.tolist(),
        "post_bounds_deg": post_bounds.tolist(),
        "direction_x": directions[0],
        "direction_y": directions[1],
        "reduction_x_deg": x,
        "reduction_y_deg": y,
    } for x in reductions_x for y in reductions_y]
    points = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_point_worker, payload) for payload in payloads]
        for index, future in enumerate(as_completed(futures), start=1):
            points.append(future.result())
            if index % 10 == 0 or index == len(futures):
                print(f"completed {index}/{len(futures)}", flush=True)
                _write_json(root / "points.partial.json", points)

    successful = [
        point for point in points
        if point["success"] and point["mean_joint_velocity_rad_s"] is not None
    ]
    reference = min(
        successful,
        key=lambda item: (
            item["reduction_x_deg"] + item["reduction_y_deg"],
            max(item["reduction_x_deg"], item["reduction_y_deg"]),
            item["reduction_x_deg"],
        ),
    )
    reference_velocity = reference["mean_joint_velocity_rad_s"]
    for point in points:
        velocity = point["mean_joint_velocity_rad_s"]
        point["velocity_change_rad_s"] = (
            None if velocity is None or reference_velocity is None
            else float(velocity - reference_velocity)
        )
    best = min(successful, key=lambda item: item["mean_joint_velocity_rad_s"])
    summary = {
        **{key: value for key, value in annotation.items()
           if key not in ("baseline_30deg", "nominal_strict")},
        "grid_shape": [len(reductions_x), len(reductions_y)],
        "point_count": len(points),
        "successful_point_count": len(successful),
        "grid_origin_velocity_rad_s": reference_velocity,
        "best_successful_point": best,
        "points": sorted(
            points,
            key=lambda item: (item["reduction_x_deg"], item["reduction_y_deg"]),
        ),
    }
    _write_json(root / "summary.json", summary)
    print(json.dumps({
        "output_dir": str(root),
        "selected_directions": annotation["selected_directions"],
        "grid_shape": summary["grid_shape"],
        "successful_point_count": len(successful),
        "best_successful_point": best,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
