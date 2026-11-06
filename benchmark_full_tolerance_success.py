"""Run a strict or full-30-degree rollout on selected training tasks per seed.

Uses the same maintained execution path as the existing geometry diagnostics;
no tolerance search, custom layout or extra simulation loop.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
import json
import math
import os
from pathlib import Path
from typing import Any

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV, _run_condition
from tasktol.control.ipopt import IpoptSettings
from tasktol.control.task_space.objective import ObjectiveSettings
from tasktol.data.task_sets import training_tasks
from tasktol.tasks.planning.types import PREGRASP_CLEARANCE_M
from tasktol.tolerance.frame import TOLERANCE_FRAME_MODE_REALTIME_NOMINAL

TASK_IDS = ("geometry_region_cylinder_upright", "geometry_region_box_upright", "geometry_plate_ball")


def selected_task_ids(task_set: str) -> tuple[str, ...]:
    registered = tuple(task.task_id for _, task in training_tasks())
    if task_set == "original":
        return TASK_IDS
    if task_set == "remaining":
        return tuple(task_id for task_id in registered if task_id not in TASK_IDS)
    if task_set == "all":
        return registered
    raise ValueError(f"Unknown task set: {task_set}")


def task_config(task_id: str) -> dict[str, str]:
    matches = [(scene, task) for scene, task in training_tasks() if task.task_id == task_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one registered training task: {task_id}")
    scene, task = matches[0]
    return {"scene_id": scene.scene_id, "runtime_scene": scene.runtime_scene,
            "task_id": task.task_id, "runtime_task": task.runtime_task,
            "instruction": task.instructions[0]}


def classify(payload: dict[str, Any]) -> tuple[bool, str]:
    if payload["optimizer_rejected_frames"]:
        return False, "optimizer_failure"
    if not payload["task_success"]:
        return False, payload["termination_reason"]
    return True, "success"


def run_seed(task: dict, seed: int, output: str, config: dict, *, retry_runtime_errors: bool = False) -> dict:
    os.environ.update(_THREAD_ENV)
    root = Path(output) / task["task_id"] / f"seed_{seed:03d}"
    path = root / "result.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if cached["task_id"] != task["task_id"] or cached["seed"] != seed or cached["config"] != config:
            raise ValueError(f"Incompatible existing trial: {path}")
        if not retry_runtime_errors or not cached["runtime_error"]:
            return cached
        attempt = 1
        while (archive := root / f"runtime_error_{attempt:03d}.json").exists():
            attempt += 1
        write_json(archive, cached)
    row = {**task, "seed": seed, "config": config}
    try:
        condition = config.get("condition", "release_30deg")
        if condition not in ("strict", "release_30deg"):
            raise ValueError(f"Unknown rollout condition: {condition}")
        runtime_path = root / "runtime"
        attempt = 1
        while runtime_path.exists():
            runtime_path = root / f"runtime_attempt_{attempt:03d}"
            attempt += 1
        payload = _run_condition(
            task["scene_id"], task["runtime_scene"], task["task_id"],
            task["runtime_task"], task["instruction"], seed,
            condition, runtime_path, robot_uid=config["robot"],
            oracle_stage_tolerance_limits_rad=(
                (math.radians(30), math.radians(30)) if condition == "release_30deg" else None
            ),
            objective_settings_override=replace(ObjectiveSettings.delta_q_squared_only(),
                                                ema_release_loss_weight=0.0),
            tolerance_frame_mode=config["tolerance_frame_mode"],
            robot_table_clearance_failure_m=0.0,
            environment_randomization=False,
            preset_horizon=1,
            oracle_release_subtask_index=config.get("oracle_release_subtask_index"),
            ipopt_settings=IpoptSettings(max_iterations=20, max_cpu_time_s=1e6),
        )
        success, reason = classify(payload)
        row.update(success=success, reason=reason, task_success=payload["task_success"],
                   optimizer_rejected_frames=payload["optimizer_rejected_frames"],
                   frames=payload["frames"], runtime_error=False, rollout=payload)
    except Exception as error:
        row.update(success=False, reason="runtime_error", task_success=False,
                   runtime_error=True, error=f"{type(error).__name__}: {error}")
    write_json(path, row)
    return row


def summary(rows: list[dict], expected_per_task: int,
            task_ids: tuple[str, ...] = TASK_IDS) -> dict:
    unknown = {row["task_id"] for row in rows} - set(task_ids)
    if unknown:
        raise ValueError(f"Results outside selected task set: {sorted(unknown)}")
    tasks = []
    for task_id in task_ids:
        selected = sorted((row for row in rows if row["task_id"] == task_id), key=lambda r: r["seed"])
        if len({row["seed"] for row in selected}) != len(selected):
            raise ValueError(f"Duplicate seed results: {task_id}")
        tasks.append({"task_id": task_id, "expected": expected_per_task,
                      "completed": len(selected), "success": sum(row["success"] for row in selected),
                      "failed": sum(not row["success"] for row in selected),
                      "runtime_errors": sum(row["runtime_error"] for row in selected),
                      "failure_reasons": dict(Counter(row["reason"] for row in selected if not row["success"])),
                      "successful_seeds": [row["seed"] for row in selected if row["success"]],
                      "failed_seeds": [row["seed"] for row in selected if not row["success"]]})
    return {"expected": len(task_ids)*expected_per_task, "completed": len(rows),
            "success": sum(row["success"] for row in rows),
            "failed": sum(not row["success"] for row in rows), "tasks": tasks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--robot", default="panda")
    parser.add_argument("--task-set", choices=("original", "remaining", "all"),
                        default="original", help="remaining excludes the original three tasks")
    parser.add_argument("--tasks", nargs="+", help="Explicit registered training task IDs")
    parser.add_argument("--condition", choices=("release_30deg", "strict"),
                        default="release_30deg")
    parser.add_argument("--output", type=Path, default=Path("analysis_results") /
                        ("full30_success_"+datetime.now().strftime("%Y%m%d_%H%M%S")))
    args = parser.parse_args()
    if args.workers < 1 or args.seeds < 1 or args.start_seed < 0:
        parser.error("workers/seeds must be positive; start seed must be nonnegative")
    task_ids = tuple(args.tasks) if args.tasks else selected_task_ids(args.task_set)
    if len(set(task_ids)) != len(task_ids):
        parser.error("Task IDs must be unique")
    for task_id in task_ids:
        task_config(task_id)
    config = {"robot": args.robot, "pregrasp_clearance_m": PREGRASP_CLEARANCE_M,
              "tolerance_frame_mode": TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
              "pre_post_limit_deg": 30, "release_scope": "task-declared axes, bilateral",
              "loss": "squared_delta_q_only; EMA release=0", "ipopt_max_iterations": 20,
              "ipopt_max_cpu_time_s": 1e6, "preset_horizon": 1,
              "robot_table_clearance_failure_m": 0.0, "environment_randomization": False,
              "solver_failure_policy": "any rejected optimizer frame fails",
              "contact_failure_policy": "native non-positive contacts only"}
    if args.condition == "strict":
        config.update(condition="strict", pre_post_limit_deg=0, release_scope="none")
    manifest = {"config": config, "tasks": [task_config(task_id) for task_id in task_ids],
                "seeds": list(range(args.start_seed, args.start_seed+args.seeds)), "workers": args.workers}
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Existing experiment configuration differs")
    write_json(manifest_path, manifest)
    rows = []
    total_trials = len(task_ids) * args.seeds
    print(f"Running {total_trials} {args.condition} trials, {args.workers} workers: {args.output}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_seed, task, seed, str(args.output.resolve()), config)
                   for task in manifest["tasks"] for seed in manifest["seeds"]]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            totals = summary(rows, args.seeds, task_ids)
            write_json(args.output / "summary.json", totals)
            print(f'{len(rows)}/{total_trials} {row["task_id"]} seed={row["seed"]}: '
                  f'{row["reason"]}; success={totals["success"]} failed={totals["failed"]}', flush=True)
    print(json.dumps(summary(rows, args.seeds, task_ids), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
