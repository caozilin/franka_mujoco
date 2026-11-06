"""Measure PRE grids independently per semantic subtask, without grid rollouts.

Only the selected subtask uses authored PRE/POST axes at +/-30 degrees.
Other subtasks are strict, so earlier released trajectories cannot contaminate
the selected subtask's starting state. Execution remains in the shared backend.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path

from tasktol.data.annotation_io import write_json
from benchmark_custom_layout_pre_grid import effective_caps, grid_levels, point_requests, slice_requests, point_key
from benchmark_full_tolerance_success import run_seed, task_config
from tasktol.data.task_sets import training_tasks
from tasktol.tolerance.context import long_task_subtask_stage_rotation_masks
from tasktol.tolerance.frame import TOLERANCE_FRAME_MODE_REALTIME_NOMINAL


def long_tasks() -> dict[str, tuple]:
    return {task.task_id: masks for _, task in training_tasks()
            if (masks := long_task_subtask_stage_rotation_masks(task.runtime_task))}


def cost_from_statistics(statistics: dict | None, mask, step: float = 5) -> dict:
    if statistics is None or statistics["samples"] == 0:
        return {"status": "unobserved", "grid_point_count": None,
                "effective_dimensions": None, "aligned_maximum_deg": None}
    peaks = statistics["peak_directional_deg"]
    levels = grid_levels(effective_caps(peaks, mask), step)
    config = {"levels_deg": levels, "pre_mask": mask}
    slices = {p["point_key"] for curves in slice_requests(config).values()
              for curve in curves for p in curve["points"]}
    slices.add(point_key(effective_caps([30] * 6, mask)))
    return {"status": "observed", "samples": statistics["samples"],
            "measured_peak_directional_deg": peaks,
            "aligned_maximum_deg": [values[-1] for values in levels],
            "level_counts": [len(values) for values in levels],
            "effective_dimensions": sum(len(values) > 1 for values in levels),
            "grid_point_count": math.prod(len(values) for values in levels),
            "grid_and_slices_with_anchor_point_count": len(point_requests(config)),
            "slices_with_anchor_point_count": len(slices)}


def collect_trial(task_id: str, seed: int, subtask_index: int, output: str) -> dict:
    root = Path(output) / f"subtask_{subtask_index:02d}"
    config = {"robot": "panda", "tolerance_frame_mode": TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
              "oracle_release_subtask_index": subtask_index,
              "pre_post_limit_deg": 30, "other_subtasks_limit_deg": 0,
              "loss": "squared_delta_q_only; EMA release=0", "preset_horizon": 1,
              "ipopt_max_iterations": 20, "ipopt_max_cpu_time_s": 1e6,
              "robot_table_clearance_failure_m": 0.0, "environment_randomization": False,
              "statistics_schema": "semantic_subtask_v1"}
    row = run_seed(task_config(task_id), seed, str(root), config, retry_runtime_errors=True)
    label, masks = long_tasks()[task_id][subtask_index]
    selected = None
    if not row["runtime_error"]:
        records = row["rollout"]["subtask_release_statistics"]
        selected = next(record for record in records if record["subtask_index"] == subtask_index)
        for record in records:
            if record["subtask_index"] != subtask_index:
                if any(any(axes) for axes in record["observed_release_axes"].values()):
                    raise ValueError("Release leaked into a non-selected subtask")
    statistics = None if selected is None or not selected["observed"] else selected["release_statistics"]["pregrasp"]
    cost = {"task_id": task_id, "seed": seed, "subtask_index": subtask_index,
            "label": label, "pre_mask": list(masks[0]), "post_mask": list(masks[1]),
            "full_task_success": row["success"], "reason": row["reason"],
            "runtime_error": row["runtime_error"],
            "pre_completed": bool(selected and selected["completed_stages"]["pregrasp"]),
            "source": str((root / task_id / f"seed_{seed:03d}" / "result.json").resolve()),
            **cost_from_statistics(statistics, masks[0])}
    write_json(root / task_id / f"seed_{seed:03d}" / "pre_search_cost.json", cost)
    return cost


def aggregate_costs(rows: list[dict]) -> dict:
    observed = [row for row in rows if row["grid_point_count"] is not None]
    return {"subtask_instances": len(rows), "observed": len(observed),
            "unobserved": len(rows) - len(observed),
            "grid_point_count_known": sum(row["grid_point_count"] for row in observed),
            "grid_point_count_complete": (sum(row["grid_point_count"] for row in observed)
                                          if len(rows) == len(observed) else None),
            "grid_and_slices_with_anchor_point_count_known": sum(
                row["grid_and_slices_with_anchor_point_count"] for row in observed),
            "slices_with_anchor_point_count_known": sum(row["slices_with_anchor_point_count"] for row in observed),
            "effective_dimension_histogram": dict(sorted(Counter(row["effective_dimensions"] for row in observed).items())),
            "worst_observed_subtask_instances": sorted(observed, key=lambda row: row["grid_point_count"], reverse=True)[:20],
            "unobserved_instances": [row for row in rows if row["grid_point_count"] is None]}


def analyze(output: Path, source_report: Path, seeds: int) -> dict:
    previous = json.loads(source_report.read_text())
    roots = [Path(previous["sources"][key]) for key in
             ("release_recheck_root", "release_original_root", "release_remaining_root")]
    long = long_tasks()
    rows = []
    for task in previous["tasks"]:
        task_id = task["task_id"]
        for seed in range(seeds):
            if task_id in long:
                for index in range(len(long[task_id])):
                    path = output / f"subtask_{index:02d}" / task_id / f"seed_{seed:03d}" / "pre_search_cost.json"
                    if not path.exists():
                        raise ValueError(f"Missing resampled trial: {path}")
                    rows.append(json.loads(path.read_text()))
            else:
                path = next(path for root in roots if (path := root / task_id / f"seed_{seed:03d}" / "result.json").exists())
                old = json.loads(path.read_text())
                payload = old["rollout"]
                mask = payload["declared_stage_rotation_masks"][0]
                rows.append({"task_id": task_id, "seed": seed, "subtask_index": 0,
                             "label": "Subtask 1", "source": str(path),
                             "full_task_success": old["success"], "reason": old["reason"],
                             "pre_completed": None,
                             **cost_from_statistics(payload["release_statistics"]["pregrasp"], mask)})
    tasks = []
    for task in previous["tasks"]:
        task_id = task["task_id"]
        selected = [row for row in rows if row["task_id"] == task_id]
        seed_rows = []
        for seed in range(seeds):
            stages = [row for row in selected if row["seed"] == seed]
            complete = all(row["grid_point_count"] is not None for row in stages)
            seed_rows.append({"seed": seed, "complete": complete,
                              "grid_point_count_known": sum(row["grid_point_count"] or 0 for row in stages),
                              "subtask_effective_dimensions": [row["effective_dimensions"] for row in stages],
                              "subtask_grid_point_counts": [row["grid_point_count"] for row in stages]})
        tasks.append({"task_id": task_id, **aggregate_costs(selected),
                      "subtask_count": len(long.get(task_id, (None,))),
                      "worst_seeds": sorted(seed_rows, key=lambda row: row["grid_point_count_known"], reverse=True)[:10],
                      "subtasks": [{"subtask_index": index, "label": stages[0]["label"], **aggregate_costs(stages)}
                                   for index in range(len(long.get(task_id, (None,))))
                                   if (stages := [row for row in selected if row["subtask_index"] == index])]})
    report = {"definition": "For each subtask independently, mask PRE running release extrema, cap at 30 deg, floor to 5 deg (snap 30 within 1e-5 deg), enumerate six directional bounds including zero; add costs across subtasks, never multiply or merge their peaks. Other subtasks use zero tolerance. Missing PRE data is unknown, not zero.",
              "grid_step_deg": 5, "sampled_long_task_trials": sum(len(v) for v in long.values()) * seeds,
              "sources": {"single_task_report": str(source_report.resolve()), "resampled_long_tasks": str(output.resolve())},
              "overall": aggregate_costs(rows),
              "tasks": sorted(tasks, key=lambda task: task["grid_point_count_known"], reverse=True),
              "instances": rows}
    write_json(output / "pre_search_cost_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("analysis_results/subtask_pre_search_cost_20261007"))
    parser.add_argument("--source-report", type=Path, default=Path("analysis_results/strict_all_training_20260928_2500seeds/full30_velocity_comparison.json"))
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.seeds <= 100 or args.workers < 1:
        parser.error("seeds must be in [1,100], workers must be positive")
    jobs = [(task, seed, index) for seed in range(args.seeds)
            for task, descriptors in long_tasks().items() for index in range(len(descriptors))]
    manifest = {"seeds": list(range(args.seeds)), "workers": args.workers, "jobs": jobs,
                "semantics": "Only selected semantic subtask PRE/POST uses +/-30; all others strict; contact-only failure; no grid search."}
    path = args.output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError("Existing experiment manifest differs")
    write_json(path, manifest)
    if not args.analyze_only:
        rows = []
        print(f"Running {len(jobs)} isolated-subtask trials, {args.workers} workers", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(collect_trial, task, seed, index, str(args.output.resolve())) for task, seed, index in jobs]
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                write_json(args.output / "progress.json", {"expected": len(jobs), "completed": len(rows),
                                                          "observed": sum(r["status"] == "observed" for r in rows),
                                                          "runtime_errors": sum(r["runtime_error"] for r in rows)})
                print(f'{len(rows)}/{len(jobs)} {row["task_id"]} seed={row["seed"]} subtask={row["subtask_index"]}: {row["status"]}, grid={row["grid_point_count"]}, reason={row["reason"]}', flush=True)
    report = analyze(args.output, args.source_report, args.seeds)
    print(json.dumps({key: value for key, value in report["overall"].items() if key not in ("worst_observed_subtask_instances", "unobserved_instances")}), flush=True)


if __name__ == "__main__":
    main()
