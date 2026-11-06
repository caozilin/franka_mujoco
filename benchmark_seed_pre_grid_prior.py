"""Resume exhaustive PRE grids for a history-enriched cohort of four tasks.

Simulation is delegated to the existing grid trial entry point and shared
execution backend. Only scheduling, cohort selection and result summaries live
here. POST remains at the task-declared 30-degree limits.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
from itertools import product, zip_longest
import json
import math
import os
from pathlib import Path
import random
import time

from tasktol.data.annotation_io import write_json
from benchmark_custom_layout_pre_grid import DIRECTIONS, compact, point_key, prepare_grid, run_trial
from benchmark_full_tolerance_success import task_config
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from tasktol.tolerance.frame import TOLERANCE_FRAME_MODE_REALTIME_NOMINAL

TASK_IDS = ("geometry_region_cylinder_lying", "adjust_cylindrical_bottle",
            "adjust_rectangular_bottle", "cylinder_to_narrow_box")
TASK_NAMES = ("躺下圆柱→白色区域", "扶圆柱瓶", "扶长方体瓶", "圆柱→窄盒")
DEFAULT_OUTPUT = Path("analysis_results/seed_pre_grid_prior_5deg_20261007")
DEFAULT_HISTORY = Path("analysis_results/strict_all_training_20260928_2500seeds/full30_velocity_comparison.json")


def select_seeds(pairs: list[dict], count: int = 50, selection_seed: int = 20261007) -> dict:
    selected = {}
    for i, task_id in enumerate(TASK_IDS):
        rows = [r for r in pairs if r["task_id"] == task_id]
        if len({r["seed"] for r in rows}) != len(rows) or len(rows) < count:
            raise ValueError(f"Insufficient or duplicate historical seeds: {task_id}")
        rng = random.Random(selection_seed + i)
        worse = sorted((r for r in rows if r["outcome"] == "worse"),
                       key=lambda r: (-r["relative_change_vs_strict"], r["seed"]))
        failures = sorted((r for r in rows if not r["release_success"]), key=lambda r: r["seed"])
        ordinary = sorted((r for r in rows if r["release_success"] and r["outcome"] != "worse"),
                          key=lambda r: r["seed"])
        rng.shuffle(failures)
        rng.shuffle(ordinary)
        chosen = (worse + failures + ordinary)[:count]
        selected[task_id] = [{**r, "selection_category": (
            "historical_velocity_worse" if r["outcome"] == "worse" else
            "historical_full30_failed" if not r["release_success"] else "ordinary_fill")}
            for r in sorted(chosen, key=lambda r: r["seed"])]
    return selected


def code_fingerprint() -> str:
    digest = hashlib.sha256()
    paths = sorted(Path("tasktol").rglob("*.py")) + [
        Path("benchmark_geometry_metric_diagnostics.py"), Path("benchmark_custom_layout_pre_grid.py")]
    for path in paths:
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def initialize(output: Path, history: Path, count: int, step: float, clearance: float) -> list[dict]:
    historical = json.loads(history.read_text())
    chosen = select_seeds(historical["pairs"], count)
    fingerprint = code_fingerprint()
    configs = []
    for task_id, seeds in chosen.items():
        for selected in seeds:
            case = {**task_config(task_id), "seed": selected["seed"], "robot": "panda"}
            config = {"case": case, "root": str((output / task_id / f"seed_{case['seed']:03d}").resolve()),
                      "snapshot": None, "step_deg": step, "clearance_m": clearance,
                      "frame_mode": TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
                      "objective": "squared_delta_q_only; EMA release=0", "preset_horizon": 1,
                      "ipopt_max_iterations": 20, "ipopt_max_cpu_time_s": 1e6,
                      "post_policy": "declared axes at 30 degrees", "direction_order": DIRECTIONS,
                      "grid_peak_statistic": "pregrasp.peak_directional_deg",
                      "code_sha256": fingerprint}
            config["config_sha256"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
            path = Path(config["root"]) / "base_config.json"
            normalized = json.loads(json.dumps(config))
            if path.exists() and json.loads(path.read_text()) != normalized:
                raise ValueError(f"Changed simulation config: {path}")
            write_json(path, config)
            configs.append(config)
    manifest = {"history": str(history.resolve()), "history_sha256": hashlib.sha256(history.read_bytes()).hexdigest(),
                "selection_seed": 20261007, "selection_policy": "all worse first, shuffled failures, shuffled ordinary fill",
                "cohort": chosen, "configs": configs,
                "scope": "Cartesian PRE grid 0..floor(measured full30 PRE peak/step)*step; fixed POST30; strict reference separate",
                "sample_scope": "history-enriched cohort, not uniform population sampling"}
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError("Changed cohort or simulation configuration")
    write_json(path, manifest)
    return configs


def read_trial(config: dict, key: str) -> dict | None:
    path = Path(config["root"]) / "trials" / f"{key}.json"
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    if row["config_sha256"] != config["config_sha256"]:
        raise ValueError(f"Incompatible cached point: {path}")
    return row


def needed(config: dict, key: str) -> bool:
    row = read_trial(config, key)
    return row is None or row["runtime_error"]


def finish_case(config: dict) -> dict | None:
    grid = []
    for caps in product(*config["levels_deg"]):
        row = read_trial(config, point_key(caps))
        if row is None or row["runtime_error"]:
            return None
        grid.append(compact(row))
    nominal = read_trial(config, "nominal_strict")
    if nominal is None or nominal["runtime_error"]:
        return None
    successful = [p for p in grid if p["success"]]
    best = min(successful, key=lambda p: (p["velocity_rad_s"], p["point_key"]), default=None)
    near = {}
    for epsilon in (0.01, 0.05, 0.10):
        near[str(epsilon)] = [p["point_key"] for p in successful
                             if p["velocity_rad_s"] <= best["velocity_rad_s"] * (1 + epsilon) + 1e-12]
    payload = read_trial(config, "baseline_30")["rollout"]
    sub = payload.get("subtask_release_statistics", [])
    result = {"task_id": config["case"]["task_id"], "seed": config["case"]["seed"],
              "config_sha256": config["config_sha256"], "aligned_maximum_deg": config["aligned_maximum_deg"],
              "measured_peak_directional_deg": config["measured_peak_directional_deg"],
              "effective_dimensions": sum(len(x) > 1 for x in config["levels_deg"]),
              "grid_point_count": len(grid), "grid_success_count": len(successful),
              "failure_reasons": dict(Counter(p["reason"] for p in grid if not p["success"])),
              "full30_success": config["baseline_success"], "full30_reason": config["baseline_reason"],
              "full30_pre_completed": sub[0].get("completed_stages", []) if sub else None,
              "nominal": compact(nominal), "best": best, "near_optimal_keys": near,
              "best_improvement_vs_nominal": ((nominal["velocity_rad_s"] - best["velocity_rad_s"]) /
                  nominal["velocity_rad_s"]) if best and nominal["success"] and nominal["velocity_rad_s"] else None}
    write_json(Path(config["root"]) / "grid_points.json", {"direction_order": DIRECTIONS, "points": grid})
    write_json(Path(config["root"]) / "summary.json", result)
    return result


def schedule(pool, jobs, args, start):
    """Bound in-flight work and stop dispatch before the shell time limit."""
    iterator = iter(jobs)
    pending = {}
    completed = 0
    exhausted = False
    while pending or not exhausted:
        while not exhausted and len(pending) < args.workers:
            if time.monotonic() - start >= args.budget_seconds or completed + len(pending) >= args.max_new_trials:
                exhausted = True
                break
            try:
                config, caps, strict = next(iterator)
            except StopIteration:
                exhausted = True
                break
            future = pool.submit(run_trial, config, caps, strict=strict, retry_runtime_errors=True)
            pending[future] = (config, caps, strict)
        if not pending:
            break
        ready, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
        for future in ready:
            config, _, _ = pending.pop(future)
            row = future.result()
            completed += 1
            print(f"TRIAL {completed} {config['case']['task_id']} seed={config['case']['seed']} "
                  f"{row['point_key']} {row['reason']}", flush=True)
            write_json(args.output / "progress.json", {"pid": os.getpid(),
                "batch_completed": completed, "elapsed_seconds": time.monotonic() - start,
                "last_task": config["case"]["task_id"], "last_seed": config["case"]["seed"],
                "last_point": row["point_key"], "last_reason": row["reason"]})
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--seeds-per-task", type=int, default=50)
    parser.add_argument("--step-deg", type=float, default=5)
    parser.add_argument("--clearance-m", type=float, default=0.005)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--budget-seconds", type=float, default=420)
    parser.add_argument("--max-new-trials", type=int, default=10000)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--analyze-on-complete", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.seeds_per_task, args.budget_seconds, args.max_new_trials) <= 0 or not 0 < args.step_deg <= 30 or args.clearance_m < 0:
        parser.error("Require positive counts/budget/step and nonnegative clearance")
    os.environ.update(_THREAD_ENV)
    configs = initialize(args.output, args.history, args.seeds_per_task, args.step_deg, args.clearance_m)
    print("COHORT " + json.dumps({t: dict(Counter(r['selection_category'] for r in
        json.loads((args.output / 'manifest.json').read_text())['cohort'][t])) for t in TASK_IDS}), flush=True)
    if args.prepare_only:
        return
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(c, None, False) for c in configs if needed(c, "baseline_30")]
        schedule(pool, jobs, args, start)
        prepared = []
        for c in configs:
            baseline = read_trial(c, "baseline_30")
            if baseline is not None and not baseline["runtime_error"]:
                ready = prepare_grid(c, baseline)
                write_json(Path(c["root"]) / "grid_config.json", ready)
                prepared.append(ready)
        # Round-robin across seeds so large grids do not starve other cases.
        per_case = []
        for c in prepared:
            jobs = [(c, None, True)] if needed(c, "nominal_strict") else []
            jobs.extend((c, list(caps), False) for caps in product(*c["levels_deg"])
                        if needed(c, point_key(caps)))
            per_case.append(jobs)
        jobs = (job for group in zip_longest(*per_case) for job in group if job is not None)
        schedule(pool, jobs, args, start)
    results = [r for c in prepared if (r := finish_case(c)) is not None]
    remaining = sum(needed(c, "baseline_30") for c in configs)
    for c in prepared:
        remaining += needed(c, "nominal_strict")
        remaining += sum(needed(c, point_key(caps)) for caps in product(*c["levels_deg"]))
    summary = {"expected_cases": len(configs), "prepared_cases": len(prepared), "completed_cases": len(results),
               "known_grid_points": sum(c["grid_point_count"] for c in prepared),
               "remaining_simulations_known": remaining, "complete": len(results) == len(configs), "results": results}
    write_json(args.output / "summary.json", summary)
    print(f"BATCH END completed_cases={len(results)}/{len(configs)} grid={summary['known_grid_points']} "
          f"remaining={remaining} complete={summary['complete']}", flush=True)
    if summary["complete"] and args.analyze_on_complete:
        from analyze_seed_pre_grid_prior import analyze
        analyze(args.output)


if __name__ == "__main__":
    main()
