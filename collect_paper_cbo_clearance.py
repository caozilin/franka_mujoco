"""Resume full-trajectory clearance collection through the official grid entry.

Original grids and search domains are read-only. The 5mm annotation constraint
is measured without truncating physics; ordinary contact failures remain active.
All points are replayed through the existing 1kHz recorder. Successful original
trajectories must be identical; failed original prefix metrics are not reused.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import write_json
from benchmark_custom_layout_pre_grid import run_trial
from benchmark_paper_cbo_ablation import DEFAULT_OUTPUT, outcome_from_trial, read_json, sha
from benchmark_seed_pre_grid_prior import code_fingerprint


def collection_config(root, data, *, record=True):
    config = dict(data["grid_config"])
    config.update(root=str(Path(root).resolve()), record_robot_table_clearance=record,
                  constraint_only_clearance_recording=True,
                  collection_backend_sha256=code_fingerprint())
    config.pop("config_sha256", None)
    config["config_sha256"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return config


def validate_collected(expected, old, row):
    if row.get("runtime_error"):
        raise ValueError(f"Collection runtime error: {row.get('error')}")
    a, b = old["rollout"], row["rollout"]
    if row["success"] != expected["success"]:
        raise ValueError("Constraint-only replay changed the original final qualification")
    if expected["success"]:
        if any(a[k] != b[k] for k in ("frames", "optimizer_rejected_frames", "task_success", "termination_reason")):
            raise ValueError("Recorder changed an originally successful trajectory")
        old_speed, new_speed = a["standard_metrics"]["velocity_rad_s"], b["standard_metrics"]["velocity_rad_s"]
        if old_speed is None or new_speed is None or abs(old_speed-new_speed) > 1e-9:
            raise ValueError("Recorder changed an originally successful velocity")
    outcome = outcome_from_trial(row)
    if outcome["trajectory_complete"] and outcome["minimum_clearance_m"] is None:
        raise ValueError("Recorder did not provide the full-trajectory minimum")
    return outcome


def collect_one(job):
    config, point = job
    start = time.monotonic()
    row = run_trial(config, point["pre_caps_deg"], retry_runtime_errors=True)
    elapsed = time.monotonic()-start
    old = read_json(point["source_trial"])
    if sha(point["source_trial"]) != point["source_sha256"]:
        raise ValueError("Changed original trial")
    outcome = validate_collected(point, old, row)
    record = {"point_key": point["point_key"], "minimum_clearance_m": outcome["minimum_clearance_m"],
              "source_trial": point["source_trial"], "source_sha256": point["source_sha256"],
              "config_sha256": config["config_sha256"], "executor_finished": row["rollout"]["executor_finished"],
              "outcome": outcome,
              "wall_seconds": elapsed, "frames": row["rollout"]["frames"],
              "clearance_samples": row["rollout"]["robot_table_clearance"]["distribution"]["samples"],
              "invalid_pair_queries": row["rollout"]["robot_table_clearance"]["invalid_pair_queries"]}
    write_json(Path(config["root"]) / "validated" / f"{point['point_key']}.json", record)
    return {"task": config["case"]["task_id"], "point_key": point["point_key"],
            "minimum_clearance_m": outcome["minimum_clearance_m"], "wall_seconds": elapsed}


def export_ready(root):
    root = Path(root)
    manifest = read_json(root / "reference_manifest.json")
    counts = {"cases": len(manifest["data"]), "ready_cases": 0, "points": 0,
              "validated_points": 0, "complete_trajectory_points": 0,
              "incomplete_trajectory_points": 0}
    files = []
    for filename in manifest["data"]:
        path = Path(filename)
        data = read_json(path)
        case = Path(path.parent.parent.name) / path.parent.name
        config = collection_config(root / "clearance_runs" / case, data)
        points, ready = [], True
        for point in data["points"]:
            copy = dict(point)
            counts["points"] += 1
            record = root / "clearance_runs" / case / "validated" / f"{point['point_key']}.json"
            if not record.exists():
                ready = False
            else:
                measurement = read_json(record)
                if measurement["config_sha256"] != config["config_sha256"] or \
                        measurement["source_sha256"] != point["source_sha256"]:
                    raise ValueError("Changed validated measurement")
                counts["validated_points"] += 1
                complete = measurement["outcome"]["trajectory_complete"]
                counts["complete_trajectory_points"] += complete
                counts["incomplete_trajectory_points"] += not complete
                copy.update(measurement["outcome"])
                copy["clearance_measurement"] = str(record.resolve())
            points.append(copy)
        if ready:
            target = root / "reference_clearance" / case / "grid_points.json"
            write_json(target, {**data, "points": points})
            files.append(str(target.resolve()))
            counts["ready_cases"] += 1
    write_json(root / "clearance_status.json", counts)
    if counts["ready_cases"] == counts["cases"]:
        write_json(root / "completion_clearance.json", {"complete": True, **counts, "data": files})
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--max-new-trials", type=int)
    p.add_argument("--case", help="Optional exact task/instance filter for smoke collection")
    args = p.parse_args()
    if args.workers < 1 or args.max_new_trials is not None and args.max_new_trials < 1:
        p.error("Require positive counts")
    manifest = read_json(args.output / "reference_manifest.json")
    jobs = []
    for filename in manifest["data"]:
        path = Path(filename)
        case = Path(path.parent.parent.name) / path.parent.name
        if args.case and str(case) != args.case:
            continue
        data = read_json(path)
        config = collection_config(args.output / "clearance_runs" / case, data)
        target = Path(config["root"]) / "collection_config.json"
        if target.exists() and read_json(target) != config:
            raise ValueError("Changed collection configuration")
        write_json(target, config)
        for point in sorted(data["points"], key=lambda x: tuple(x["pre_caps_deg"])):
            record = Path(config["root"]) / "validated" / f"{point['point_key']}.json"
            if not record.exists():
                jobs.append((config, point))
    if args.max_new_trials is not None:
        jobs = jobs[:args.max_new_trials]
    start, completed = time.monotonic(), 0
    iterator, pending = iter(jobs), {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < args.workers:
                job = next(iterator, None)
                if job is None:
                    exhausted = True
                else:
                    pending[pool.submit(collect_one, job)] = job
            if not pending:
                break
            ready, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in ready:
                job = pending.pop(future)
                try:
                    result = future.result()
                except Exception as error:
                    write_json(args.output / "collection_failure.json", {"error": repr(error),
                        "task": job[0]["case"]["task_id"], "point_key": job[1]["point_key"]})
                    raise
                completed += 1
                progress = {"completed_this_run": completed, "scheduled_this_run": len(jobs),
                            "total_wall_seconds": time.monotonic()-start, **result}
                write_json(args.output / "progress_clearance.json", progress)
                print(json.dumps(progress), flush=True)
                if completed % 20 == 0:
                    export_ready(args.output)
    print(json.dumps(export_ready(args.output)), flush=True)


if __name__ == "__main__":
    main()
