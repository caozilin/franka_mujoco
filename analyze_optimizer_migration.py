#!/usr/bin/env python3
"""Aggregate paired optimizer-migration summaries across task shards."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np


TRAJECTORY_METRICS = (
    "mean_joint_movement_rad",
    "mean_joint_acceleration_rad_s2",
    "mean_joint_jerk_rad_s3",
    "mean_manipulability",
    "mean_position_error_m",
    "mean_rotation_error_rad",
)


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    frames = sum(record["optimizer"]["frames"] for record in records)
    statuses: Counter[str] = Counter()
    for record in records:
        statuses.update(record["optimizer"]["status_counts"])

    def episode_mean(path: tuple[str, ...]) -> float:
        values = []
        for record in records:
            value: Any = record
            for key in path:
                value = value[key]
            values.append(float(value))
        return float(np.mean(values))

    def frame_mean(name: str) -> float:
        return float(sum(
            record["optimizer"][name] * record["optimizer"]["frames"]
            for record in records
        ) / max(frames, 1))

    return {
        "episodes": len(records),
        "successes": sum(record["episode"]["success"] for record in records),
        "trajectory": {
            name: episode_mean(("episode", "trajectory", name))
            for name in TRAJECTORY_METRICS
        },
        "optimizer": {
            "frames": frames,
            "rejected_frames": sum(
                record["optimizer"]["rejected_frames"] for record in records
            ),
            "rejected_rate": float(sum(
                record["optimizer"]["rejected_frames"] for record in records
            ) / max(frames, 1)),
            "deadline_miss_frames": sum(
                record["optimizer"]["latency_budget_exceeded_frames"]
                for record in records
            ),
            "latency_mean_ms": frame_mean("latency_mean_ms"),
            "episode_latency_p95_mean_ms": episode_mean(
                ("optimizer", "latency_p95_ms"),
            ),
            "episode_latency_p95_median_ms": float(np.median([
                record["optimizer"]["latency_p95_ms"] for record in records
            ])),
            "latency_max_ms": max(
                record["optimizer"]["latency_max_ms"] for record in records
            ),
            "iterations_mean": frame_mean("iterations_mean"),
            "iterations_max": max(
                record["optimizer"]["iterations_max"] for record in records
            ),
            "longest_rejected_streak": max(
                record["optimizer"]["longest_rejected_streak"]
                for record in records
            ),
            "mean_manipulability": frame_mean("mean_manipulability"),
            "mean_sigma_min_raw": frame_mean("mean_sigma_min_raw"),
            "minimum_sigma_min_raw": min(
                record["optimizer"]["minimum_sigma_min_raw"]
                for record in records
            ),
            "mean_sigma_min_normalized": frame_mean(
                "mean_sigma_min_normalized",
            ),
            "minimum_sigma_min_normalized": min(
                record["optimizer"]["minimum_sigma_min_normalized"]
                for record in records
            ),
            "status_counts": dict(sorted(statuses.items())),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    records = []
    configurations = []
    for path in sorted(args.root.glob("*/summary.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        configurations.append(payload["configuration"])
        records.extend(payload["episodes"])
    if not records:
        raise ValueError(f"No migration summaries found below {args.root}")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    task_grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    paired: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        mode = record["controller_mode"]
        grouped[mode].append(record)
        task_grouped[(record["task"], mode)].append(record)
        paired[(record["task"], int(record["seed"]))][mode] = record

    complete_pairs = [pair for pair in paired.values() if len(pair) == 2]
    paired_differences = {}
    for name in TRAJECTORY_METRICS:
        old = np.asarray([
            pair["constrained_sqp"]["episode"]["trajectory"][name]
            for pair in complete_pairs
        ], dtype=float)
        new = np.asarray([
            pair["ipopt"]["episode"]["trajectory"][name]
            for pair in complete_pairs
        ], dtype=float)
        paired_differences[name] = {
            "ipopt_minus_sqp": float(np.mean(new - old)),
            "relative_percent": float(np.mean(
                np.divide(
                    new - old,
                    old,
                    out=np.zeros_like(old),
                    where=np.abs(old) > np.finfo(float).eps,
                )
            ) * 100.0),
            "ipopt_better_pairs": int(np.sum(
                new > old if name == "mean_manipulability" else new < old
            )),
            "pairs": len(old),
        }

    configuration = configurations[0].copy()
    configuration["task_names"] = sorted({
        record["task"] for record in records
    })
    output = {
        "source_root": str(args.root),
        "shards": len(configurations),
        "paired_task_seeds": len(complete_pairs),
        "configuration": configuration,
        "overall": {
            mode: _aggregate(mode_records)
            for mode, mode_records in sorted(grouped.items())
        },
        "per_task": {
            task: {
                mode: _aggregate(task_grouped[(task, mode)])
                for mode in ("constrained_sqp", "ipopt")
            }
            for task in sorted({record["task"] for record in records})
        },
        "paired_trajectory_differences": paired_differences,
        "failed_pairs": [
            {
                "task": task,
                "seed": seed,
                "constrained_sqp": pair["constrained_sqp"]["episode"][
                    "success"
                ],
                "ipopt": pair["ipopt"]["episode"]["success"],
            }
            for (task, seed), pair in sorted(paired.items())
            if len(pair) == 2 and not all(
                pair[mode]["episode"]["success"] for mode in pair
            )
        ],
    }
    destination = args.output or args.root / "aggregate_summary.json"
    destination.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(destination)


if __name__ == "__main__":
    main()
