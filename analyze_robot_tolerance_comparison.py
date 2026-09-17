"""Summarize paired strict-versus-release geometry benchmark results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


METRICS = {
    "joint_displacement": ("trajectory", "mean_joint_movement_rad", False),
    "joint_acceleration": ("trajectory", "mean_joint_acceleration_rad_s2", False),
    "joint_jerk": ("trajectory", "mean_joint_jerk_rad_s3", False),
    "yoshikawa": ("jacobian", "mean_yoshikawa", True),
    "sigma_min_full": ("jacobian", "mean_sigma_min_full", True),
    "sigma_min_task_conditioned": (
        "jacobian", "mean_sigma_min_task_conditioned", True,
    ),
}


def _value(condition: dict[str, Any], source: str, key: str) -> float:
    if source == "trajectory":
        return float(condition["trajectory_metric_domains"]["optimized_10hz"][key])
    return float(condition["jacobian"][key])


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


def analyze(payload: dict[str, Any]) -> dict[str, Any]:
    rows = []
    all_improvements = {name: [] for name in METRICS}
    all_strict = {name: [] for name in METRICS}
    all_release = {name: [] for name in METRICS}
    episodes = payload["episodes"]
    for task_id in sorted({episode["dataset_task_id"] for episode in episodes}):
        selected = [e for e in episodes if e["dataset_task_id"] == task_id]
        strict_successes = sum(e["conditions"]["strict"]["task_success"] for e in selected)
        release_successes = sum(
            e["conditions"]["release_30deg"]["task_success"] for e in selected
        )
        paired = [
            e for e in selected
            if e["conditions"]["strict"]["task_success"]
            and e["conditions"]["release_30deg"]["task_success"]
        ]
        metrics = {}
        for name, (source, key, higher_is_better) in METRICS.items():
            strict = np.asarray([
                _value(e["conditions"]["strict"], source, key) for e in paired
            ])
            release = np.asarray([
                _value(e["conditions"]["release_30deg"], source, key)
                for e in paired
            ])
            sign = 1.0 if higher_is_better else -1.0
            improvements = sign * 100.0 * (release - strict) / np.maximum(
                np.abs(strict), 1.0e-12,
            )
            all_improvements[name].extend(improvements.tolist())
            all_strict[name].extend(strict.tolist())
            all_release[name].extend(release.tolist())
            metrics[name] = {
                "strict_mean": float(np.mean(strict)),
                "release_mean": float(np.mean(release)),
                "mean_paired_improvement_percent": float(np.mean(improvements)),
                "median_paired_improvement_percent": float(np.median(improvements)),
                "improved_seed_rate": float(np.mean(improvements > 0.0)),
            }
        rows.append({
            "dataset_task_id": task_id,
            "seeds": len(selected),
            "strict_successes": int(strict_successes),
            "release_successes": int(release_successes),
            "paired_successes": len(paired),
            "metrics": metrics,
        })

    return {
        "configuration": payload["configuration"],
        "selection": "metrics use only seeds successful in both conditions",
        "overall": {
            "episodes": len(episodes),
            "strict_successes": sum(
                e["conditions"]["strict"]["task_success"] for e in episodes
            ),
            "release_successes": sum(
                e["conditions"]["release_30deg"]["task_success"] for e in episodes
            ),
            "paired_successes": sum(row["paired_successes"] for row in rows),
            "paired_improvement_percent": {
                name: _summary(values) for name, values in all_improvements.items()
            },
            "paired_metric_means": {
                name: {
                    "strict": float(np.mean(all_strict[name])),
                    "release_30deg": float(np.mean(all_release[name])),
                }
                for name in METRICS
            },
        },
        "tasks": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    analysis = analyze(payload)
    output_dir = args.results.parent
    json_path = output_dir / "paired_tolerance_comparison.json"
    json_path.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    csv_path = output_dir / "paired_tolerance_comparison_by_task.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "task", "strict_successes", "release_successes", "paired_successes",
            *(f"{name}_improvement_percent" for name in METRICS),
        ))
        for row in analysis["tasks"]:
            writer.writerow((
                row["dataset_task_id"], row["strict_successes"],
                row["release_successes"], row["paired_successes"],
                *(row["metrics"][name]["mean_paired_improvement_percent"]
                  for name in METRICS),
            ))
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    main()
