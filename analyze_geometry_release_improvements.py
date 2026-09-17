"""Create detailed paired improvement/release correlation diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from tasktol.config import TELEOP_DT


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    valid = np.isfinite(left) & np.isfinite(right)
    if np.count_nonzero(valid) < 2:
        return None
    def rank(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="mergesort")
        ranks = np.empty(len(values), dtype=float)
        start = 0
        while start < len(values):
            end = start + 1
            while end < len(values) and values[order[end]] == values[order[start]]:
                end += 1
            ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
            start = end
        return ranks
    a, b = rank(left[valid]), rank(right[valid])
    if np.std(a) <= 1e-15 or np.std(b) <= 1e-15:
        return None
    return float(np.corrcoef(a, b)[0, 1])


METRICS = (
    "mean_joint_velocity_rad_s",
    "mean_joint_acceleration_rad_s2",
    "mean_joint_jerk_rad_s3",
    "mean_yoshikawa",
)
AXES = ("rx", "ry", "rz")
PHASES = ("pregrasp", "postgrasp")


def _metric(condition: dict[str, Any], name: str) -> float:
    if name == "mean_yoshikawa":
        return float(condition["jacobian"]["mean_yoshikawa"])
    summary = condition["trajectory_metric_domains"]["optimized_10hz"]
    if name == "mean_joint_velocity_rad_s":
        return float(summary["mean_joint_movement_rad"]) / TELEOP_DT
    return float(summary[name])


def _improvement(reference: float, candidate: float, name: str) -> float:
    if name == "mean_yoshikawa":
        return 100.0 * (candidate - reference) / max(abs(reference), 1e-12)
    return 100.0 * (reference - candidate) / max(abs(reference), 1e-12)


def _release_features(condition: dict[str, Any]) -> dict[str, float]:
    statistics = condition["release_statistics"]
    result = {}
    for phase in PHASES:
        short = "pre" if phase == "pregrasp" else "post"
        values = statistics[phase]["cumulative_absolute_deg_xyz"]
        for axis, value in zip(AXES, values, strict=True):
            result[f"{short}_{axis}"] = float(value)
        result[f"{short}_total"] = float(np.sum(values))
    result["overall_total"] = result["pre_total"] + result["post_total"]
    return result


def analyze(payload: dict[str, Any]) -> dict[str, Any]:
    episodes = payload["episodes"]
    result = []
    for task_id in sorted({episode["dataset_task_id"] for episode in episodes}):
        selected = [e for e in episodes if e["dataset_task_id"] == task_id]
        paired = []
        for episode in selected:
            strict = episode["conditions"]["strict"]
            release = episode["conditions"]["release_30deg"]
            strict_metrics = {name: _metric(strict, name) for name in METRICS}
            release_metrics = {name: _metric(release, name) for name in METRICS}
            improvements = {
                name: _improvement(strict_metrics[name], release_metrics[name], name)
                for name in METRICS
            }
            paired.append({
                "seed": episode["seed"],
                "strict": strict_metrics,
                "release_30deg": release_metrics,
                "improvement_percent": improvements,
                "release_cumulative_absolute_deg_frame": _release_features(release),
                "release_statistics": release["release_statistics"],
            })
        feature_names = tuple(paired[0]["release_cumulative_absolute_deg_frame"])
        correlations = {
            feature: {
                metric: _spearman(
                    np.asarray([
                        row["release_cumulative_absolute_deg_frame"][feature]
                        for row in paired
                    ]),
                    np.asarray([
                        row["improvement_percent"][metric]
                        for row in paired
                    ]),
                )
                for metric in METRICS
            }
            for feature in feature_names
        }
        phase_release = {}
        for phase in PHASES:
            phase_release[phase] = {}
            for statistic in (
                "cumulative_absolute_deg_xyz",
                "mean_absolute_deg_xyz",
                "peak_absolute_deg_xyz",
                "final_absolute_deg_xyz",
            ):
                phase_release[phase][f"mean_{statistic}"] = np.mean([
                    row["release_statistics"][phase][statistic]
                    for row in paired
                ], axis=0).tolist()
        result.append({
            "dataset_task_id": task_id,
            "seeds": len(paired),
            "metrics": {
                name: {
                    "strict_mean": float(np.mean([row["strict"][name] for row in paired])),
                    "release_30deg_mean": float(np.mean([row["release_30deg"][name] for row in paired])),
                    "mean_paired_improvement_percent": float(np.mean([
                        row["improvement_percent"][name] for row in paired
                    ])),
                    "median_paired_improvement_percent": float(np.median([
                        row["improvement_percent"][name] for row in paired
                    ])),
                    "improved_seed_rate": float(np.mean([
                        row["improvement_percent"][name] > 0.0 for row in paired
                    ])),
                }
                for name in METRICS
            },
            "mean_release": phase_release,
            "release_improvement_spearman": correlations,
            "paired_seed_details": paired,
        })
    overall_correlations = {}
    for feature in result[0]["release_improvement_spearman"]:
        overall_correlations[feature] = {}
        for metric in METRICS:
            values = [
                task["release_improvement_spearman"][feature][metric]
                for task in result
                if task["release_improvement_spearman"][feature][metric] is not None
            ]
            overall_correlations[feature][metric] = {
                "tasks_with_variable_release": len(values),
                "median_task_spearman": float(np.median(values)) if values else None,
                "positive_task_fraction": float(np.mean(np.asarray(values) > 0.0)) if values else None,
                "strong_positive_task_fraction": float(np.mean(np.asarray(values) >= 0.5)) if values else None,
            }
    return {
        "metric_convention": {
            "source_domain": "optimized_10hz",
            "velocity": "mean ||delta q|| / 0.1 s",
            "acceleration": "mean ||delta velocity|| / 0.1 s",
            "jerk": "mean ||delta acceleration|| / 0.1 s",
            "yoshikawa": "mean sqrt(clip(det(J J^T), 0, 1))",
            "positive_improvement": "lower is better for velocity/acceleration/jerk; higher is better for Yoshikawa",
            "release_unit": "degree-frame; sum over stage frames of absolute stage-relative release",
            "correlation_unit": "20 paired seeds within each task",
        },
        "tasks": result,
        "across_task_correlation_summary": overall_correlations,
    }


def _write_csvs(output_dir: Path, analysis: dict[str, Any]) -> None:
    with (output_dir / "kinematic_improvement_by_task.csv").open(
        "w", encoding="utf-8", newline="",
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "metric", "strict_mean", "release_30deg_mean", "mean_paired_improvement_percent", "median_paired_improvement_percent", "improved_seed_rate"))
        for task in analysis["tasks"]:
            for metric, values in task["metrics"].items():
                writer.writerow((task["dataset_task_id"], metric, *values.values()))
    with (output_dir / "release_by_task.csv").open(
        "w", encoding="utf-8", newline="",
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "phase", "statistic", *AXES))
        for task in analysis["tasks"]:
            for phase, statistics in task["mean_release"].items():
                for name, values in statistics.items():
                    writer.writerow((task["dataset_task_id"], phase, name, *values))
    with (output_dir / "release_improvement_spearman_by_task.csv").open(
        "w", encoding="utf-8", newline="",
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "release_feature", *METRICS))
        for task in analysis["tasks"]:
            for feature, values in task["release_improvement_spearman"].items():
                writer.writerow((task["dataset_task_id"], feature, *(values[m] for m in METRICS)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    analysis = analyze(payload)
    output_dir = args.results.parent
    _write_json(output_dir / "detailed_release_analysis.json", analysis)
    _write_csvs(output_dir, analysis)
    print(f"Saved detailed analysis to {output_dir}")


if __name__ == "__main__":
    main()
