"""Summarize paired strict/release metrics for a workspace-boundary run."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np


MetricGetter = Callable[[dict[str, Any]], float]


def _trajectory(name: str) -> MetricGetter:
    return lambda condition: float(
        condition["trajectory_metric_domains"]["optimized_10hz"][name]
    )


def _jacobian(name: str) -> MetricGetter:
    return lambda condition: float(condition["jacobian"][name])


METRICS: dict[str, tuple[MetricGetter, bool]] = {
    "joint_movement": (_trajectory("mean_joint_movement_rad"), False),
    "joint_acceleration": (_trajectory("mean_joint_acceleration_rad_s2"), False),
    "joint_jerk": (_trajectory("mean_joint_jerk_rad_s3"), False),
    "yoshikawa": (_jacobian("mean_yoshikawa"), True),
    "sigma_min_full": (_jacobian("mean_sigma_min_full"), True),
    "sigma_min_task_conditioned": (
        _jacobian("mean_sigma_min_task_conditioned"), True,
    ),
    "minimum_sigma_min_task_conditioned": (
        _jacobian("minimum_sigma_min_task_conditioned"), True,
    ),
}


def _paired_improvement(
    strict: dict[str, Any], release: dict[str, Any], getter: MetricGetter,
    higher_is_better: bool,
) -> float:
    reference = getter(strict)
    candidate = getter(release)
    signed_delta = candidate - reference if higher_is_better else reference - candidate
    return 100.0 * signed_delta / max(abs(reference), 1e-12)


def _cohort(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"pairs": len(episodes), "metrics": {}}
    for name, (getter, higher_is_better) in METRICS.items():
        values = np.asarray([
            _paired_improvement(
                episode["conditions"]["strict"],
                episode["conditions"]["release_30deg"],
                getter,
                higher_is_better,
            )
            for episode in episodes
        ])
        result["metrics"][name] = {
            "mean_paired_improvement_percent": float(np.mean(values)),
            "median_paired_improvement_percent": float(np.median(values)),
            "improved_seed_rate": float(np.mean(values > 0.0)),
        }
    return result


def analyze(payload: dict[str, Any]) -> dict[str, Any]:
    episodes = payload["episodes"]
    task_rows = []
    for task_id in sorted({episode["dataset_task_id"] for episode in episodes}):
        selected = [
            episode for episode in episodes
            if episode["dataset_task_id"] == task_id
        ]
        both_success = [
            episode for episode in selected
            if all(
                episode["conditions"][name]["task_success"]
                for name in ("strict", "release_30deg")
            )
        ]
        task_rows.append({
            "dataset_task_id": task_id,
            "pairs": len(selected),
            "strict_success_rate": float(np.mean([
                episode["conditions"]["strict"]["task_success"]
                for episode in selected
            ])),
            "release_success_rate": float(np.mean([
                episode["conditions"]["release_30deg"]["task_success"]
                for episode in selected
            ])),
            "all_pairs": _cohort(selected),
            "both_success": _cohort(both_success) if both_success else None,
        })

    both_success = [
        episode for episode in episodes
        if all(
            episode["conditions"][name]["task_success"]
            for name in ("strict", "release_30deg")
        )
    ]
    placements = []
    boundary_mismatches = 0
    for episode in episodes:
        boundaries = [
            episode["conditions"][name]["workspace_boundary"]
            for name in ("strict", "release_30deg")
        ]
        if boundaries[0] != boundaries[1]:
            boundary_mismatches += 1
        placements.extend(boundaries[0]["placements"])
    effective = np.asarray([
        placement["effective_distance_factor"] for placement in placements
    ])
    saturated = np.asarray([
        placement["rectangle_saturated"] for placement in placements
    ], dtype=bool)
    terminations = {
        condition: dict(Counter(
            episode["conditions"][condition]["termination_reason"]
            for episode in episodes
        ))
        for condition in ("strict", "release_30deg")
    }
    return {
        "configuration": payload["configuration"],
        "episodes": len(episodes),
        "errors": payload["errors"],
        "success": {
            "strict_rate": float(np.mean([
                episode["conditions"]["strict"]["task_success"]
                for episode in episodes
            ])),
            "release_rate": float(np.mean([
                episode["conditions"]["release_30deg"]["task_success"]
                for episode in episodes
            ])),
            "both_success_pairs": len(both_success),
            "termination_reason_counts": terminations,
        },
        "boundary_validation": {
            "strict_release_layout_mismatch_count": boundary_mismatches,
            "placements": len(placements),
            "requested_factor": payload["configuration"][
                "workspace_boundary_distance_factor"
            ],
            "effective_factor_mean": float(np.mean(effective)),
            "effective_factor_min": float(np.min(effective)),
            "effective_factor_max": float(np.max(effective)),
            "rectangle_saturation_rate": float(np.mean(saturated)),
        },
        "all_pairs": _cohort(episodes),
        "both_success": _cohort(both_success),
        "tasks": task_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    analysis = analyze(payload)
    output = args.results.parent / "workspace_boundary_summary.json"
    output.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    csv_path = args.results.parent / "workspace_boundary_by_task.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "task", "strict_success_rate", "release_success_rate",
            *(f"all_{name}_improvement_percent" for name in METRICS),
            *(f"both_success_{name}_improvement_percent" for name in METRICS),
        ))
        for task in analysis["tasks"]:
            writer.writerow((
                task["dataset_task_id"],
                task["strict_success_rate"],
                task["release_success_rate"],
                *(task["all_pairs"]["metrics"][name][
                    "mean_paired_improvement_percent"
                ] for name in METRICS),
                *(
                    task["both_success"]["metrics"][name][
                        "mean_paired_improvement_percent"
                    ] if task["both_success"] else None
                    for name in METRICS
                ),
            ))
    print(json.dumps({
        "summary": str(output),
        "csv": str(csv_path),
        "success": analysis["success"],
        "boundary_validation": analysis["boundary_validation"],
        "all_pairs": analysis["all_pairs"],
        "both_success": analysis["both_success"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
