"""Paired horizontal/vertical comparison of legacy and new SQP losses."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np


Getter = Callable[[dict[str, Any]], float]


def _trajectory(name: str) -> Getter:
    return lambda c: float(c["trajectory_metric_domains"]["optimized_10hz"][name])


def _jacobian(name: str) -> Getter:
    return lambda c: float(c["jacobian"][name])


METRICS: dict[str, tuple[Getter, bool]] = {
    "joint_movement": (_trajectory("mean_joint_movement_rad"), False),
    "joint_acceleration": (_trajectory("mean_joint_acceleration_rad_s2"), False),
    "joint_jerk": (_trajectory("mean_joint_jerk_rad_s3"), False),
    "yoshikawa": (_jacobian("mean_yoshikawa"), True),
    "sigma_min_full": (_jacobian("mean_sigma_min_full"), True),
}


def _mapping(payload: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    return {
        (e["dataset_task_id"], int(e["seed"])): e for e in payload["episodes"]
    }


def _improvement(reference: float, candidate: float, higher: bool) -> float:
    delta = candidate - reference if higher else reference - candidate
    return 100.0 * delta / max(abs(reference), 1e-12)


def _summarize(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean_percent": None, "median_percent": None,
                "improved_rate": None}
    array = np.asarray(values)
    return {
        "n": len(values),
        "mean_percent": float(np.mean(array)),
        "median_percent": float(np.median(array)),
        "improved_rate": float(np.mean(array > 0.0)),
    }


def _compare_pairs(
    references: list[dict[str, Any]], candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        metric: _summarize([
            _improvement(getter(reference), getter(candidate), higher)
            for reference, candidate in zip(references, candidates, strict=True)
        ])
        for metric, (getter, higher) in METRICS.items()
    }


def _status(payload: dict[str, Any], keys: set[tuple[str, int]]) -> dict[str, Any]:
    episodes = [e for key, e in _mapping(payload).items() if key in keys]
    condition_result = {}
    for condition in ("strict", "release_30deg"):
        counts: Counter[str] = Counter()
        frames = 0
        for episode in episodes:
            current = episode["conditions"][condition]
            counts.update(current["optimizer_status_counts"])
            frames += int(current["frames"])
        accepted = sum(
            value for name, value in counts.items()
            if name in {
                "converged", "feasible (major iteration limit)",
                "feasible (time limit)",
            }
        )
        condition_result[condition] = {
            "task_success_rate": float(np.mean([
                episode["conditions"][condition]["task_success"]
                for episode in episodes
            ])),
            "frames": frames,
            "publishable_rate": accepted / max(frames, 1),
            "optimizer_status_counts": dict(counts),
        }
    return condition_result


def analyze(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    old_map, new_map = _mapping(old), _mapping(new)
    keys = set(old_map) & set(new_map)
    ordered = sorted(keys)
    all_four = [
        key for key in ordered
        if all(
            mapping[key]["conditions"][condition]["task_success"]
            for mapping in (old_map, new_map)
            for condition in ("strict", "release_30deg")
        )
    ]
    horizontal = {}
    for label, mapping in (("legacy", old_map), ("new", new_map)):
        horizontal[label] = {}
        for cohort_name, cohort in (("all", ordered), ("all_four_success", all_four)):
            horizontal[label][cohort_name] = _compare_pairs(
                [mapping[key]["conditions"]["strict"] for key in cohort],
                [mapping[key]["conditions"]["release_30deg"] for key in cohort],
            )
    vertical = {}
    for condition in ("strict", "release_30deg"):
        both_method_success = [
            key for key in ordered
            if old_map[key]["conditions"][condition]["task_success"]
            and new_map[key]["conditions"][condition]["task_success"]
        ]
        vertical[condition] = {}
        for cohort_name, cohort in (
            ("all", ordered), ("both_method_success", both_method_success),
        ):
            vertical[condition][cohort_name] = _compare_pairs(
                [old_map[key]["conditions"][condition] for key in cohort],
                [new_map[key]["conditions"][condition] for key in cohort],
            )
    per_task = []
    for task in sorted({key[0] for key in ordered}):
        task_keys = [key for key in ordered if key[0] == task]
        task_all_four = [key for key in all_four if key[0] == task]
        horizontal_task = {}
        for label, mapping in (("legacy", old_map), ("new", new_map)):
            horizontal_task[label] = _compare_pairs(
                [mapping[key]["conditions"]["strict"] for key in task_all_four],
                [mapping[key]["conditions"]["release_30deg"] for key in task_all_four],
            )
        vertical_release_keys = [
            key for key in task_keys
            if old_map[key]["conditions"]["release_30deg"]["task_success"]
            and new_map[key]["conditions"]["release_30deg"]["task_success"]
        ]
        per_task.append({
            "task": task,
            "all_four_success_keys": len(task_all_four),
            "success_rates": {
                label: {
                    condition: float(np.mean([
                        mapping[key]["conditions"][condition]["task_success"]
                        for key in task_keys
                    ]))
                    for condition in ("strict", "release_30deg")
                }
                for label, mapping in (("legacy", old_map), ("new", new_map))
            },
            "horizontal_all_four_success": horizontal_task,
            "vertical_new_vs_legacy_release_both_success": _compare_pairs(
                [old_map[key]["conditions"]["release_30deg"]
                 for key in vertical_release_keys],
                [new_map[key]["conditions"]["release_30deg"]
                 for key in vertical_release_keys],
            ),
        })
    return {
        "paired_keys": len(ordered),
        "all_four_success_keys": len(all_four),
        "status": {
            "legacy": _status(old, keys),
            "new": _status(new, keys),
        },
        "horizontal_release_vs_strict": horizontal,
        "vertical_new_vs_legacy": vertical,
        "per_task": per_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(
        json.loads(args.old.read_text(encoding="utf-8")),
        json.loads(args.new.read_text(encoding="utf-8")),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
