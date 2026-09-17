"""Aggregate a matched sigma-min weight scan."""

from __future__ import annotations

import argparse
import json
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
    return {(e["dataset_task_id"], int(e["seed"])): e for e in payload["episodes"]}


def _secondary_weight(payload: dict[str, Any]) -> float:
    objective = payload["configuration"]["objective"]
    conditioning = objective.get("conditioning", {})
    if conditioning.get("enabled", False):
        return float(conditioning["weight"])
    return float(objective["sigma_min_weight"])


def _change(reference: float, candidate: float, higher: bool) -> float:
    delta = candidate - reference if higher else reference - candidate
    return 100.0 * delta / max(abs(reference), 1e-12)


def _summary(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values)
    return {
        "n": len(values), "mean": float(np.mean(array)),
        "median": float(np.median(array)), "positive_rate": float(np.mean(array > 0)),
    }


def analyze(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    by_weight = {
        _secondary_weight(p): _mapping(p)
        for p in payloads
    }
    weights = sorted(by_weight)
    common = set.intersection(*(set(mapping) for mapping in by_weight.values()))
    common_success = sorted(key for key in common if all(
        mapping[key]["conditions"][condition]["task_success"]
        for mapping in by_weight.values()
        for condition in ("strict", "release_30deg")
    ))
    rows = []
    for weight in weights:
        mapping = by_weight[weight]
        episodes = [mapping[key] for key in sorted(mapping)]
        horizontal = {}
        absolute = {}
        for metric, (getter, higher) in METRICS.items():
            horizontal[metric] = _summary([
                _change(
                    getter(mapping[key]["conditions"]["strict"]),
                    getter(mapping[key]["conditions"]["release_30deg"]), higher,
                ) for key in common_success
            ])
            absolute[metric] = {
                condition: float(np.mean([
                    getter(mapping[key]["conditions"][condition])
                    for key in common_success
                ])) for condition in ("strict", "release_30deg")
            }
        statuses = {}
        for condition in ("strict", "release_30deg"):
            frames = sum(e["conditions"][condition]["frames"] for e in episodes)
            accepted = sum(
                count for e in episodes
                for name, count in e["conditions"][condition]["optimizer_status_counts"].items()
                if name in {"converged", "feasible (major iteration limit)",
                            "feasible (time limit)"}
            )
            statuses[condition] = {
                "success_rate": float(np.mean([
                    e["conditions"][condition]["task_success"] for e in episodes
                ])),
                "publishable_rate": accepted / frames,
            }
        rows.append({
            "sigma_min_weight": weight, "status": statuses,
            "common_success_absolute_means": absolute,
            "release_vs_strict_common_success": horizontal,
        })
    baseline = by_weight[weights[0]]
    vertical = {}
    for weight in weights[1:]:
        candidate = by_weight[weight]
        vertical[str(weight)] = {
            metric: _summary([
                _change(
                    getter(baseline[key]["conditions"]["release_30deg"]),
                    getter(candidate[key]["conditions"]["release_30deg"]), higher,
                ) for key in common_success
            ]) for metric, (getter, higher) in METRICS.items()
        }
    return {
        "weights": weights,
        "paired_task_seeds": len(common),
        "all_weights_all_conditions_success": len(common_success),
        "rows": rows,
        "release_vertical_relative_to_smallest_weight": vertical,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = analyze([json.loads(p.read_text(encoding="utf-8")) for p in args.results])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
