"""Compare Yoshikawa behavior in ordinary and workspace-boundary layouts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


CONDITIONS = ("strict", "release_30deg")


def _episode_map(payload: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    return {
        (episode["dataset_task_id"], int(episode["seed"])): episode
        for episode in payload["episodes"]
    }


def _relative(reference: float, candidate: float) -> float:
    return 100.0 * (candidate - reference) / max(abs(reference), 1e-12)


def _frame_values(condition: dict[str, Any], metric: str) -> np.ndarray:
    frame = condition["jacobian"]["frame_values"]
    if metric == "yoshikawa":
        return np.asarray(frame["yoshikawa_raw"], dtype=float)
    if metric == "sigma_min_full":
        return np.asarray(frame["sigma_min_full"], dtype=float)
    if metric == "other_five_product":
        y = np.asarray(frame["yoshikawa_raw"], dtype=float)
        sigma = np.asarray(frame["sigma_min_full"], dtype=float)
        return y / np.maximum(sigma, 1e-15)
    raise KeyError(metric)


def _trajectory_metric(condition: dict[str, Any], metric: str) -> float:
    return float(np.mean(_frame_values(condition, metric)))


def _paired_improvements(
    episodes: list[dict[str, Any]], metric: str,
) -> np.ndarray:
    return np.asarray([
        _relative(
            _trajectory_metric(episode["conditions"]["strict"], metric),
            _trajectory_metric(episode["conditions"]["release_30deg"], metric),
        )
        for episode in episodes
    ])


def _summary(values: np.ndarray) -> dict[str, float | int]:
    return {
        "n": int(len(values)),
        "mean_percent": float(np.mean(values)),
        "median_percent": float(np.median(values)),
        "positive_rate": float(np.mean(values > 0.0)),
    }


def _response_summary(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        metric: _summary(_paired_improvements(episodes, metric))
        for metric in ("yoshikawa", "sigma_min_full", "other_five_product")
    }


def _success_group(episode: dict[str, Any]) -> str:
    strict = bool(episode["conditions"]["strict"]["task_success"])
    release = bool(episode["conditions"]["release_30deg"]["task_success"])
    return {
        (True, True): "both_success",
        (True, False): "strict_only",
        (False, True): "release_only",
        (False, False): "both_failed",
    }[(strict, release)]


def _phase_slices(condition: dict[str, Any]) -> dict[str, slice]:
    indices = {
        item["transition"]: int(item["interval_index"])
        for item in condition["phase_boundaries"]
    }
    count = int(condition["jacobian"]["samples"])
    first = indices.get("pregrasp->grasp", count)
    second = indices.get("grasp->postgrasp", count)
    return {
        "pregrasp": slice(0, first),
        "grasp": slice(first, second),
        "postgrasp_and_release": slice(second, count),
    }


def _phase_response(
    episodes: list[dict[str, Any]], metric: str,
) -> dict[str, Any]:
    result: dict[str, list[float]] = defaultdict(list)
    for episode in episodes:
        strict = episode["conditions"]["strict"]
        release = episode["conditions"]["release_30deg"]
        for phase, strict_slice in _phase_slices(strict).items():
            release_slice = _phase_slices(release)[phase]
            strict_values = _frame_values(strict, metric)[strict_slice]
            release_values = _frame_values(release, metric)[release_slice]
            if len(strict_values) and len(release_values):
                result[phase].append(_relative(
                    float(np.mean(strict_values)),
                    float(np.mean(release_values)),
                ))
    return {
        phase: _summary(np.asarray(values)) for phase, values in result.items()
    }


def _log_decomposition(
    episodes: list[dict[str, Any]], phase: str | None = None,
) -> dict[str, Any]:
    """Use log(mY ratio)=log(sigma_min ratio)+log(other-product ratio)."""
    per_seed: dict[str, list[float]] = {
        "yoshikawa": [],
        "sigma_min_full": [],
        "other_five_product": [],
    }
    maximum_identity_error = 0.0
    for episode in episodes:
        strict = episode["conditions"]["strict"]
        release = episode["conditions"]["release_30deg"]
        strict_slice = (
            slice(None) if phase is None else _phase_slices(strict)[phase]
        )
        release_slice = (
            slice(None) if phase is None else _phase_slices(release)[phase]
        )
        logs = {}
        for metric in per_seed:
            left = _frame_values(strict, metric)[strict_slice]
            right = _frame_values(release, metric)[release_slice]
            count = min(len(left), len(right))
            logs[metric] = np.log(
                np.maximum(right[:count], 1e-15)
                / np.maximum(left[:count], 1e-15)
            )
            per_seed[metric].append(float(np.mean(logs[metric])))
        maximum_identity_error = max(
            maximum_identity_error,
            float(np.max(np.abs(
                logs["yoshikawa"]
                - logs["sigma_min_full"]
                - logs["other_five_product"]
            ))),
        )
    result = {}
    for metric, values in per_seed.items():
        array = np.asarray(values)
        result[metric] = {
            "mean_log_change": float(np.mean(array)),
            "geometric_mean_change_percent": float(
                100.0 * np.expm1(np.mean(array))
            ),
            "median_seed_log_change": float(np.median(array)),
            "positive_seed_rate": float(np.mean(array > 0.0)),
        }
    result["maximum_log_identity_error"] = maximum_identity_error
    return result


def analyze(normal: dict[str, Any], boundary: dict[str, Any]) -> dict[str, Any]:
    normal_map = _episode_map(normal)
    boundary_map = _episode_map(boundary)
    keys = sorted(normal_map.keys() & boundary_map.keys())
    normal_episodes = [normal_map[key] for key in keys]
    boundary_episodes = [boundary_map[key] for key in keys]
    boundary_both_keys = [
        key for key in keys if _success_group(boundary_map[key]) == "both_success"
    ]
    all_four_keys = [
        key for key in boundary_both_keys
        if _success_group(normal_map[key]) == "both_success"
    ]

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for episode in boundary_episodes:
        groups[_success_group(episode)].append(episode)

    baseline_shifts = {}
    for condition in CONDITIONS:
        baseline_shifts[condition] = {}
        for metric in ("yoshikawa", "sigma_min_full", "other_five_product"):
            shifts = np.asarray([
                _relative(
                    _trajectory_metric(normal_map[key]["conditions"][condition], metric),
                    _trajectory_metric(boundary_map[key]["conditions"][condition], metric),
                )
                for key in keys
            ])
            baseline_shifts[condition][metric] = _summary(shifts)

    per_task = []
    for task in sorted({key[0] for key in keys}):
        task_keys = [key for key in keys if key[0] == task]
        task_boundary_both = [
            key for key in task_keys
            if _success_group(boundary_map[key]) == "both_success"
        ]
        per_task.append({
            "task": task,
            "normal_all": _response_summary([normal_map[key] for key in task_keys]),
            "boundary_all": _response_summary([boundary_map[key] for key in task_keys]),
            "normal_on_boundary_both_success_keys": _response_summary([
                normal_map[key] for key in task_boundary_both
            ]),
            "boundary_both_success": _response_summary([
                boundary_map[key] for key in task_boundary_both
            ]),
        })

    boundary_both = [boundary_map[key] for key in boundary_both_keys]
    normal_matched = [normal_map[key] for key in boundary_both_keys]
    return {
        "paired_seed_count": len(keys),
        "normal_all": _response_summary(normal_episodes),
        "boundary_all": _response_summary(boundary_episodes),
        "matched_boundary_both_success": {
            "keys": len(boundary_both_keys),
            "normal": _response_summary(normal_matched),
            "boundary": _response_summary(boundary_both),
        },
        "matched_log_decomposition": {
            "normal": _log_decomposition(normal_matched),
            "boundary": _log_decomposition(boundary_both),
        },
        "all_four_success": {
            "keys": len(all_four_keys),
            "normal": _response_summary([normal_map[key] for key in all_four_keys]),
            "boundary": _response_summary([boundary_map[key] for key in all_four_keys]),
        },
        "boundary_success_groups": {
            name: _response_summary(episodes) for name, episodes in groups.items()
        },
        "normal_to_boundary_absolute_metric_shift": baseline_shifts,
        "boundary_both_success_phase_response": {
            metric: _phase_response(boundary_both, metric)
            for metric in ("yoshikawa", "sigma_min_full", "other_five_product")
        },
        "boundary_both_success_phase_log_decomposition": {
            phase: _log_decomposition(boundary_both, phase)
            for phase in (
                "pregrasp", "grasp", "postgrasp_and_release",
            )
        },
        "per_task": per_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("normal", type=Path)
    parser.add_argument("boundary", type=Path)
    args = parser.parse_args()
    normal = json.loads(args.normal.read_text(encoding="utf-8"))
    boundary = json.loads(args.boundary.read_text(encoding="utf-8"))
    result = analyze(normal, boundary)
    output = args.boundary.parent / "yoshikawa_drop_analysis.json"
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
