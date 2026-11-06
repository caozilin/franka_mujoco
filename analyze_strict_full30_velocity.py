"""Pair successful strict/full-30 training rollouts and compare joint speed."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from tasktol.data.annotation_io import write_json
from benchmark_full_tolerance_success import TASK_IDS, selected_task_ids


def _read_row(root: Path, task_id: str, seed: int) -> dict:
    return json.loads((root / task_id / f"seed_{seed:03d}" / "result.json").read_text())


def _speed(row: dict) -> float | None:
    if not row["success"]:
        return None
    value = row.get("rollout", {}).get("standard_metrics", {}).get("velocity_rad_s")
    if value is None or not math.isfinite(float(value)) or float(value) < 0.0:
        return None
    return float(value)


def compare_rows(release: list[dict], strict: list[dict],
                 task_ids: tuple[str, ...], seeds: range) -> dict:
    expected = {(task_id, seed) for task_id in task_ids for seed in seeds}

    def index(rows: list[dict], label: str) -> dict[tuple[str, int], dict]:
        selected = {(row["task_id"], row["seed"]): row for row in rows}
        if len(selected) != len(rows) or set(selected) != expected:
            raise ValueError(f"{label} rows must contain each requested task/seed exactly once")
        return selected

    release_by_key = index(release, "release")
    strict_by_key = index(strict, "strict")
    pairs = []
    for task_id in task_ids:
        for seed in seeds:
            full = release_by_key[(task_id, seed)]
            zero = strict_by_key[(task_id, seed)]
            full_speed, zero_speed = _speed(full), _speed(zero)
            comparable = full_speed is not None and zero_speed is not None
            delta = full_speed - zero_speed if comparable else None
            outcome = (
                "worse" if delta is not None and delta > 1.0e-12
                else "better" if delta is not None and delta < -1.0e-12
                else "equal" if comparable
                else "release_failed" if not full["success"]
                else "strict_failed" if not zero["success"]
                else "invalid_speed"
            )
            pairs.append({
                "task_id": task_id,
                "seed": seed,
                "release_success": bool(full["success"]),
                "release_reason": full["reason"],
                "strict_success": bool(zero["success"]),
                "strict_reason": zero["reason"],
                "release_velocity_rad_s": full_speed,
                "strict_velocity_rad_s": zero_speed,
                "delta_release_minus_strict_rad_s": delta,
                "relative_change_vs_strict": (
                    delta / zero_speed if comparable and zero_speed > 0.0 else None
                ),
                "outcome": outcome,
            })

    def tally(selected: list[dict]) -> dict:
        counts = Counter(pair["outcome"] for pair in selected)
        comparable = counts["worse"] + counts["better"] + counts["equal"]
        release_success = sum(pair["release_success"] for pair in selected)
        strict_success = sum(pair["strict_success"] for pair in selected)
        return {
            "seeds": len(selected),
            "release_success": release_success,
            "strict_success": strict_success,
            "both_successful_with_valid_velocity": comparable,
            "release_success_strict_failed": sum(
                pair["release_success"] and not pair["strict_success"] for pair in selected
            ),
            "strict_success_release_failed": sum(
                pair["strict_success"] and not pair["release_success"] for pair in selected
            ),
            "release_velocity_worse": counts["worse"],
            "release_velocity_better": counts["better"],
            "release_velocity_equal": counts["equal"],
            "invalid_velocity_pairs": counts["invalid_speed"],
            "worse_fraction_among_comparable": counts["worse"] / comparable if comparable else None,
        }

    return {
        "definition": (
            "Among seeds where both full-30 and strict runs succeeded with finite nonnegative "
            "optimized-10Hz mean joint velocity, count full-30 as worse when its velocity "
            "exceeds strict by more than 1e-12 rad/s. Failed/partial runs are excluded."
        ),
        "overall": tally(pairs),
        "tasks": [
            {"task_id": task_id, **tally([pair for pair in pairs if pair["task_id"] == task_id])}
            for task_id in task_ids
        ],
        "pairs": pairs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict-root", type=Path, required=True)
    parser.add_argument("--release-original-root", type=Path, required=True)
    parser.add_argument("--release-recheck-root", type=Path, required=True)
    parser.add_argument("--release-remaining-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=100)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    task_ids = selected_task_ids("all")
    seeds = range(args.seeds)
    release, strict = [], []
    for task_id in task_ids:
        for seed in seeds:
            if task_id in TASK_IDS:
                corrected = args.release_recheck_root / task_id / f"seed_{seed:03d}" / "result.json"
                root = args.release_recheck_root if corrected.exists() else args.release_original_root
            else:
                root = args.release_remaining_root
            release.append(_read_row(root, task_id, seed))
            strict.append(_read_row(args.strict_root, task_id, seed))
    report = compare_rows(release, strict, task_ids, seeds)
    report["sources"] = {
        "strict_root": str(args.strict_root.resolve()),
        "release_original_root": str(args.release_original_root.resolve()),
        "release_recheck_root": str(args.release_recheck_root.resolve()),
        "release_remaining_root": str(args.release_remaining_root.resolve()),
    }
    write_json(args.output, report)
    overall = report["overall"]
    print(f"Compared {overall['both_successful_with_valid_velocity']} successful pairs; "
          f"full-30 worse in {overall['release_velocity_worse']} "
          f"({overall['worse_fraction_among_comparable']:.1%}).")
    for task in report["tasks"]:
        print(f"{task['task_id']}: {task['release_velocity_worse']}/"
              f"{task['both_successful_with_valid_velocity']} "
              f"({task['worse_fraction_among_comparable']:.1%})"
              if task["worse_fraction_among_comparable"] is not None
              else f"{task['task_id']}: no comparable successful pairs")


if __name__ == "__main__":
    main()
