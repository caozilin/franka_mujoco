"""Compare task-interaction and arm-only counterfactual annotation backends.

The benchmark intentionally fixes three registered tasks with different
declared XYZ tolerance masks and evaluates the same +20 degree Pre-grasp
intervention for 30 deterministic episode seeds with each backend.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)


CASES = (
    {
        "scene": "Geometry Plate - Upright Box",
        "task": "Blue block -> plate",
        "mask": ((0, 1, 0), (0, 0, 1)),
    },
    {
        "scene": "Geometry Plate - Ball",
        "task": "Ball -> plate",
        "mask": ((1, 1, 1), (1, 1, 1)),
    },
    {
        "scene": "Geometry Region - Upright Box",
        "task": "Place the object on the paper region",
        "mask": ((0, 1, 0), (0, 0, 0)),
    },
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--angle-deg", type=int, default=20)
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument("--output", type=Path, default=Path("counterfactual_method_comparison.json"))
    args = parser.parse_args()
    if args.trials <= 0:
        raise ValueError("--trials must be positive")

    rows: list[dict[str, object]] = []
    for case in CASES:
        for method in ("simulation", "kinematic"):
            successes = 0
            durations: list[float] = []
            reasons: dict[str, int] = {}
            for seed in range(args.trials):
                spec = CounterfactualTrialSpec(
                    scene=case["scene"], task=case["task"], seed=seed,
                    stage="pregrasp", axis="y", direction=1,
                    angle_deg=args.angle_deg, maximum_frames=args.max_frames,
                    controller_mode="sqp_specific", execution_mode=method,
                    sqp_stage_rotation_masks=case["mask"],
                )
                started = time.perf_counter()
                result = run_counterfactual_trial(spec)
                durations.append(time.perf_counter() - started)
                successes += int(result.success)
                reasons[result.termination_reason] = reasons.get(result.termination_reason, 0) + 1
            rows.append({
                "scene": case["scene"], "task": case["task"],
                "tolerance_mask": case["mask"], "method": method,
                "trials": args.trials, "angle_deg": args.angle_deg,
                "successes": successes,
                "success_rate": successes / args.trials,
                "mean_runtime_s": sum(durations) / len(durations),
                "termination_reasons": reasons,
            })
            print(f"{case['scene']} | {method}: {successes}/{args.trials}")
    payload = {
        "schema_version": "1.0",
        "definition": "same reverse-stage counterfactual intervention; simulation includes task interaction, kinematic excludes it",
        "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
