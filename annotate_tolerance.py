"""Search task-level rotational tolerances with counterfactual rollouts."""

from __future__ import annotations

import argparse
from pathlib import Path

from tasktol.counterfactual import (
    CounterfactualSearchConfig,
    search_task_tolerance,
)
from tasktol.simulation.robots import ROBOT_CHOICES
from tasktol.tasks.catalog import BLOCK_TO_PLATE_TASK


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="Blocks")
    parser.add_argument("--task", default=BLOCK_TO_PLATE_TASK)
    parser.add_argument("--robot", choices=ROBOT_CHOICES, default="panda")
    parser.add_argument(
        "--trials", type=int, default=20,
        help="number of random seeds per single-axis search panel",
    )
    parser.add_argument(
        "--sqp-episodes", "--evaluation-episodes",
        dest="sqp_episodes", type=int, default=20,
        help=(
            "number of independent held-out seeds; each seed runs the four "
            "RangedIK/SQP x Specific/release evaluation conditions"
        ),
    )
    parser.add_argument("--success-rate", type=float, default=0.90)
    parser.add_argument(
        "--kinematic-quantile",
        type=float,
        default=0.95,
        help="beta in Q_beta(D_kin), default: 0.95",
    )
    parser.add_argument(
        "--max-soft-loss-ratio",
        type=float,
        default=1.25,
        help="epsilon relative to the paired nominal weighted loss",
    )
    parser.add_argument(
        "--kinematic-weights",
        nargs=6,
        type=float,
        metavar=("POS", "ROT", "ACC", "JERK", "MANIP", "MOVE"),
        default=(50.0, 10.0, 0.5, 0.3, 1.0, 0.1),
        help=(
            "weights for position, rotation, acceleration, jerk, "
            "manipulability and total joint movement"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="reproducibly generates the fixed case-seed panel",
    )
    parser.add_argument(
        "--bs",
        type=int,
        default=10,
        help="parallel counterfactual rollout processes",
    )
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument("--target-error-deg", type=float, default=3.0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--restart", action="store_true",
        help=(
            "discard the existing counterfactual trial cache and final "
            "tolerance annotation in --output before running, forcing a "
            "full re-rollout from scratch"
        ),
    )
    return parser.parse_args()


def _discard_cached_outputs(output_dir: Path | None) -> None:
    """Remove the trial cache and final annotation so the run restarts fresh."""
    if output_dir is None:
        print(
            "[restart] no --output provided; cache invalidation is a no-op. "
            "Specify --output to target an on-disk directory.",
        )
        return
    for filename in ("counterfactual_trials.jsonl", "tolerance_annotation.json"):
        path = output_dir / filename
        if path.exists():
            path.unlink()
            print(f"[restart] removed {path}")
        else:
            print(f"[restart] {path} not present, nothing to remove")


def main() -> None:
    args = parse_args()
    if args.restart:
        _discard_cached_outputs(args.output)
    result = search_task_tolerance(CounterfactualSearchConfig(
        scene=args.scene,
        task=args.task,
        robot_uid=args.robot,
        trials_per_value=args.trials,
        sqp_evaluation_trials=args.sqp_episodes,
        minimum_success_rate=args.success_rate,
        search_seed=args.seed,
        workers=args.bs,
        maximum_frames=args.max_frames,
        target_rotation_tolerance_deg=args.target_error_deg,
        kinematic_quantile=args.kinematic_quantile,
        maximum_soft_loss_ratio=args.max_soft_loss_ratio,
        kinematic_weights=tuple(args.kinematic_weights),
        output_dir=args.output,
    ))
    print(f"Tolerance annotation complete: {result}")


if __name__ == "__main__":
    main()
