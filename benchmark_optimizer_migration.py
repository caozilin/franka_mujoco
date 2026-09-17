#!/usr/bin/env python3
"""Compare legacy constrained SQP and IPOPT on geometry preset rollouts."""

from __future__ import annotations

import argparse
from pathlib import Path

from tasktol.benchmark.optimizer_migration_runner import (
    OptimizerMigrationConfig,
    run_optimizer_migration_benchmark,
)
from tasktol.tolerance.oracle import (
    TOLERANCE_MODE_DATASET_ORACLE,
    TOLERANCE_MODE_OFF,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", help="geometry task directory names")
    parser.add_argument("-N", "--seeds-per-task", type=int, default=1)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--robot", default="panda")
    parser.add_argument("--output-root", type=Path, default=Path("optimizer_migration_results"))
    parser.add_argument("--max-steps", type=int)
    parser.add_argument(
        "--tolerance", choices=("off", "dataset"), default="off",
    )
    parser.add_argument(
        "--tolerance-limit-deg",
        type=float,
        help="uniform directional limit on each active training-mask axis",
    )
    parser.add_argument(
        "--workspace-boundary-factor", type=float,
        help="place source objects at this workspace-boundary factor, e.g. 0.95",
    )
    parser.add_argument("--record-media", action="store_true")
    parser.add_argument(
        "--loss-profile",
        choices=("ranged", "delta_q_squared_conditioning_safeguard"),
        default="ranged",
    )
    parser.add_argument(
        "--loss-weights",
        nargs=3,
        type=float,
        metavar=("W_DQ", "W_ACCEL", "W_CONDITIONING"),
        default=(1.0, 0.0, 0.1),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = run_optimizer_migration_benchmark(OptimizerMigrationConfig(
        output_root=args.output_root,
        robot_uid=args.robot,
        task_names=tuple(args.tasks),
        seeds_per_task=args.seeds_per_task,
        initial_seed=args.seed,
        tolerance_mode=(
            TOLERANCE_MODE_DATASET_ORACLE
            if args.tolerance == "dataset" else TOLERANCE_MODE_OFF
        ),
        tolerance_limit_deg=args.tolerance_limit_deg,
        workspace_boundary_factor=args.workspace_boundary_factor,
        maximum_steps=args.max_steps,
        record_media=args.record_media,
        loss_profile=args.loss_profile,
        loss_weights=tuple(args.loss_weights),
    ))
    print(f"Optimizer migration benchmark complete: {path}")


if __name__ == "__main__":
    main()
