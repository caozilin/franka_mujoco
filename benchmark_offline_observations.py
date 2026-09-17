"""Compare offline OpenPI outputs on paired preset tolerance rollouts."""

from __future__ import annotations

import argparse
from pathlib import Path

from tasktol.benchmark.offline_observation_runner import (
    OfflineObservationBenchmarkConfig,
    run_offline_observation_benchmark,
)
from tasktol.simulation.robots import ROBOT_CHOICES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tasks", nargs="+",
        help="task_id, task name, or dataset task-directory name(s)",
    )
    parser.add_argument(
        "-N", "--seeds-per-task", type=int, default=3,
        help="paired seeds per task (default: 3)",
    )
    parser.add_argument(
        "--seed", type=int, default=-1,
        help="first seed; -1 starts with the nominal object layout",
    )
    parser.add_argument("--robot", choices=ROBOT_CHOICES, default="panda")
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/v1"))
    parser.add_argument(
        "--output-root", type=Path, default=Path("offline_observation_results"),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-key")
    parser.add_argument(
        "--replan-steps", type=int, default=10,
        help="infer once per action chunk (default: every 10 frames)",
    )
    parser.add_argument(
        "--controller",
        choices=("constrained_sqp", "ipopt"),
        default="constrained_sqp",
        help="single-step constrained optimizer backend",
    )
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--run-name", default="preset_observation_pair")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_offline_observation_benchmark(
        OfflineObservationBenchmarkConfig(
            tasks=tuple(args.tasks),
            seeds_per_task=args.seeds_per_task,
            robot_uid=args.robot,
            dataset_root=args.dataset_root,
            output_root=args.output_root,
            initial_seed=args.seed,
            host=args.host,
            port=args.port,
            api_key=args.api_key,
            replan_steps=args.replan_steps,
            controller_mode=args.controller,
            maximum_steps=args.max_steps,
            run_name=args.run_name,
        )
    )
    print(f"Paired offline benchmark complete: {result}")


if __name__ == "__main__":
    main()
