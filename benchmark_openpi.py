"""Run the dataset-backed Franka MuJoCo benchmark through an OpenPI server."""

from __future__ import annotations

import argparse
from pathlib import Path

from tasktol.benchmark.openpi_runner import OpenPIBenchmarkConfig, run_openpi_benchmark
from tasktol.tolerance.oracle import (
    TOLERANCE_MODE_DATASET_ORACLE,
    TOLERANCE_MODE_OFF,
    TOLERANCE_MODE_POLICY_PREDICTED,
)
from tasktol.simulation.robots import ROBOT_CHOICES


TOLERANCE_CLI_MODES = {
    "off": TOLERANCE_MODE_OFF,
    "dataset": TOLERANCE_MODE_DATASET_ORACLE,
    "policy": TOLERANCE_MODE_POLICY_PREDICTED,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="task_id or task_name read from task_metadata.json")
    parser.add_argument("count", type=int, help="number of rollout episodes")
    parser.add_argument("--robot", choices=ROBOT_CHOICES, default="panda")
    parser.add_argument("--seed", type=int, default=-1, help="first domain seed; default -1 is nominal")
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("benchmark_results"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-key")
    parser.add_argument(
        "--placement-difficulty", type=float, default=0.0,
        help="Home-orientation tabletop reachability difficulty in [0, 1]",
    )
    parser.add_argument("--reachability-map-dir", type=Path, default=None)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--replan-steps", type=int, default=10)
    parser.add_argument(
        "--controller",
        choices=("ranged", "block-sqp"),
        default="ranged",
        help="Cartesian controller; block-sqp jointly optimizes each action chunk",
    )
    parser.add_argument(
        "--environment-randomization",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "randomize table, front camera and lighting; disable to keep "
            "them nominal while object layout and grasp planning still use seed"
        ),
    )
    parser.add_argument(
        "--tolerance",
        choices=tuple(TOLERANCE_CLI_MODES),
        default="off",
        help=(
            "rotation tolerance source: off (Specific), dataset (task rules), "
            "or policy (joint16 prediction)"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_openpi_benchmark(OpenPIBenchmarkConfig(
        task=args.task,
        count=args.count,
        robot_uid=args.robot,
        dataset_root=args.dataset_root,
        output_root=args.output_root,
        seed=args.seed,
        host=args.host,
        port=args.port,
        api_key=args.api_key,
        maximum_steps=args.max_steps,
        replan_steps=args.replan_steps,
        tolerance_mode=TOLERANCE_CLI_MODES[args.tolerance],
        environment_randomization=args.environment_randomization,
        controller_mode=args.controller.replace("-", "_"),
        placement_difficulty=args.placement_difficulty,
        reachability_map_dir=args.reachability_map_dir,
    ))
    print(f"Benchmark complete: {result}")


if __name__ == "__main__":
    main()
