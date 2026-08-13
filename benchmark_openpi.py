"""Run the dataset-backed Franka MuJoCo benchmark through an OpenPI server."""

from __future__ import annotations

import argparse
from pathlib import Path

from tasktol.benchmark.openpi_runner import (
    OpenPIBenchmarkConfig,
    run_openpi_benchmark,
    run_openpi_training_suite,
    run_openpi_unseen_object_suite,
)
from tasktol.tolerance.oracle import (
    TOLERANCE_MODE_DATASET_ORACLE,
    TOLERANCE_MODE_OFF,
    TOLERANCE_MODE_POLICY_PREDICTED,
)
from tasktol.simulation.robots import ROBOT_CHOICES
from tasktol.tolerance.state import (
    ORIENTATION_REFERENCE_BASELINE,
    ORIENTATION_REFERENCE_SHADOW,
)


TOLERANCE_CLI_MODES = {
    "off": TOLERANCE_MODE_OFF,
    "dataset": TOLERANCE_MODE_DATASET_ORACLE,
    "policy": TOLERANCE_MODE_POLICY_PREDICTED,
}
ORIENTATION_REFERENCE_CLI_MODES = {
    "shadow": ORIENTATION_REFERENCE_SHADOW,
    "baseline": ORIENTATION_REFERENCE_BASELINE,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", nargs="?",
        help="task_id, task_name, or dataset task-directory name",
    )
    parser.add_argument(
        "count", nargs="?", type=int,
        help="number of complete rollout episodes for a single task",
    )
    parser.add_argument(
        "--all-training-tasks", action="store_true",
        help="run every dataset task available for --robot",
    )
    parser.add_argument(
        "--all-unseen-object-tasks", action="store_true",
        help="run the benchmark-only held-out-object task series",
    )
    parser.add_argument(
        "--episodes-per-task", type=int,
        help="complete rollouts per task in either all-task suite (default: 2)",
    )
    parser.add_argument("--robot", choices=ROBOT_CHOICES, default="panda")
    parser.add_argument("--seed", type=int, default=-1, help="first domain seed; default -1 is nominal")
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/v1"))
    parser.add_argument("--output-root", type=Path, default=Path("benchmark_results"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-key")
    parser.add_argument(
        "--run-name",
        help="label used for suite output, for example pi05_10k",
    )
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
        "--orientation-reference",
        choices=tuple(ORIENTATION_REFERENCE_CLI_MODES),
        default="shadow",
        help=(
            "SQP rotational reference propagation: shadow removes historical "
            "non-tolerance leakage; baseline preserves the previous version"
        ),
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
            "rotation tolerance source: off (Specific), dataset (hard-coded "
            "v1_tolerance_summary_v2), or policy (joint19 prediction)"
        ),
    )
    args = parser.parse_args()
    suite_modes = int(args.all_training_tasks) + int(args.all_unseen_object_tasks)
    if suite_modes > 1:
        parser.error("choose only one all-task suite")
    if suite_modes and args.task is not None:
        parser.error("task cannot be supplied together with an all-task suite")
    if not suite_modes and args.task is None:
        parser.error("provide a task or select an all-task suite")
    if suite_modes and args.count is not None:
        parser.error("use --episodes-per-task with an all-task suite")
    if not suite_modes and args.episodes_per_task is not None:
        parser.error("--episodes-per-task requires an all-task suite")
    args.count = args.episodes_per_task or args.count or 2
    return args


def main() -> None:
    args = parse_args()
    config = OpenPIBenchmarkConfig(
        task=args.task or "*",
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
        orientation_reference_mode=(
            ORIENTATION_REFERENCE_CLI_MODES[args.orientation_reference]
        ),
        placement_difficulty=args.placement_difficulty,
        reachability_map_dir=args.reachability_map_dir,
        run_name=args.run_name,
    )
    if args.all_training_tasks:
        result = run_openpi_training_suite(config)
    elif args.all_unseen_object_tasks:
        result = run_openpi_unseen_object_suite(config)
    else:
        result = run_openpi_benchmark(config)
    print(f"Benchmark complete: {result}")


if __name__ == "__main__":
    main()
