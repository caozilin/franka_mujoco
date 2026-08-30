"""Run the registered Franka MuJoCo tasks through an OpenPI server."""

from __future__ import annotations

import argparse
from pathlib import Path

from tasktol.benchmark.openpi_runner import (
    OpenPIBenchmarkConfig,
    run_openpi_benchmark,
    run_openpi_training_suite,
    run_openpi_unseen_object_suite,
    run_openpi_workspace_boundary_suite,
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
        help=(
            "run every collected task for --robot, or every built-in task "
            "when no dataset catalogue exists"
        ),
    )
    parser.add_argument(
        "--all-unseen-object-tasks", action="store_true",
        help="run the benchmark-only held-out-object task series",
    )
    parser.add_argument(
        "--all-workspace-boundary-tasks", action="store_true",
        help=(
            "run the 11 geometry tasks at the selected robot's IK boundary; "
            "move only the source object and keep the Post target nominal"
        ),
    )
    parser.add_argument(
        "--episodes-per-task", type=int,
        help="complete rollouts per task in either all-task suite (default: 2)",
    )
    parser.add_argument("--robot", choices=ROBOT_CHOICES, default="panda")
    parser.add_argument("--seed", type=int, default=-1, help="first domain seed; default -1 is nominal")
    parser.add_argument(
        "--variant-index", type=int,
        help=(
            "lock every rollout to one zero-based scene variant; for Click "
            "Bell, 0 is the gray bell and 1 is the blue bell"
        ),
    )
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("datasets/v1"),
        help=(
            "optional collected dataset metadata root; the built-in task "
            "catalogue is used when it contains no tasks for --robot"
        ),
    )
    parser.add_argument("--output-root", type=Path, default=Path("benchmark_results"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-key")
    parser.add_argument(
        "--run-name",
        help="label used for suite output, for example pi05_10k",
    )
    parser.add_argument(
        "--model-name",
        help=(
            "model/checkpoint label embedded in every result directory; "
            "for example pi05_franka_mujoco_joint19_10000"
        ),
    )
    parser.add_argument(
        "--placement-difficulty", type=float, default=0.0,
        help="Home-orientation tabletop reachability difficulty in [0, 1]",
    )
    parser.add_argument("--reachability-map-dir", type=Path, default=None)
    parser.add_argument(
        "--workspace-boundary-distance-min", type=float, default=1.0,
        help=(
            "minimum boundary offset factor in [0,2]; 1 is the IK curve and "
            "each 0.1 is 5 cm along its normal"
        ),
    )
    parser.add_argument(
        "--workspace-boundary-distance-max", type=float, default=1.0,
        help="maximum boundary offset factor sampled per boundary episode",
    )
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
    environment = parser.add_mutually_exclusive_group()
    environment.add_argument(
        "--environment-randomization",
        dest="environment_randomization_probability",
        action="store_const", const=1.0,
        help=(
            "randomize table, front camera and lighting in every episode"
        ),
    )
    environment.add_argument(
        "--no-environment-randomization",
        dest="environment_randomization_probability",
        action="store_const", const=0.0,
        help="keep table, front camera and lighting nominal in every episode",
    )
    environment.add_argument(
        "--environment-randomization-ratio",
        "--environment-randomization-probability",
        dest="environment_randomization_probability",
        type=float,
        help=(
            "per-task episode ratio in [0, 1] with table/camera/lighting "
            "randomization; the exact rounded count is selected reproducibly"
        ),
    )
    parser.set_defaults(environment_randomization_probability=0.0)
    parser.add_argument(
        "--tolerance",
        choices=tuple(TOLERANCE_CLI_MODES),
        default="off",
        help=(
            "TaskTol source: off (Specific), dataset (oracle target pose plus "
            "hard-coded v1_tolerance_summary_v2 tolerance), or policy "
            "(joint19 target and tolerance prediction)"
        ),
    )
    args = parser.parse_args()
    suite_modes = sum((
        int(args.all_training_tasks),
        int(args.all_unseen_object_tasks),
        int(args.all_workspace_boundary_tasks),
    ))
    if suite_modes > 1:
        parser.error("choose only one all-task suite")
    if suite_modes and args.task is not None:
        parser.error("task cannot be supplied together with an all-task suite")
    if not suite_modes and args.task is None:
        parser.error("provide a task or select an all-task suite")
    if suite_modes and args.count is not None:
        parser.error("use --episodes-per-task with an all-task suite")
    if suite_modes and args.variant_index is not None:
        parser.error("--variant-index is only supported for a single task")
    if not suite_modes and args.episodes_per_task is not None:
        parser.error("--episodes-per-task requires an all-task suite")
    if args.all_workspace_boundary_tasks:
        if args.placement_difficulty != 0.0:
            parser.error(
                "workspace-boundary mode uses its built-in difficulty; "
                "omit --placement-difficulty",
            )
        args.count = args.episodes_per_task or 3
    else:
        args.count = args.episodes_per_task or args.count or 2
    if not 0.0 <= args.environment_randomization_probability <= 1.0:
        parser.error("--environment-randomization-ratio must be in [0, 1]")
    if args.variant_index is not None and args.variant_index < 0:
        parser.error("--variant-index must be non-negative")
    if not (
        0.0 <= args.workspace_boundary_distance_min
        <= args.workspace_boundary_distance_max <= 2.0
    ):
        parser.error(
            "workspace-boundary distance factors must satisfy "
            "0 <= min <= max <= 2",
        )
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
        scene_variant_index=args.variant_index,
        host=args.host,
        port=args.port,
        api_key=args.api_key,
        maximum_steps=args.max_steps,
        replan_steps=args.replan_steps,
        tolerance_mode=TOLERANCE_CLI_MODES[args.tolerance],
        environment_randomization_probability=(
            args.environment_randomization_probability
        ),
        controller_mode=args.controller.replace("-", "_"),
        orientation_reference_mode=(
            ORIENTATION_REFERENCE_CLI_MODES[args.orientation_reference]
        ),
        placement_difficulty=args.placement_difficulty,
        reachability_map_dir=args.reachability_map_dir,
        workspace_boundary_distance_min=(
            args.workspace_boundary_distance_min
        ),
        workspace_boundary_distance_max=(
            args.workspace_boundary_distance_max
        ),
        run_name=args.run_name,
        model_name=args.model_name,
    )
    if args.all_training_tasks:
        result = run_openpi_training_suite(config)
    elif args.all_unseen_object_tasks:
        result = run_openpi_unseen_object_suite(config)
    elif args.all_workspace_boundary_tasks:
        result = run_openpi_workspace_boundary_suite(config)
    else:
        result = run_openpi_benchmark(config)
    print(f"Benchmark complete: {result}")


if __name__ == "__main__":
    main()
