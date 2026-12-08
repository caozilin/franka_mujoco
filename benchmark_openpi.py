"""Run the registered Franka MuJoCo tasks through an OpenPI server."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from tasktol.benchmark.openpi_runner import (
    OpenPIBenchmarkConfig,
    run_openpi_benchmark,
    run_openpi_training_suite,
    run_openpi_unseen_object_suite,
    run_openpi_workspace_boundary_suite,
)
from tasktol.config import DEFAULT_REPLAN_STEPS
from tasktol.tolerance.oracle import (
    TOLERANCE_MODE_FULL_30,
    TOLERANCE_MODE_OFF,
    TOLERANCE_MODE_POLICY_PREDICTED,
)
from tasktol.simulation.robots import ROBOT_CHOICES
from tasktol.tolerance.so3_preprocessor import SO3PreprocessorSettings
from tasktol.tolerance.state import ACTION_DAMPING_MODES, DEFAULT_ACTION_DAMPING_MODE


TOLERANCE_CLI_MODES = {
    "off": TOLERANCE_MODE_OFF,
    "full30": TOLERANCE_MODE_FULL_30,
    "policy": TOLERANCE_MODE_POLICY_PREDICTED,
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
            "run all 22 short training tasks at the selected robot's IK boundary; "
            "move the source/device, keep the Post target nominal, exclude long tasks"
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
            "for example pi05_franka_mujoco_13d_10000"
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
    parser.add_argument("--replan-steps", type=int, default=DEFAULT_REPLAN_STEPS)
    parser.add_argument("--fixed-training", action="store_true", help="use the fixed training scene profile")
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
            "TaskTol source: off (Specific), full30 (all rotational axes "
            "enabled with symmetric 30deg bounds in Pre/Post), or policy "
            "(7D actions plus 6D directional tolerance prediction)"
        ),
    )
    parser.add_argument(
        "--tolerance-ema-alpha", type=float, default=0.25,
        help="stage-local tolerance EMA coefficient in (0,1]; 1 disables averaging",
    )
    parser.add_argument(
        "--action-damping", choices=ACTION_DAMPING_MODES, default=DEFAULT_ACTION_DAMPING_MODE,
        help="nominal-action activation for incremental rotation release (default: %(default)s)",
    )
    parser.add_argument(
        "--tolerance-correction", choices=("ema", "ema-tsr"), default="ema",
        help="EMA alone (default), or EMA followed by the shared TSR scalar correction",
    )
    parser.add_argument(
        "--tsr-max-step-deg", type=float, default=math.sqrt(3.0) * 4.5,
        help="maximum accepted SO(3) command step for TSR correction, in degrees",
    )
    parser.add_argument(
        "--tsr-acceptance", choices=("reject", "monitor"), default="reject",
        help="reject over-budget FK commands (default), or only record violations",
    )
    gpu = parser.add_mutually_exclusive_group()
    gpu.add_argument("--gpu-count", type=int, choices=range(1, 8), help="manage 1 to 7 GPU replicas, ids 0..N-1")
    gpu.add_argument("--gpu-ids", type=int, nargs='+', help="explicit GPU ids on the model host (1 to 7 cards)")
    parser.add_argument("--server-host", help="SSH destination for remote OpenPI; omit to launch locally")
    parser.add_argument("--server-openpi-root", default="../openpi", help="OpenPI checkout path on the model host")
    parser.add_argument("--server-uv", default="uv", help="uv executable on the model host")
    parser.add_argument("--policy-config", help="OpenPI training configuration for every replica")
    parser.add_argument("--checkpoint", help="checkpoint path on the model host")
    parser.add_argument("--asset-id", help="training dataset normalization asset id")
    parser.add_argument("--clients-per-gpu", type=int, default=1, help="local concurrent episode processes per GPU")
    parser.add_argument("--local-port-base", type=int, default=18000, help="first local SSH forwarding port")
    parser.add_argument("--server-startup-timeout", type=float, default=900.)
    parser.add_argument("--request-timeout", type=float, default=180.)
    parser.add_argument("--episode-timeout", type=float, default=1800.)
    parser.add_argument("--gpu-memory-fraction", type=float, default=.75)
    parser.add_argument("--retries", type=int, default=1, help="infrastructure retries per episode")
    parser.add_argument("--resume", type=Path, help="resume an immutable parallel experiment directory")
    parser.add_argument("--dry-run", action="store_true", help="write parallel plan without starting GPU services")
    parser.add_argument("--seed-plan", type=Path,
                        help="managed mode JSON mapping each task-directory name to its explicit episode seeds")
    parser.add_argument("--tolerances", choices=tuple(TOLERANCE_CLI_MODES), nargs='+',
                        help="managed comparison conditions; default: policy off full30")
    args = parser.parse_args()
    args.managed = args.gpu_count is not None or args.gpu_ids is not None
    if args.managed:
        args.gpu_ids = tuple(range(args.gpu_count)) if args.gpu_count else tuple(args.gpu_ids)
        if not 1 <= len(args.gpu_ids) <= 7 or len(set(args.gpu_ids)) != len(args.gpu_ids) or min(args.gpu_ids) < 0:
            parser.error("--gpu-ids requires 1 to 7 distinct nonnegative ids")
        if not args.policy_config or not args.checkpoint:
            parser.error("managed GPU mode requires --policy-config and --checkpoint")
        if args.api_key or args.host != '127.0.0.1':
            parser.error("managed replicas use local/SSH loopback connections; omit --host and --api-key")
        if args.tolerances and len(set(args.tolerances)) != len(args.tolerances):
            parser.error("--tolerances must be distinct")
        # A single source may still be selected with the existing --tolerance option.
        explicit_tolerance = any(v == '--tolerance' or v.startswith('--tolerance=') for v in sys.argv[1:])
        if args.tolerances and explicit_tolerance:
            parser.error("use --tolerance or --tolerances, not both")
        args.tolerances = args.tolerances or ([args.tolerance] if explicit_tolerance else ['policy', 'off', 'full30'])
    elif (args.tolerances or args.server_host or args.policy_config or args.checkpoint or args.asset_id
          or args.resume or args.dry_run or args.seed_plan or args.clients_per_gpu != 1):
        parser.error("service management and parallel options require --gpu-count or --gpu-ids")
    if not 0.0 < args.tolerance_ema_alpha <= 1.0:
        parser.error("--tolerance-ema-alpha must be in (0,1]")
    if not 0.0 < args.tsr_max_step_deg < 180.0:
        parser.error("--tsr-max-step-deg must be in (0,180)")
    if args.tolerance_correction != "ema" and (
        (not args.managed and args.tolerance == "off")
        or (args.managed and set(args.tolerances) == {'off'})
    ):
        parser.error("--tolerance-correction ema-tsr requires --tolerance policy or full30")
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
    if args.count <= 0 or (args.episodes_per_task is not None and args.episodes_per_task <= 0):
        parser.error("episode count must be positive")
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
        fixed_training=args.fixed_training,
        tolerance_mode=TOLERANCE_CLI_MODES[
            next((v for v in args.tolerances if v != 'off'), 'off') if args.managed else args.tolerance
        ],
        tolerance_prediction_ema_alpha=args.tolerance_ema_alpha,
        action_damping_mode=args.action_damping,
        so3_preprocessor=(
            SO3PreprocessorSettings(
                recovery_strategy="tsr_scalar",
                limits_source="ema",
                eligibility_mode="prediction" if args.tolerance == "policy" else "stage",
                maximum_step_rad=math.radians(args.tsr_max_step_deg),
                acceptance_mode=args.tsr_acceptance,
            ) if args.tolerance_correction == "ema-tsr" else None
        ),
        environment_randomization_probability=(
            args.environment_randomization_probability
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
    if args.managed:
        from tasktol.benchmark.openpi_parallel import ParallelBenchmarkConfig, run_parallel_benchmark
        from tasktol.benchmark.openpi_services import OpenPIServiceConfig
        services = OpenPIServiceConfig(
            gpu_ids=args.gpu_ids, openpi_root=args.server_openpi_root, server_host=args.server_host,
            policy_config=args.policy_config, checkpoint=args.checkpoint, asset_id=args.asset_id,
            uv=args.server_uv, port_base=args.port, local_port_base=args.local_port_base,
            startup_timeout=args.server_startup_timeout, request_timeout=args.request_timeout,
            memory_fraction=args.gpu_memory_fraction,
        )
        series = ('training_tasks' if args.all_training_tasks else 'workspace_boundary'
                  if args.all_workspace_boundary_tasks else 'unseen_objects' if args.all_unseen_object_tasks else 'single')
        parallel = ParallelBenchmarkConfig(
            services=services, series=series,
            tolerance_modes=tuple(TOLERANCE_CLI_MODES[v] for v in args.tolerances),
            clients_per_gpu=args.clients_per_gpu, episode_timeout=args.episode_timeout,
            retries=args.retries, resume_dir=args.resume, dry_run=args.dry_run,
            task_seeds=(json.loads(args.seed_plan.read_text(encoding="utf-8"))
                        if args.seed_plan is not None else None),
        )
        result = run_parallel_benchmark(config, parallel)
    elif args.all_training_tasks:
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
