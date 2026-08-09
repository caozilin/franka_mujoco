"""Search task-level tolerances, then refine them per dataset episode."""

from __future__ import annotations

import argparse
from pathlib import Path

from tasktol.counterfactual import (
    CounterfactualSearchConfig,
    search_task_tolerance,
)
from tasktol.simulation.robots import ROBOT_CHOICES
from tasktol.data.task_sets import training_tasks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene", default="geometry_plate_box_upright",
        help="training scene ID from tasktol.data.task_sets",
    )
    parser.add_argument(
        "--task", default="geometry_plate_box_upright",
        help="task ID registered under the selected training scene",
    )
    parser.add_argument(
        "--list-training-tasks", action="store_true",
        help="list valid training scene/task ID pairs and exit",
    )
    parser.add_argument("--robot", choices=ROBOT_CHOICES, default="panda")
    parser.add_argument(
        "--trials", type=int, default=20,
        help="number of random seeds per single-axis search panel",
    )
    parser.add_argument(
        "--sqp-episodes", "--evaluation-episodes",
        dest="sqp_episodes", type=int, default=20,
        help=(
            "fallback random-seed count for joint optimizer validation; "
            "when the task dataset has episodes, every episode seed is used"
        ),
    )
    parser.add_argument("--success-rate", type=float, default=0.90)
    parser.add_argument(
        "--kinematic-quantile",
        type=float,
        default=0.95,
        help=(
            "beta in Q_beta(D_kin) for diagnostic panels; final joint "
            "validation always gates every episode"
        ),
    )
    parser.add_argument(
        "--max-soft-loss-ratio",
        type=float,
        default=1.20,
        help="epsilon relative to the paired nominal weighted loss",
    )
    parser.add_argument(
        "--kinematic-weights",
        nargs=4,
        type=float,
        metavar=("VEL", "ACC", "JERK", "MANIP"),
        default=(0.15, 0.30, 0.30, 0.25),
        help=(
            "weights for joint velocity, acceleration, jerk and "
            "manipulability; position and pose errors are not annotation metrics"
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
        "--save-dataset-tolerance-videos",
        action="store_true",
        help=(
            "for dataset-backed per-episode validation, mirror successful "
            "final SQP rollout videos under datasets/<robot>_tolerance; "
            "disabled by default"
        ),
    )
    parser.add_argument(
        "--restart", action="store_true",
        help=(
            "compatibility alias for the default behavior: discard existing "
            "counterfactual outputs and recompute every rollout"
        ),
    )
    parser.add_argument(
        "--reuse-cache", action="store_true",
        help=(
            "opt in to reusing compatible counterfactual trials; by default "
            "the trial cache and final annotation are discarded and rebuilt"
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
    if args.list_training_tasks:
        for scene, task in training_tasks():
            print(
                f"{scene.scene_id} / {task.task_id}  ->  "
                f"{scene.runtime_scene} / {task.runtime_task}"
            )
        return
    config = CounterfactualSearchConfig(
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
        save_dataset_tolerance_videos=args.save_dataset_tolerance_videos,
    )
    if args.restart or not args.reuse_cache:
        _discard_cached_outputs(config.output_dir)
    else:
        print(f"[cache] reusing compatible trials in {config.output_dir}")
    print(
        "Training task: "
        f"{config.training_scene_id}/{config.training_task_id} -> "
        f"{config.scene} / {config.task}"
    )
    result = search_task_tolerance(config)
    print(f"Tolerance annotation complete: {result}")


if __name__ == "__main__":
    main()
