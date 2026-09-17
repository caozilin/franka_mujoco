"""Search task-level tolerances, then refine them per dataset episode."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from tasktol.counterfactual import (
    CounterfactualSearchConfig,
    search_task_tolerance,
)
from tasktol.simulation.robots import ROBOT_CHOICES
from tasktol.data.task_sets import (
    GEOMETRIC_BASIS_SUBCATEGORY,
    resolve_training_task,
    training_tasks,
)


DEFAULT_TRAINING_ROBOT = "panda"


@dataclass(frozen=True)
class ToleranceAnnotationJob:
    """One registered task found below a robot dataset root."""

    scene: str
    task: str
    dataset_dir: Path
    rollout_dir: Path | None


def dataset_annotation_plan(
    dataset_root: Path,
    robot_uid: str,
    rollout_output_root: Path | None = None,
) -> tuple[ToleranceAnnotationJob, ...]:
    """Discover registered task datasets in registry order."""
    dataset_root = Path(dataset_root)
    robot_root = dataset_root / robot_uid
    jobs: list[ToleranceAnnotationJob] = []
    for scene, task in training_tasks():
        if (
            robot_uid != DEFAULT_TRAINING_ROBOT
            and scene.subcategory != GEOMETRIC_BASIS_SUBCATEGORY
        ):
            continue
        dataset_dir = robot_root / scene.scene_id / task.task_id
        if not dataset_dir.is_dir():
            continue
        has_manifest = (dataset_dir / "manifest.json").is_file()
        has_episode = any(dataset_dir.glob("episode_*_seed_*"))
        if not has_manifest and not has_episode:
            continue
        rollout_dir = (
            None
            if rollout_output_root is None
            else Path(rollout_output_root)
            / robot_uid
            / scene.scene_id
            / task.task_id
        )
        jobs.append(ToleranceAnnotationJob(
            scene.scene_id,
            task.task_id,
            dataset_dir,
            rollout_dir,
        ))
    return tuple(jobs)


def annotation_job_complete(job: ToleranceAnnotationJob) -> bool:
    """Return whether annotation and requested rollout export are complete."""
    annotation_path = job.dataset_dir / "tolerance_annotation.json"
    if not annotation_path.is_file():
        return False
    return bool(
        job.rollout_dir is None
        or (job.rollout_dir / "manifest.json").is_file()
    )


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
    parser.add_argument(
        "--dataset-root", type=Path, default=None,
        help=(
            "dataset collection root, for example datasets/v1; when set, "
            "annotate every registered task found below <root>/<robot>"
        ),
    )
    parser.add_argument(
        "--rollout-output", "--rollout-output-root",
        dest="rollout_output_root", type=Path, default=None,
        help=(
            "optional rollout dataset root, for example datasets/v1_tolerance; "
            "providing it automatically enables final per-episode rollout export"
        ),
    )
    parser.add_argument("--robot", choices=ROBOT_CHOICES, default="panda")
    parser.add_argument(
        "--execution-mode", choices=("simulation", "kinematic"),
        default="simulation",
        help=(
            "counterfactual backend: simulation uses the full task rollout; "
            "kinematic uses bounded FK/IK and robot self-collision only"
        ),
    )
    parser.add_argument(
        "--optimizer-backend",
        choices=("constrained_sqp", "ipopt"),
        default="constrained_sqp",
        help="single-step backend for SQP-specific/release validation",
    )
    parser.add_argument(
        "--trials", type=int, default=50,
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
        help=(
            "parallel processes for counterfactual simulation and final "
            "rollout video export"
        ),
    )
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument("--target-error-deg", type=float, default=3.0)
    parser.add_argument(
        "--output", type=Path, default=None,
        help="legacy single-task dataset directory containing its episodes",
    )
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
            "reuse compatible trials in legacy single-task mode; dataset-root "
            "batch mode always resumes automatically unless --restart is set"
        ),
    )
    parser.add_argument(
        "--single-axis-only",
        type=str,
        default=None,
        help=(
            "comma-separated pre-grasp axes to search (e.g. 'x,y'); skips "
            "nominal baseline, SQP baseline, joint validation, and per-episode "
            "refinement. Must be combined with --post-bounds-from"
        ),
    )
    parser.add_argument(
        "--post-bounds-from",
        type=Path,
        default=None,
        help=(
            "path to existing tolerance_annotation.json from which post-grasp "
            "bounds are read and locked; used with --single-axis-only"
        ),
    )
    parser.add_argument(
        "--variant-index",
        type=int,
        default=None,
        help=(
            "fix every counterfactual rollout to one zero-based scene "
            "variant; by default the seed selects the variant"
        ),
    )
    parser.add_argument(
        "--annotation-filename",
        type=str,
        default="tolerance_annotation.json",
        help=(
            "output annotation JSON filename (default: tolerance_annotation.json); "
            "useful for writing single-axis results to a separate file"
        ),
    )
    return parser.parse_args()


def _search_config(
    args: argparse.Namespace,
    *,
    scene: str,
    task: str,
    dataset_dir: Path | None,
    rollout_dir: Path | None,
) -> CounterfactualSearchConfig:
    single_axis_text = getattr(args, "single_axis_only", None)
    single_axis = (
        tuple(single_axis_text.split(","))
        if single_axis_text
        else None
    )
    if single_axis is not None:
        single_axis = tuple(
            axis.strip().lower() for axis in single_axis
        )
        if getattr(args, "post_bounds_from", None) is None:
            raise ValueError(
                "--single-axis-only requires --post-bounds-from to supply "
                "locked post-grasp bounds"
            )
    return CounterfactualSearchConfig(
        scene=scene,
        task=task,
        robot_uid=args.robot,
        execution_mode=getattr(args, "execution_mode", "simulation"),
        sqp_backend=getattr(
            args, "optimizer_backend", "constrained_sqp",
        ),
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
        output_dir=dataset_dir,
        save_dataset_tolerance_videos=(
            args.save_dataset_tolerance_videos or rollout_dir is not None
        ),
        dataset_tolerance_output_dir=rollout_dir,
        single_axis_only=single_axis,
        post_bounds_path=getattr(args, "post_bounds_from", None),
        scene_variant_index=getattr(args, "variant_index", None),
        annotation_filename=getattr(
            args, "annotation_filename", "tolerance_annotation.json",
        ),
    )


def _discard_cached_outputs(
    output_dir: Path | None,
    annotation_filename: str = "tolerance_annotation.json",
) -> None:
    """Remove the trial cache and final annotation so the run restarts fresh."""
    if output_dir is None:
        print(
            "[restart] no --output provided; cache invalidation is a no-op. "
            "Specify --output to target an on-disk directory.",
        )
        return
    for filename in ("counterfactual_trials.jsonl", annotation_filename):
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
    if args.dataset_root is not None:
        if args.output is not None:
            raise ValueError(
                "--output is a legacy single-task directory and cannot be "
                "combined with --dataset-root"
            )
        jobs = dataset_annotation_plan(
            args.dataset_root,
            args.robot,
            args.rollout_output_root,
        )
        if not jobs:
            raise ValueError(
                "No registered task datasets found below "
                f"{Path(args.dataset_root) / args.robot}"
            )
        print(
            f"Counterfactual dataset plan: {len(jobs)} tasks, "
            f"robot={args.robot}, dataset_root={args.dataset_root}, "
            f"rollout_output={args.rollout_output_root or 'disabled'}"
        )
        for index, job in enumerate(jobs, start=1):
            if not args.restart and annotation_job_complete(job):
                print(
                    f"[{index}/{len(jobs)}] Already complete, skipping: "
                    f"{job.scene} / {job.task}"
                )
                continue
            print(
                f"[{index}/{len(jobs)}] {job.scene} / {job.task} "
                f"from {job.dataset_dir}"
            )
            config = _search_config(
                args,
                scene=job.scene,
                task=job.task,
                dataset_dir=job.dataset_dir,
                rollout_dir=job.rollout_dir,
            )
            if args.restart:
                if config.annotation_filename == "tolerance_annotation.json":
                    _discard_cached_outputs(config.output_dir)
                else:
                    _discard_cached_outputs(
                        config.output_dir, config.annotation_filename,
                    )
            else:
                print(
                    "[resume] reusing compatible completed rollouts in "
                    f"{config.output_dir}"
                )
            result = search_task_tolerance(config)
            print(f"Tolerance annotation complete: {result}")
        return

    if args.rollout_output_root is not None:
        training_scene, training_task = resolve_training_task(
            args.scene, args.task,
        )
        rollout_dir = (
            args.rollout_output_root
            / args.robot
            / training_scene.scene_id
            / training_task.task_id
        )
    else:
        rollout_dir = None
    config = _search_config(
        args,
        scene=args.scene,
        task=args.task,
        dataset_dir=args.output,
        rollout_dir=rollout_dir,
    )
    if args.restart or not args.reuse_cache:
        if config.annotation_filename == "tolerance_annotation.json":
            _discard_cached_outputs(config.output_dir)
        else:
            _discard_cached_outputs(
                config.output_dir, config.annotation_filename,
            )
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
