"""Command-line entry point for reproducible offscreen demonstration batches."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from tasktol.data import CollectionConfig, collect_batch
from tasktol.data.instructions import validate_instructions
from tasktol.data.task_sets import (
    DatasetScene,
    DatasetTask,
    GEOMETRIC_BASIS_SUBCATEGORY,
    fixed_training_tasks,
    training_tasks,
    weighted_training_plan,
)
from tasktol.tasks.catalog import BLOCK_TO_PLATE_TASK, CUBE_TO_PLATE_TASK
from tasktol.tasks.planning.perturbations import fixed_training_profile_revision
from tasktol.simulation.robots import ROBOT_CHOICES
from tasktol.simulation.scenes import SceneManager


DEFAULT_ROBOT_RATIO = (1, 1, 1)
DEFAULT_TRAINING_COPIES = 5
DEFAULT_TRAINING_ROBOT = "panda"
GEOMETRY_TRAINING_TASK_COUNT = 15


def _is_geometry_training_scene(scene: DatasetScene) -> bool:
    return scene.subcategory == GEOMETRIC_BASIS_SUBCATEGORY


def _weighted_training_plan_for_robot(
    copies: int,
    robot_uid: str,
) -> tuple[tuple[DatasetScene, DatasetTask, int], ...]:
    plan = weighted_training_plan(copies)
    if robot_uid == DEFAULT_TRAINING_ROBOT:
        return plan
    geometry = tuple(
        item for item in plan if _is_geometry_training_scene(item[0])
    )
    if len(geometry) != GEOMETRY_TRAINING_TASK_COUNT:
        raise RuntimeError(
            "Expected exactly 15 registered Geometric Basis Tasks, "
            f"found {len(geometry)}",
        )
    return geometry


def _non_franka_task_allowed(scene: str, task: str) -> bool:
    return any(
        _is_geometry_training_scene(training_scene)
        and training_scene.runtime_scene == scene
        and training_task.runtime_task == task
        for training_scene, training_task in training_tasks()
    )


@dataclass(frozen=True)
class CuratedCollectionJob:
    scene: DatasetScene
    task: DatasetTask
    robot_uid: str
    episode_count: int
    output_dir: Path
    variant_indices: tuple[int, ...] | None = None


def curated_collection_plan(
    copies: int = DEFAULT_TRAINING_COPIES,
    *,
    robot_uid: str = DEFAULT_TRAINING_ROBOT,
    output_root: Path = Path("datasets"),
    fixed_training: bool = False,
) -> tuple[CuratedCollectionJob, ...]:
    """Expand the robot-specific registered weighted collection plan."""
    if copies <= 0:
        raise ValueError("copies must be positive")
    if robot_uid not in ROBOT_CHOICES:
        raise ValueError(f"Unknown robot: {robot_uid}")
    root = Path(output_root)
    return tuple(
        CuratedCollectionJob(
            scene=scene,
            task=task,
            robot_uid=robot_uid,
            episode_count=episode_count,
            output_dir=root / robot_uid / scene.scene_id / task.task_id,
            variant_indices=(
                SceneManager.variant_indices_for_bodies(
                    scene.runtime_scene, task.variants.object_names,
                )
                if task.variants.object_names and not fixed_training else None
            ),
        )
        for scene, task, episode_count in (
            ((scene, task, copies) for scene, task in fixed_training_tasks())
            if fixed_training else _weighted_training_plan_for_robot(copies, robot_uid)
        )
    )


def _prepare_curated_instructions(job: CuratedCollectionJob) -> None:
    """Install task-specific language before the collector creates episodes."""
    job.output_dir.mkdir(parents=True, exist_ok=True)
    instructions = validate_instructions(
        job.task.task_id, job.task.instructions,
    )
    path = job.output_dir / "instructions.json"
    payload = {
        # The collector/planner uses the stable runtime task identifier. The
        # logical dataset identifier is retained alongside it for training.
        "task_id": job.task.runtime_task,
        "dataset_task_id": job.task.task_id,
        "instructions": instructions,
    }
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("task_id") != job.task.runtime_task:
            raise ValueError(f"Instruction file belongs to another task: {path}")
        return
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_collection_registration(
    job: CuratedCollectionJob,
    copies: int,
) -> None:
    path = job.output_dir / "collection_registration.json"
    path.write_text(json.dumps({
        "dataset_scene_id": job.scene.scene_id,
        "task_subcategory": job.scene.subcategory,
        "runtime_scene": job.scene.runtime_scene,
        "dataset_task_id": job.task.task_id,
        "runtime_task_id": job.task.runtime_task,
        "collection_weight": job.task.weight,
        "weight_copies": copies,
        "requested_episode_count": job.episode_count,
        "robot_uid": job.robot_uid,
        "allowed_scene_variant_indices": (
            None if job.variant_indices is None else list(job.variant_indices)
        ),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_robot_ratio(value: str) -> tuple[int, int, int]:
    """Parse Panda:xArm7:UR5e non-negative integer collection weights."""
    try:
        parts = tuple(int(part.strip()) for part in value.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "robot ratio must be three integers: panda:xarm7:ur5e"
        ) from error
    if len(parts) != len(ROBOT_CHOICES):
        raise argparse.ArgumentTypeError(
            "robot ratio must contain three values: panda:xarm7:ur5e"
        )
    if any(part < 0 for part in parts) or not any(parts):
        raise argparse.ArgumentTypeError(
            "robot ratio values must be non-negative and not all zero"
        )
    return parts


def collection_plan(
    episode_count: int,
    ratio: tuple[int, int, int] = DEFAULT_ROBOT_RATIO,
    robot: str | None = None,
) -> tuple[tuple[str, int], ...]:
    """Apportion total ``--episodes`` with the largest-remainder method."""
    if episode_count <= 0:
        raise ValueError("episode count must be positive")
    if robot is not None:
        if robot not in ROBOT_CHOICES:
            raise ValueError(f"Unknown robot: {robot}")
        return ((robot, episode_count),)
    active_count = sum(weight > 0 for weight in ratio)
    if episode_count < active_count:
        raise ValueError(
            "episode count must be at least the number of non-zero robot ratios"
        )
    weight_sum = sum(ratio)
    counts = [episode_count * weight // weight_sum for weight in ratio]
    remainders = [episode_count * weight % weight_sum for weight in ratio]
    unassigned = episode_count - sum(counts)
    order = sorted(
        range(len(ratio)),
        key=lambda index: (-remainders[index], index),
    )
    for index in order[:unassigned]:
        counts[index] += 1
    return tuple(
        (uid, count)
        for uid, count in zip(ROBOT_CHOICES, counts, strict=True)
        if count
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--single-task", action="store_true",
        help="use the legacy --scene/--task/--episodes collection mode",
    )
    parser.add_argument(
        "--fixed-training", action="store_true",
        help="collect the sixteen teleoperation-matched tasks with fixed assets and environment",
    )
    parser.add_argument(
        "--copies", type=int, default=DEFAULT_TRAINING_COPIES,
        help=(
            "number of complete preset-weight units in weighted mode "
            f"(default: {DEFAULT_TRAINING_COPIES})"
        ),
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="print the resolved collection plan without collecting episodes",
    )
    parser.add_argument(
        "--restart", action="store_true",
        help="discard existing weighted-task episodes instead of resuming to target counts",
    )
    parser.add_argument("--scene", default="Blocks")
    parser.add_argument(
        "--robot", choices=ROBOT_CHOICES, default=None,
        help=(
            "robot to collect; fixed-suite mode defaults to all three, "
            "weighted mode defaults to panda (Franka), "
            "single-task mode uses --robot-ratio when omitted"
        ),
    )
    parser.add_argument(
        "--robot-ratio", type=parse_robot_ratio,
        default=DEFAULT_ROBOT_RATIO, metavar="PANDA:XARM7:UR5E",
        help=(
            "integer episode ratio (default: 1:1:1); --episodes is the total "
            "episode count"
        ),
    )
    parser.add_argument("--task", default=BLOCK_TO_PLATE_TASK)
    parser.add_argument(
        "--episodes", type=int, default=15,
        help="total number of successful episodes across all selected robots",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help=(
            "weighted-mode dataset root, or single-task output directory; "
            "weighted default: datasets"
        ),
    )
    parser.add_argument(
        "--width", type=int, default=640,
        help="source render width before OpenPI resize-with-pad (default: 640)",
    )
    parser.add_argument(
        "--height", type=int, default=480,
        help="source render height before OpenPI resize-with-pad (default: 480)",
    )
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument(
        "--variant-index", type=int, default=None,
        help=(
            "single-task mode only: restrict collection to one zero-based "
            "scene variant (for example, Click Bell variant 0 is gray)"
        ),
    )
    parser.add_argument(
        "--placement-difficulty", type=float, default=0.0,
        help="Home-orientation tabletop reachability difficulty in [0, 1]",
    )
    parser.add_argument(
        "--reachability-map-dir", type=Path, default=None,
        help="directory containing <robot>_table_home_v1.npz",
    )
    parser.add_argument(
        "--max-attempts", type=int, default=None,
        help=(
            "maximum total attempts; default reserves 30%% retries "
            "(at least 10) beyond --episodes"
        ),
    )
    parser.add_argument(
        "--mode", choices=("overwrite", "append"), default="overwrite",
        help="overwrite replaces episodes but preserves instructions.json; append adds episodes",
    )
    parser.add_argument(
        "--bs", type=int, default=10,
        help="parallel episode processes (Windows spawn; benchmarked default: 10)",
    )
    environment = parser.add_mutually_exclusive_group()
    environment.add_argument(
        "--environment-randomization",
        dest="environment_randomization_probability",
        action="store_const", const=1.0,
        help="apply table/camera/lighting randomization to every randomized episode",
    )
    environment.add_argument(
        "--no-environment-randomization",
        dest="environment_randomization_probability",
        action="store_const", const=0.0,
        help="keep table/camera/lighting nominal in every episode",
    )
    environment.add_argument(
        "--environment-randomization-probability",
        dest="environment_randomization_probability",
        type=float,
        help="per-episode probability in [0, 1] for table/camera/lighting randomization",
    )
    parser.set_defaults(environment_randomization_probability=0.0)
    return parser.parse_args()


def _config(
    args: argparse.Namespace,
    *,
    robot_uid: str,
    scene: str,
    task: str,
    episode_count: int,
    output_dir: Path | None,
    variant_indices: tuple[int, ...] | None = None,
    mode: str | None = None,
) -> CollectionConfig:
    return CollectionConfig(
        robot_uid=robot_uid,
        scene=scene,
        task=task,
        batch_size=episode_count,
        output_dir=output_dir,
        width=args.width,
        height=args.height,
        maximum_frames=args.max_frames,
        maximum_attempts=args.max_attempts,
        mode=args.mode if mode is None else mode,
        workers=args.bs,
        environment_randomization_probability=(
            args.environment_randomization_probability
        ),
        placement_difficulty=args.placement_difficulty,
        reachability_map_dir=args.reachability_map_dir,
        variant_indices=variant_indices,
        fixed_training=args.fixed_training,
    )


def _weighted_job_progress(
    job: CuratedCollectionJob,
    *,
    restart: bool,
    fixed_training: bool = False,
) -> tuple[int, str]:
    """Return the remaining successes and collector mode for one job."""
    manifest_path = job.output_dir / "manifest.json"
    if restart or not manifest_path.exists():
        return job.episode_count, "overwrite"
    metadata_path = job.output_dir / "task_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        collection = metadata.get("collection", {})
        if collection.get("fixed_training", False) != fixed_training:
            raise ValueError(f"Collection profile does not match existing dataset: {job.output_dir}")
        revision = collection.get("fixed_training_profile_revision")
        if fixed_training and revision != fixed_training_profile_revision(job.task.runtime_task, robot_uid=job.robot_uid, scene=job.scene.runtime_scene):
            raise ValueError(
                f"Fixed training profile revision differs; use a new output directory: {job.output_dir}"
            )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    completed = int(payload.get(
        "episode_count", len(payload.get("episodes", ())),
    ))
    return max(0, job.episode_count - completed), "append"


def _run_weighted(args: argparse.Namespace) -> list[Path]:
    robots = ((args.robot,) if args.robot else
              ROBOT_CHOICES if args.fixed_training else (DEFAULT_TRAINING_ROBOT,))
    output_root = args.output or (Path("datasets/fixed_training") if args.fixed_training else Path("datasets"))
    jobs = tuple(job for robot_uid in robots for job in curated_collection_plan(
        args.copies, robot_uid=robot_uid, output_root=output_root,
        fixed_training=args.fixed_training,
    ))
    total_episodes = sum(job.episode_count for job in jobs)
    plan_name = "Fixed training plan" if args.fixed_training else "Weighted training plan"
    print(
        f"{plan_name}: {len(jobs)} tasks, "
        f"{args.copies} copies, {total_episodes} episodes, robots={','.join(robots)}"
    )
    for index, job in enumerate(jobs, start=1):
        weight = "" if args.fixed_training else f"weight={job.task.weight} "
        print(
            f"  [{index:02d}/{len(jobs)}] {weight}"
            f"episodes={job.episode_count}  {job.scene.scene_id} / {job.task.task_id}"
        )
    if args.dry_run:
        return []

    manifests: list[Path] = []
    for index, job in enumerate(jobs, start=1):
        episode_count, collection_mode = _weighted_job_progress(
            job, restart=args.restart, fixed_training=args.fixed_training,
        )
        manifest_path = job.output_dir / "manifest.json"
        if episode_count == 0:
            _prepare_curated_instructions(job)
            _write_collection_registration(job, args.copies)
            print(
                f"[{index}/{len(jobs)}] Already complete, skipping: "
                f"{job.scene.scene_id} / {job.task.task_id}"
            )
            manifests.append(manifest_path)
            continue
        print(
            f"[{index}/{len(jobs)}] Collecting {episode_count} "
            f"{job.robot_uid} episodes: {job.scene.scene_id} / {job.task.task_id}"
        )
        _prepare_curated_instructions(job)
        manifests.append(collect_batch(_config(
            args,
            robot_uid=job.robot_uid,
            scene=job.scene.runtime_scene,
            task=job.task.runtime_task,
            episode_count=episode_count,
            output_dir=job.output_dir,
            variant_indices=job.variant_indices,
            mode=collection_mode,
        ), **({"target_total": job.episode_count} if args.fixed_training else {})))
        _write_collection_registration(job, args.copies)
    return manifests


def _run_single_task(args: argparse.Namespace) -> list[Path]:
    plan = collection_plan(args.episodes, args.robot_ratio, args.robot)
    fixed_task_directory = None
    if args.fixed_training:
        fixed_task_directory = next((
            Path(scene.scene_id) / task.task_id
            for scene, task in fixed_training_tasks()
            if (args.scene, args.task) == (scene.runtime_scene, task.runtime_task)
        ), None)
        if fixed_task_directory is None:
            raise ValueError("Task is outside the fixed sixteen-task suite")
    unsupported = [
        robot_uid for robot_uid, _ in plan
        if robot_uid != DEFAULT_TRAINING_ROBOT
        and not args.fixed_training and not _non_franka_task_allowed(args.scene, args.task)
    ]
    if unsupported:
        raise ValueError(
            "xArm7 and UR5e dataset collection is restricted to the 11 "
            "registered geometry training tasks; unsupported single-task "
            f"request: scene={args.scene!r}, task={args.task!r}, "
            f"robots={unsupported}",
        )
    manifests: list[Path] = []
    for index, (robot_uid, episode_count) in enumerate(plan, start=1):
        output = args.output
        if output is not None and args.robot is None:
            task_directory = (
                "blocks_cube_to_plate"
                if args.task == CUBE_TO_PLATE_TASK
                else "blocks_blue_block_to_plate"
            )
            output = output / robot_uid / (fixed_task_directory or task_directory)
        print(
            f"[{index}/{len(plan)}] Collecting {episode_count} "
            f"{robot_uid} episodes"
        )
        if not args.dry_run:
            manifests.append(collect_batch(_config(
                args,
                robot_uid=robot_uid,
                scene=args.scene,
                task=args.task,
                episode_count=episode_count,
                output_dir=output,
                variant_indices=(
                    None
                    if args.variant_index is None
                    else (args.variant_index,)
                ),
            )))
    return manifests


def main() -> None:
    args = parse_args()
    if args.fixed_training and (args.environment_randomization_probability or args.placement_difficulty
                                or args.variant_index is not None):
        raise ValueError("--fixed-training requires a nominal environment and fixed object variants")
    if args.variant_index is not None:
        if not args.single_task:
            raise ValueError("--variant-index requires --single-task")
        if args.variant_index < 0:
            raise ValueError("--variant-index must be non-negative")
    manifests = (
        _run_single_task(args) if args.single_task else _run_weighted(args)
    )
    if args.dry_run:
        return
    print("Datasets complete:")
    for manifest in manifests:
        print(f"  {manifest}")


if __name__ == "__main__":
    main()
