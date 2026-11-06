"""Resume fully randomized, tolerance-off Franka training-data collection."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
from datetime import datetime, timezone

os.environ.setdefault("MUJOCO_GL", "egl")
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

from collect_dataset import curated_collection_plan, _prepare_curated_instructions
from tasktol.data.collector import CollectionConfig, collect_batch, _atomic_write_json, _progress_bar
from tasktol.data.instructions import validate_instructions

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "datasets/franka_100_nominal"


def source_hashes():
    paths = [Path(__file__).resolve(), ROOT / "collect_dataset.py", ROOT / "pyproject.toml", ROOT / "uv.lock",
             ROOT / "scene.xml", *sorted((ROOT / "tasktol").rglob("*.py")),
             *sorted((ROOT / "assets/objects/pot_lids").glob("*.xml")),
             *sorted((ROOT / "assets/objects/pot_lids").glob("*.obj")),
             *sorted((ROOT / "assets/objects/round_handle_pot").glob("*.xml"))]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def collection_jobs(output, target, task_ids=None):
    jobs = [replace(job, episode_count=target) for job in
            curated_collection_plan(1, robot_uid="panda", output_root=output)]
    if task_ids:
        unknown = set(task_ids)-{j.task.task_id for j in jobs}
        if unknown:
            raise ValueError(f"Unknown training tasks: {sorted(unknown)}")
        jobs = [j for j in jobs if j.task.task_id in task_ids]
    return jobs


def read_counts(job):
    manifest = job.output_dir / "manifest.json"
    failures = job.output_dir / "failed_episodes/manifest.json"
    successes = len(json.loads(manifest.read_text())["episodes"]) if manifest.exists() else 0
    failed = len(json.loads(failures.read_text())["failures"]) if failures.exists() else 0
    return successes, failed


def validate_collection_plan(path, configuration, *, accept_source_update=False):
    """Require explicit, recorded consent to resume after a code-only fix."""
    previous = json.loads(path.read_text())
    if previous == configuration:
        return
    settings = lambda plan: {k: v for k, v in plan.items() if k != "code_sha256"}
    if settings(previous) != settings(configuration):
        raise ValueError("Dataset configuration changed; use the original settings or a new output directory")
    if not accept_source_update:
        raise ValueError("Dataset source changed; review the changes and use --accept-source-update "
                         "to record a code-only update and resume existing episodes")
    history_path = path.with_name("source_update_history.json")
    history = json.loads(history_path.read_text()) if history_path.exists() else {"updates": []}
    history["updates"].append(dict(utc=datetime.now(timezone.utc).isoformat(),
        previous_plan=previous, new_code_sha256=configuration["code_sha256"]))
    _atomic_write_json(history_path, history)
    _atomic_write_json(path, configuration)
    print(f"Recorded source-only update: {history_path}. Existing episodes are preserved.", flush=True)


def run(args):
    if args.episodes_per_task <= 0 or args.workers <= 0 or args.max_attempts_per_task < args.episodes_per_task:
        raise ValueError("Require positive target/workers and an attempt limit >= target")
    output = args.output.resolve()
    jobs = collection_jobs(output, args.episodes_per_task, args.task)
    # Fail fast on every registered task's language, before starting a long
    # collection or modifying the dataset's saved configuration.
    for job in jobs:
        validate_instructions(job.task.task_id, job.task.instructions)
    print(f"Dataset: {output}\n{len(jobs)} tasks × {args.episodes_per_task} successful episodes; "
          f"workers={args.workers}; full DR; no tolerance; sequential seeds starting at 0", flush=True)
    if args.dry_run:
        for job in jobs:
            print(f"  {job.task.task_id}: {args.episodes_per_task} episodes → {job.output_dir}")
        return 0
    output.mkdir(parents=True, exist_ok=True)
    # One parent owns all manifests. A kernel lock is automatically released
    # after interruption, and never requires deleting a stale lock file.
    import fcntl
    with (output / ".collection.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another collector already owns this dataset") from error
        configuration = dict(dataset_name=output.name, robot="panda", tolerance="off",
            environment_randomization_probability=1., episodes_per_task=args.episodes_per_task,
            sequential_seed_start=0, seed_policy="lowest unattempted integer; failed attempts archived; interrupted attempts retried",
            width=args.width, height=args.height, max_frames=args.max_frames,
            tasks=[dict(scene=j.scene.scene_id, task=j.task.task_id,
                relative_path=str(j.output_dir.relative_to(output))) for j in jobs],
            code_sha256=source_hashes())
        path = output / "collection_plan.json"
        if path.exists():
            validate_collection_plan(path, configuration,
                accept_source_update=getattr(args, "accept_source_update", False))
        else:
            if any((j.output_dir / "manifest.json").exists() for j in jobs):
                raise ValueError("Existing episodes have no collection_plan.json; refusing to mix datasets")
            _atomic_write_json(path, configuration)
        started = time.monotonic()
        counts = {j.task.task_id: read_counts(j) for j in jobs}
        total = len(jobs)*args.episodes_per_task
        errors = []

        def update(task_id, event=None):
            if event is not None:
                counts[task_id] = (event["episode_count"], event["failed_attempts"])
            done = sum(min(n, args.episodes_per_task) for n, _ in counts.values())
            failed = sum(n for _, n in counts.values())
            task_done = sum(n >= args.episodes_per_task for n, _ in counts.values())
            n, f = counts[task_id]
            print(f"\rAll {_progress_bar(done, total)} Tasks {task_done}/{len(jobs)} "
                  f"| {task_id}: {n}/{args.episodes_per_task} | failed={failed} "
                  f"| elapsed={(time.monotonic()-started)/60:.1f}m          ",
                  end="", file=sys.stderr, flush=True)
            _atomic_write_json(output / "progress.json", dict(
                complete=done == total, target_episodes=total, successful_episodes=done,
                failed_attempts=failed, completed_tasks=task_done, total_tasks=len(jobs),
                current_task=task_id, workers=args.workers, errors=list(errors),
                tasks={k: dict(successful=v[0], failed=v[1], target=args.episodes_per_task)
                       for k, v in counts.items()}))

        for job in jobs:
            _prepare_curated_instructions(job)
            config = CollectionConfig(robot_uid="panda", scene=job.scene.runtime_scene,
                task=job.task.runtime_task, output_dir=job.output_dir,
                batch_size=args.episodes_per_task, mode="append", workers=args.workers,
                maximum_attempts=args.max_attempts_per_task, maximum_frames=args.max_frames,
                width=args.width, height=args.height, environment_randomization_probability=1.,
                variant_indices=job.variant_indices, sequential_seed_start=0)
            update(job.task.task_id)
            try:
                collect_batch(config, target_total=args.episodes_per_task,
                    progress_callback=lambda event, task_id=job.task.task_id: update(task_id, event))
            except KeyboardInterrupt:
                print("\nInterrupted. Completed episodes and failures are saved; rerun the same command to resume.", file=sys.stderr)
                return 130
            except Exception as error:
                errors.append(dict(task=job.task.task_id, error=str(error)))
                counts[job.task.task_id] = read_counts(job)
                print(f"\nTask incomplete: {job.task.task_id}: {error}", file=sys.stderr, flush=True)
                update(job.task.task_id)
        print(file=sys.stderr, flush=True)
        print(f"Progress: {output / 'progress.json'}", flush=True)
        return 2 if errors else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--episodes-per-task", type=int, default=50)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-attempts-per-task", type=int, default=10000,
                        help="Safety limit per task per invocation; exhausted tasks remain resumable")
    parser.add_argument("--max-frames", type=int, default=10000)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--task", action="append", help="Optional training task ID for a small validation dataset")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--accept-source-update", action="store_true",
                        help="Record a reviewed code-only update and resume without changing dataset settings")
    args = parser.parse_args()
    # A normal stop request follows the same cleanup/recovery path as Ctrl+C.
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        code = run(args)
    except (ValueError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
