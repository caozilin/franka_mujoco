"""Collect every fixed-training Panda seed with searched tolerance and solver FK actions."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import multiprocessing
from pathlib import Path
import tempfile

import numpy as np

from collect_dataset import curated_collection_plan
from generate_fixed_training_pairs import _collect, _job, _write_task_dataset, measurements, read
from tasktol.data.collector import _atomic_write_json, _initialize_collection_worker
from tasktol.data.tolerance_labels import trajectory_sha256


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _search_candidates(job):
    """Prefer the selected label, then feasible nonzero search alternatives."""
    label = read(job.annotation)
    selected_trials = label["source"]["selected_trials"]
    for trial in selected_trials:
        if _sha256(Path(trial["path"])) != trial["sha256"]:
            raise ValueError(f"Changed source search trial {trial['path']}")
    if np.any(job.caps):
        yield "annotation", job.caps, selected_trials

    for index, trial in enumerate(selected_trials):
        alternative_trials = []
        for path in Path(trial["path"]).parent.parent.glob("*/trial.json"):
            record = read(path)
            row = record["row"]
            if not row["success"] or not any(record["point"]) or str(path) == trial["path"]:
                continue
            limits = np.radians([row["actual_pre_caps_deg"], row["actual_post_caps_deg"]]).tolist()
            alternative_trials.append((row["velocity_rad_s"], path, limits))
        for _, path, limits in sorted(alternative_trials):
            caps = list(job.caps)
            caps[index] = limits
            sources = selected_trials.copy()
            sources[index] = dict(path=str(path), sha256=_sha256(path))
            yield "feasible_search_candidate", tuple(caps), sources


def _materialize(job, task_dir):
    destination = task_dir / job.nominal.name
    label_digest = _sha256(job.annotation)
    if destination.exists():
        pair = read(destination / "pair.json")
        if (pair["nominal_sha256"] != job.nominal_sha256 or pair["label_sha256"] != label_digest
                or pair["paired_sha256"] != trajectory_sha256(destination)
                or pair["video_sha256"] != {name: _sha256(destination / name) for name in pair["video_sha256"]}):
            raise ValueError(f"Existing episode provenance changed at {destination}")
        return pair

    attempts = []
    for mode, caps, trials in _search_candidates(job):
        attempt = replace(job, config=replace(job.config, subtask_rotation_tolerance_rad=caps,
                                              solver_fk_actions=True), caps=caps)
        with tempfile.TemporaryDirectory(prefix="fk-", dir=task_dir) as temporary:
            row, path, record = _collect(attempt, Path(temporary), 1.0, video=True)
            attempts.append(dict(source=mode, trials=trials, termination_reason=row["termination_reason"]))
            if not row["success"]:
                continue
            mask, magnitude, _ = measurements(record)
            pair = dict(seed=job.seed, episode_index=job.episode_index, nominal=str(job.nominal),
                        nominal_sha256=job.nominal_sha256, annotation=str(job.annotation), label_sha256=label_digest,
                        path=destination.name, paired_sha256=trajectory_sha256(path), nominal_fallback=False,
                        video_sha256={name: _sha256(path / name) for name in ("main_rgb.mp4", "wrist_rgb.mp4")},
                        applied_caps_rad=caps, cap_source=mode, selected_trials=trials, attempts=attempts,
                        key_release_direction_mask=mask, key_release_magnitude_deg=magnitude,
                        frames=row["frames"])
            _atomic_write_json(path / "pair.json", pair)
            path.rename(destination)
            return pair
    raise RuntimeError(f"No existing nonzero tolerance solution succeeded physically for {job.nominal}: {attempts}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nominal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--task", help="Run a single curated task for validation")
    args = parser.parse_args()
    nominal, output = args.nominal.resolve(), args.output.resolve()
    if output == nominal or output.is_relative_to(nominal) or args.workers < 1:
        parser.error("Choose a new output outside the nominal dataset and at least one worker")
    registrations = curated_collection_plan(50, robot_uid="panda", output_root=nominal, fixed_training=True)
    if args.task:
        registrations = [entry for entry in registrations if entry.task.task_id == args.task]
        if not registrations:
            parser.error(f"Unknown curated task {args.task}")
    summary = dict(robot="panda", nominal=str(nominal), episodes_per_task=50,
                   action_source="cartesian_delta_from_solver_joint_target_fk", tasks=[])
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_initialize_collection_worker) as pool:
        for entry in registrations:
            rows = read(entry.output_dir / "manifest.json")["episodes"]
            if len(rows) != 50 or any(not row["success"] for row in rows) or len({row["seed"] for row in rows}) != 50:
                raise ValueError(f"Expected 50 distinct successful seeds at {entry.output_dir}")
            task_dir = output / entry.output_dir.relative_to(nominal)
            task_dir.mkdir(parents=True, exist_ok=True)
            jobs = [_job(entry, row, task_dir) for row in rows]
            print(f"{entry.task.task_id}: replaying 50 seeds", flush=True)
            pairs = list(pool.map(_materialize, jobs, [task_dir] * len(jobs)))
            _atomic_write_json(task_dir / "pairs.json", dict(task_id=entry.task.task_id, pairs=pairs))
            _write_task_dataset(entry.output_dir, task_dir, pairs, solver_fk_actions=True)
            summary["tasks"].append(dict(task_id=entry.task.task_id, directory=str(task_dir.relative_to(output)),
                                         episodes=len(pairs), frames=sum(pair["frames"] for pair in pairs),
                                         alternate_caps=sum(pair["cap_source"] != "annotation" for pair in pairs)))
            _atomic_write_json(output / ("collection_summary.json" if not args.task else "validation_summary.json"),
                               summary)
            print(f"{entry.task.task_id}: completed 50 seeds", flush=True)


if __name__ == "__main__":
    main()
