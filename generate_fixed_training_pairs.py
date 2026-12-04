"""Replay labeled fixed-training seeds and retain ten physical pairs per task."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from collect_dataset import curated_collection_plan
from tasktol.data.collector import (
    CollectionConfig,
    _atomic_write_json,
    _collect_episode,
    _initialize_collection_worker,
)
from tasktol.data.tolerance_labels import load_rotation_tolerance, trajectory_sha256, write_tolerance_labels
from tasktol.geometry import fixed_xyz_rotation_matrix, rotation_vector
from tasktol.simulation.robots import ROBOT_CHOICES


PAIR_COUNT = 10
RELEASE_SCALES = (1.0, 0.5, 0.25, 0.125)
DIRECTIONS = tuple(f"{stage}:{axis}{sign}" for stage in ("pregrasp", "postgrasp")
                   for axis in "xyz" for sign in "-+")
RELEASE_DETECTION_DEG = 0.05


@dataclass(frozen=True)
class PairJob:
    config: CollectionConfig
    nominal: Path
    nominal_sha256: str
    episode_index: int
    seed: int
    instruction_index: int
    instruction: str
    annotation: Path
    caps: tuple
    probe_path: Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def measurements(payload):
    execution = payload["episode"].get("tolerance_execution", {})
    caps = np.asarray(execution.get("subtask_rotation_tolerance_rad", []))
    events = execution.get("key_releases", [])
    mask = 0
    magnitude = 0.0
    for event in events:
        stage = ("pregrasp", "postgrasp").index(event["stage"])
        actual = np.asarray(event["actual_deg"])
        accepted = np.asarray(event["accepted_deg"])
        used = np.zeros(3)
        for axis, (observed, commanded) in enumerate(zip(actual, accepted, strict=True)):
            direction = int(observed > 0)
            if (observed * commanded > 0 and min(abs(observed), abs(commanded)) >= RELEASE_DETECTION_DEG
                    and caps[event["subtask_index"], stage, 2 * axis + direction] > 0):
                mask |= 1 << (6 * stage + 2 * axis + direction)
                used[axis] = observed
        angle = rotation_vector(fixed_xyz_rotation_matrix(np.radians(used)))
        magnitude += float(np.degrees(np.linalg.norm(angle)))
    return mask, magnitude, events


def select_pairs(probes, count=PAIR_COUNT):
    """Maximize signed directional coverage, then total measured release."""
    if count < 1 or len(probes) < count or len({probe["seed"] for probe in probes}) != len(probes):
        raise ValueError("Pair selection requires enough distinct nominal seed candidates")
    # For each exact mask retain the largest magnitude and prefer physical replays on ties.
    states = [{0: (0.0, 0, ())}, *({} for _ in range(count))]
    for probe in sorted(probes, key=lambda row: row["seed"]):
        for size in range(count, 0, -1):
            for mask, (score, replay_count, seeds) in states[size - 1].items():
                covered = mask | probe["direction_mask"]
                candidate = (score + probe["magnitude_deg"], replay_count + int(probe["execution_scale"] > 0),
                             (*seeds, probe["seed"]))
                previous = states[size].get(covered)
                if previous is None or (-candidate[0], -candidate[1], candidate[2]) < (-previous[0], -previous[1], previous[2]):
                    states[size][covered] = candidate
    _, (_, _, seeds) = min(states[count].items(),
                           key=lambda row: (-row[0].bit_count(), -row[1][0], -row[1][1], row[1][2]))
    return seeds


def _collect(job, destination, scale, *, video):
    scaled = (np.asarray(job.caps) * scale).tolist()
    config = replace(job.config, output_dir=destination, subtask_rotation_tolerance_rad=scaled)
    row = _collect_episode(config, job.episode_index, job.seed, job.instruction_index,
                           job.instruction, render_videos=video)
    episode = destination / row["path"]
    record = read(episode / "trajectory.json")
    original = read(job.nominal / "trajectory.json")["episode"]
    actual = record["episode"]
    if any(actual[field] != original[field] for field in ("seed", "robot_uid", "task_id", "scene")):
        raise ValueError("Released replay switched source episode identity")
    for field in ("seed_routing", "object_layout", "fixed_training_profile_revision"):
        if actual["domain_randomization"][field] != original["domain_randomization"][field]:
            raise ValueError(f"Released replay differs from nominal {field}")
    return row, episode, record


def _probe(job):
    if job.probe_path.exists():
        saved = read(job.probe_path)
        if saved["nominal_sha256"] != job.nominal_sha256 or saved["caps_rad"] != np.asarray(job.caps).tolist():
            raise ValueError(f"Probe input changed at {job.probe_path}")
        return saved
    report = dict(seed=job.seed, nominal_sha256=job.nominal_sha256, caps_rad=np.asarray(job.caps).tolist(),
                  execution_scale=0.0, direction_mask=0, magnitude_deg=0.0, key_releases=[], attempts=[])
    if np.any(job.caps):
        for scale in RELEASE_SCALES:
            with tempfile.TemporaryDirectory(prefix="probe-", dir=job.probe_path.parent) as temporary:
                row, _, record = _collect(job, Path(temporary), scale, video=False)
                report["attempts"].append(dict(scale=scale, reason=row["termination_reason"], success=row["success"]))
                if row["success"]:
                    mask, magnitude, events = measurements(record)
                    report.update(execution_scale=scale, direction_mask=mask, magnitude_deg=magnitude,
                                  key_releases=events)
                    break
    _atomic_write_json(job.probe_path, report)
    return report


def _materialize(job, probe, task_dir):
    destination = task_dir / job.nominal.name
    row_path = destination / "pair.json"
    if row_path.exists():
        pair = read(row_path)
        if (pair["nominal_sha256"] != job.nominal_sha256 or pair["probe"] != probe
                or pair["paired_sha256"] != trajectory_sha256(destination)):
            raise ValueError(f"Existing pair differs from the selected replay at {destination}")
        load_rotation_tolerance(destination)
        return pair
    scale = probe["execution_scale"]
    with tempfile.TemporaryDirectory(prefix="pair-", dir=task_dir) as temporary:
        staging = Path(temporary)
        if scale:
            row, episode_path, record = _collect(job, staging, scale, video=True)
            mask, magnitude, _ = measurements(record)
            if not row["success"] or mask != probe["direction_mask"] or abs(magnitude - probe["magnitude_deg"]) > 1e-6:
                raise ValueError(f"Recorded replay differs from physical probe for seed {job.seed}")
        else:
            episode_path = staging / job.nominal.name
            episode_path.mkdir()
            for name in ("trajectory.json", "main_rgb.mp4", "wrist_rgb.mp4"):
                source = job.nominal / name
                try:
                    os.link(source, episode_path / name)
                except OSError:
                    shutil.copy2(source, episode_path / name)
            record = read(episode_path / "trajectory.json")

        paired_digest = trajectory_sha256(episode_path)
        labels = np.asarray(job.caps) * scale
        indices = sorted({frame["subtask_index"] for frame in record["trajectory"]})
        subtasks = [dict(subtask_index=index, pregrasp=labels[min(index, len(labels) - 1), 0].tolist(),
                         postgrasp=labels[min(index, len(labels) - 1), 1].tolist()) for index in indices]
        write_tolerance_labels(episode_path, subtasks, expected_trajectory_sha256=paired_digest,
                               source=dict(method="fixed-training paired applied bounds",
                                           nominal_sha256=job.nominal_sha256, scale=scale))
        pair = dict(seed=job.seed, episode_index=job.episode_index, nominal=str(job.nominal),
                    nominal_sha256=job.nominal_sha256, annotation=str(job.annotation),
                    path=destination.name, paired_sha256=paired_digest,
                    nominal_fallback=scale == 0.0, probe=probe)
        _atomic_write_json(episode_path / "pair.json", pair)
        episode_path.rename(destination)
    return pair


def _job(registration, row, probes_dir):
    episode = registration.output_dir / row["path"]
    digest = trajectory_sha256(episode)
    load_rotation_tolerance(episode)
    label = episode / "tolerance_labels.json"
    annotation = read(label)
    aliases = annotation["source"]["observed_to_semantic_subtask"]
    caps = {}
    for subtask in annotation["subtasks"]:
        index = aliases[str(subtask["subtask_index"])]
        limits = subtask["pregrasp"], subtask["postgrasp"]
        if index in caps and caps[index] != limits:
            raise ValueError(f"Conflicting caps for the same subtask in {label}")
        caps[index] = limits
    config = CollectionConfig(robot_uid=registration.robot_uid, scene=registration.scene.runtime_scene,
                              task=registration.task.runtime_task, fixed_training=True)
    return PairJob(config, episode, digest, row["episode_index"], row["seed"], row["instruction_index"],
                   row["instruction"], label, tuple(caps[index] for index in range(len(caps))),
                   probes_dir / f"seed_{row['seed']}.json")


def _directions(mask):
    return [direction for index, direction in enumerate(DIRECTIONS) if mask & (1 << index)]


def _write_task_dataset(source_dir, task_dir, pairs, *, solver_fk_actions=False):
    source_metadata = read(source_dir / "task_metadata.json")
    instructions = source_metadata["instruction_file"]
    _atomic_write_json(task_dir / instructions, read(source_dir / instructions))
    source_metadata["controller"]["method"] = "IPOPT with pair-specific stage rotation bounds"
    source_metadata["collection"]["random_seed_type"] = "selected successful nominal seed"
    source_metadata["pair_metadata_file"] = "pairs.json"
    if solver_fk_actions:
        source_metadata["action_format"]["source"] = "cartesian_delta_from_solver_joint_target_fk"
        source_metadata["collection"]["frame_filter"] = "disabled; one row per control interval"
    _atomic_write_json(task_dir / "task_metadata.json", source_metadata)
    episodes = []
    for pair in sorted(pairs, key=lambda item: item["episode_index"]):
        episode = read(task_dir / pair["path"] / "trajectory.json")["episode"]
        released = not pair["nominal_fallback"]
        row = dict(
            episode_index=pair["episode_index"], seed=pair["seed"], path=pair["path"],
            frames=episode["frame_count"], instruction=episode["instruction"],
            instruction_index=episode["instruction_index"], success=episode["result"]["success"],
            termination_reason=episode["result"]["termination_reason"],
            trajectory_type="tolerance" if released else "nominal", trajectory_is_tolerance=released,
            action_is_nominal=not solver_fk_actions, nominal_sha256=pair["nominal_sha256"],
        )
        if solver_fk_actions:
            row["execution_variant"] = episode["execution_variant"]
        episodes.append(row)
    _atomic_write_json(task_dir / "manifest.json", dict(
        schema_version=source_metadata["schema_version"], task_metadata_file="task_metadata.json",
        instruction_file=instructions, episode_count=len(episodes), episodes=episodes,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nominal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot", choices=ROBOT_CHOICES, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    nominal, output = args.nominal.resolve(), args.output.resolve()
    if output == nominal or args.workers < 1:
        parser.error("Choose a distinct pair output and at least one worker")
    registrations = curated_collection_plan(50, robot_uid=args.robot, output_root=nominal, fixed_training=True)
    summary = dict(robot=args.robot, nominal=str(nominal), pairs_per_task=PAIR_COUNT,
                   coverage_threshold_deg=RELEASE_DETECTION_DEG, tasks=[])
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_initialize_collection_worker) as pool:
        for registration in registrations:
            rows = read(registration.output_dir / "manifest.json")["episodes"]
            if len(rows) != 50 or len({row["seed"] for row in rows}) != 50:
                raise ValueError(f"Expected 50 successful nominal seeds for {registration.task.task_id}")
            task_dir = output / registration.output_dir.relative_to(nominal)
            probes_dir = task_dir / "probes"
            probes_dir.mkdir(parents=True, exist_ok=True)
            jobs = [_job(registration, row, probes_dir) for row in rows]
            print(f"{registration.task.task_id}: probing {len(jobs)} seeds", flush=True)
            probes = list(pool.map(_probe, jobs))
            selected = set(select_pairs(probes))
            futures = [pool.submit(_materialize, job, probe, task_dir)
                       for job, probe in zip(jobs, probes, strict=True) if job.seed in selected]
            pairs = [future.result() for future in futures]
            covered_mask = 0
            for pair in pairs:
                covered_mask |= pair["probe"]["direction_mask"]
            available_mask = 0
            for probe in probes:
                available_mask |= probe["direction_mask"]
            allowed = np.any([np.any(np.asarray(job.caps) > 0, axis=0) for job in jobs], axis=0).ravel()
            allowed_mask = sum(1 << index for index, enabled in enumerate(allowed) if enabled)
            report = dict(task_id=registration.task.task_id, pairs=pairs,
                          directory=str(task_dir.relative_to(output)),
                          annotated_directions=_directions(allowed_mask),
                          observed_directions=_directions(available_mask),
                          covered_directions=_directions(covered_mask),
                          unobserved_directions=_directions(allowed_mask & ~available_mask),
                          fallback_count=sum(pair["nominal_fallback"] for pair in pairs))
            _atomic_write_json(task_dir / "pairs.json", report)
            _write_task_dataset(registration.output_dir, task_dir, pairs)
            summary["tasks"].append(report)
            _atomic_write_json(output / "pairing_manifest.json", summary)
            print(f"{registration.task.task_id}: wrote {len(pairs)} pairs", flush=True)


if __name__ == "__main__":
    main()
