"""Build a new 16x50+10 Panda dataset using signed phase-end FPS selection."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PANDA_RECORDED_PLACEMENT_OBSERVATION_TICKS", "10")
os.environ["TASKTOL_NOMINAL_CANDIDATE_WORKERS"] = "1"

from collect_dataset import curated_collection_plan
from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    prepare_dataset_nominal_trial,
    run_counterfactual_trial,
)
from tasktol.data.collector import _atomic_write_json, _initialize_collection_worker
from tasktol.data.tolerance_labels import (
    load_rotation_tolerance,
    tolerance_label_metadata,
    write_tolerance_labels,
)
from tasktol.tolerance.phase_end_fps import (
    DEFAULT_MIN_COMPONENT_DEG,
    order_phase_end_fps,
    phase_end_release_vector,
)


ROOT = Path(__file__).resolve().parent
SOURCE_DATASET = ROOT / "datasets/panda_16x50_nominal_20261211"
SOURCE_NOMINAL = SOURCE_DATASET / "nominal"
OUTPUT_DATASET = ROOT / "datasets/panda_16x50_mix20_phase_end_fps_20261211"
OUTPUT_NOMINAL = OUTPUT_DATASET / "nominal"
OUTPUT_TOLERANCE = OUTPUT_DATASET / "tolerance"
WORK = ROOT / "analysis_results/panda_phase_end_fps_20261211"
VECTOR_ROOT = WORK / "phase_end_vectors"
FPS_POLICY = "origin_anchored_signed_phase_end_euclidean_fps_v1"
TOLERANCE_COUNT = 10
FINISH_DIR = ROOT / "analysis_results/panda_1211_mix20_regeneration"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_dataset_manifest_path() -> Path:
    for snapshot in (WORK / "source_dataset_manifest.json",
                     OUTPUT_DATASET / "source_dataset_manifest.json"):
        if snapshot.is_file():
            return snapshot
    return SOURCE_DATASET / "dataset_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def close_tree(left, right, *, atol=1e-8):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            close_tree(left[key], right[key], atol=atol) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            close_tree(a, b, atol=atol) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=atol)
    return left == right


def registrations(nominal_root: Path):
    return curated_collection_plan(
        50, robot_uid="panda", output_root=nominal_root, fixed_training=True,
    )


def vector_jobs():
    jobs = []
    for entry in registrations(SOURCE_NOMINAL):
        manifest = read(entry.output_dir / "manifest.json")
        rows = manifest.get("episodes", [])
        if len(rows) != 50 or len({row["seed"] for row in rows}) != 50:
            raise ValueError(f"Expected 50 distinct nominal seeds for {entry.task.task_id}")
        for row in rows:
            nominal = entry.output_dir / row["path"]
            label_path = nominal / "tolerance_labels.json"
            label = read(label_path)
            selected = label.get("source", {}).get("selected_trials", [])
            if len(selected) != 1 or len(label.get("subtasks", [])) != 1:
                raise ValueError(
                    f"The fixed 16-task source expects one selected trial per episode: {label_path}"
                )
            trajectory_path = nominal / "trajectory.json"
            if label.get("trajectory_sha256") != sha256(trajectory_path):
                raise ValueError(f"Nominal trajectory changed since annotation: {nominal}")
            trial = selected[0]
            trial_path = Path(trial["path"])
            if sha256(trial_path) != trial["sha256"]:
                raise ValueError(f"Selected CBO trial changed: {trial_path}")
            output_path = VECTOR_ROOT / entry.task.task_id / f"seed_{row['seed']}.json"
            jobs.append(dict(
                task=entry.task.task_id,
                seed=row["seed"],
                nominal=str(nominal),
                trajectory_sha256=sha256(trajectory_path),
                label_path=str(label_path),
                label_sha256=sha256(label_path),
                trial_path=str(trial_path),
                trial_sha256=trial["sha256"],
                expected_subtask_indices=[item["subtask_index"] for item in label["subtasks"]],
                output_path=str(output_path),
            ))
    if len(jobs) != 800:
        raise ValueError(f"Expected 800 nominal episodes, found {len(jobs)}")
    return jobs


def replay_phase_end_vector(job):
    output_path = Path(job["output_path"])
    if output_path.is_file():
        saved = read(output_path)
        for key in ("task", "seed", "trajectory_sha256", "label_sha256", "trial_sha256"):
            if saved.get(key) != job[key]:
                raise ValueError(f"Cached phase-end record has changed provenance: {output_path}")
        phase_end_release_vector(saved["evaluation"], job["expected_subtask_indices"])
        return dict(task=job["task"], seed=job["seed"], status="cached")

    nominal = Path(job["nominal"])
    trajectory_path = nominal / "trajectory.json"
    label_path = Path(job["label_path"])
    trial_path = Path(job["trial_path"])
    if sha256(trajectory_path) != job["trajectory_sha256"] or sha256(label_path) != job["label_sha256"]:
        raise ValueError(f"Source episode changed before replay: {nominal}")
    if sha256(trial_path) != job["trial_sha256"]:
        raise ValueError(f"Selected CBO trial changed before replay: {trial_path}")

    document = read(trajectory_path)
    trial = read(trial_path)
    spec_data = trial["result"]["spec"]
    spec = CounterfactualTrialSpec(**spec_data)
    if (spec.seed != job["seed"] or spec.execution_mode != "kinematic"
            or spec.kinematic_sampling_stride != 1 or spec.controller_mode != "sqp_release"):
        raise ValueError(f"Selected boundary does not match the fixed kinematic replay: {trial_path}")
    point = trial["point"]
    if (len(point) != 12
            or not close_tree(point[:6], trial["row"]["actual_pre_caps_deg"])
            or not close_tree(point[6:], trial["row"]["actual_post_caps_deg"])):
        raise ValueError(f"Selected point differs from its annotated boundary: {trial_path}")

    frames = tuple(document["trajectory"])
    prepared = prepare_dataset_nominal_trial(spec, frames, fixed_training=True)
    result = run_counterfactual_trial(
        spec, prepared_nominal=prepared, dataset_nominal_frames=frames,
    ).as_dict()
    evaluation = result["evaluation"]
    old_result = trial["result"]
    old_evaluation = old_result["evaluation"]
    if (not result["success"] or not evaluation["trajectory_complete"]
            or result["success"] != old_result["success"]):
        raise RuntimeError(f"Selected boundary replay did not complete: {job['task']} seed {job['seed']}")
    source_extrema_match = close_tree(
        old_evaluation["sqp_subtask_stage_release_extrema_deg"],
        evaluation["sqp_subtask_stage_release_extrema_deg"],
    )
    vector = phase_end_release_vector(evaluation, job["expected_subtask_indices"])
    record = dict(
        task=job["task"],
        seed=job["seed"],
        nominal=str(nominal),
        trajectory_sha256=job["trajectory_sha256"],
        label_path=str(label_path),
        label_sha256=job["label_sha256"],
        trial_path=str(trial_path),
        trial_sha256=job["trial_sha256"],
        selected_point=point,
        expected_subtask_indices=job["expected_subtask_indices"],
        vector_deg=list(vector),
        source_release_extrema_match=source_extrema_match,
        source_release_extrema_deg=old_evaluation["sqp_subtask_stage_release_extrema_deg"],
        evaluation={
            "sqp_subtask_stage_final_release_deg": evaluation[
                "sqp_subtask_stage_final_release_deg"
            ],
            "sqp_subtask_stage_release_sample_counts": evaluation[
                "sqp_subtask_stage_release_sample_counts"
            ],
            "sqp_subtask_stage_release_extrema_deg": evaluation[
                "sqp_subtask_stage_release_extrema_deg"
            ],
            "trajectory_complete": evaluation["trajectory_complete"],
        },
        success=result["success"],
    )
    _atomic_write_json(output_path, record)
    return dict(task=job["task"], seed=job["seed"], status="replayed")


def backfill_vectors(workers: int):
    jobs = vector_jobs()
    WORK.mkdir(parents=True, exist_ok=True)
    errors = []
    completed = 0
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_collection_worker,
    ) as pool:
        futures = {pool.submit(replay_phase_end_vector, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                future.result()
            except Exception as error:
                errors.append(dict(task=job["task"], seed=job["seed"], error=str(error)))
            completed += 1
            if completed % 10 == 0 or completed == len(jobs):
                _atomic_write_json(WORK / "vector_progress.json", dict(
                    complete=completed,
                    target=len(jobs),
                    failures=len(errors),
                    errors=errors,
                ))
                print(json.dumps(dict(
                    phase="phase_end_vectors", completed=completed, target=len(jobs),
                    failures=len(errors),
                )), flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} phase-end replays failed; see {WORK / 'vector_progress.json'}")


def build_selection():
    task_records = {}
    for entry in registrations(SOURCE_NOMINAL):
        manifest = read(entry.output_dir / "manifest.json")
        vectors = {}
        rejected = []
        record_hashes = {}
        for row in manifest["episodes"]:
            seed = row["seed"]
            record_path = VECTOR_ROOT / entry.task.task_id / f"seed_{seed}.json"
            record = read(record_path)
            if record.get("task") != entry.task.task_id or record.get("seed") != seed:
                raise ValueError(f"Wrong phase-end vector record: {record_path}")
            vector = tuple(float(value) for value in record["vector_deg"])
            vectors[seed] = vector
            if max(abs(value) for value in vector) < DEFAULT_MIN_COMPONENT_DEG:
                rejected.append(seed)
            record_hashes[str(seed)] = sha256(record_path)
        queue = order_phase_end_fps(vectors)
        task_records[entry.task.task_id] = dict(
            candidate_count=len(vectors),
            eligible_count=len(queue),
            rejected_near_zero_seeds=sorted(rejected),
            ordered_seeds=queue,
            selected_seeds=queue[:TOLERANCE_COUNT],
            selected_count=min(TOLERANCE_COUNT, len(queue)),
            phase_end_record_sha256=record_hashes,
        )
    selection = dict(
        policy=FPS_POLICY,
        anchor="zero_vector_not_counted",
        metric="unscaled_signed_euclidean_distance_degrees",
        min_component_deg=DEFAULT_MIN_COMPONENT_DEG,
        tie_break="seed_ascending",
        requested_tolerance_seeds_per_task=TOLERANCE_COUNT,
        source_dataset=str(SOURCE_DATASET),
        source_dataset_manifest_path=str(source_dataset_manifest_path()),
        source_dataset_manifest_sha256=sha256(source_dataset_manifest_path()),
        tasks=task_records,
    )
    WORK.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(WORK / "seed_selection.json", selection)
    for task, record in task_records.items():
        print(json.dumps(dict(
            phase="seed_selection", task=task, eligible=record["eligible_count"],
            selected=record["selected_seeds"],
        )), flush=True)
    return selection


def finish_module():
    if str(FINISH_DIR) not in sys.path:
        sys.path.insert(0, str(FINISH_DIR))
    return importlib.import_module("tasktol_finish_1211")


def probe_worker(task: str, job):
    return finish_module().release_probe(task, job)


def render_worker(task: str, job, probe, task_dir: str):
    return finish_module().render_selected(task, job, probe, Path(task_dir))

def prepare_tolerance_task_dirs(entries):
    source_root = OUTPUT_NOMINAL
    for entry in entries:
        source_dir = entry.output_dir
        manifest = read(source_dir / "manifest.json")
        relative = source_dir.relative_to(source_root)
        target = OUTPUT_TOLERANCE / relative
        target.mkdir(parents=True, exist_ok=True)
        for name in (manifest["task_metadata_file"], manifest["instruction_file"]):
            source_file, target_file = source_dir / name, target / name
            if target_file.exists():
                if sha256(source_file) != sha256(target_file):
                    raise ValueError(f"Tolerance task metadata changed: {target_file}")
            else:
                shutil.copy2(source_file, target_file)


def make_pair_jobs(entries):
    finish = finish_module()
    from generate_fixed_training_pairs import _job

    selection = read(WORK / "seed_selection.json")
    jobs_by_task = {}
    entries_by_task = {entry.task.task_id: entry for entry in entries}
    for task, record in selection["tasks"].items():
        entry = entries_by_task[task]
        manifest = read(entry.output_dir / "manifest.json")
        by_seed = {row["seed"]: row for row in manifest["episodes"]}
        probe_dir = WORK / "physical_probes" / task
        probe_dir.mkdir(parents=True, exist_ok=True)
        jobs_by_task[task] = {
            seed: _job(entry, by_seed[seed], probe_dir)
            for seed in record["ordered_seeds"]
        }
    return selection, jobs_by_task


def probe_ranked_candidates(workers: int, entries):
    finish = finish_module()
    selection, jobs_by_task = make_pair_jobs(entries)
    task_orders = {
        task: selection["tasks"][task]["ordered_seeds"]
        for task in selection["tasks"]
    }
    cursors = {task: 0 for task in task_orders}
    selected = {task: [] for task in task_orders}
    reports = {task: {} for task in task_orders}

    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_collection_worker,
    ) as pool:
        while True:
            pending = {}
            for task, order in task_orders.items():
                target = min(TOLERANCE_COUNT, len(order))
                while cursors[task] < len(order) and len(selected[task]) < target:
                    seed = order[cursors[task]]
                    job = jobs_by_task[task][seed]
                    if job.probe_path.is_file():
                        report = finish.release_probe(task, job)
                        reports[task][seed] = report
                        cursors[task] += 1
                        if report["replay_success"]:
                            selected[task].append(seed)
                        continue
                    break
                target = min(TOLERANCE_COUNT, len(order))
                needed = target - len(selected[task])
                batch = order[cursors[task]:cursors[task] + needed]
                for seed in batch:
                    job = jobs_by_task[task][seed]
                    future = pool.submit(probe_worker, task, job)
                    pending[future] = (task, seed)
                cursors[task] += len(batch)
            if not pending:
                break
            for future in as_completed(pending):
                task, seed = pending[future]
                report = future.result()
                reports[task][seed] = report
                if report["replay_success"]:
                    selected[task].append(seed)
                print(json.dumps(dict(
                    phase="tolerance_probe", task=task, seed=seed,
                    success=report["replay_success"], magnitude_deg=report["magnitude_deg"],
                )), flush=True)

    selected = {
        task: [seed for seed in task_orders[task] if seed in set(selected[task])][:TOLERANCE_COUNT]
        for task in task_orders
    }
    outcome = {
        task: dict(
            ordered_seeds=task_orders[task],
            selected_seeds=selected[task],
            target_count=min(TOLERANCE_COUNT, len(task_orders[task])),
            physical_probe_results=[
                dict(seed=seed, replay_success=reports[task][seed]["replay_success"],
                     direction_mask=reports[task][seed]["direction_mask"],
                     magnitude_deg=reports[task][seed]["magnitude_deg"])
                for seed in task_orders[task] if seed in reports[task]
            ],
        )
        for task in task_orders
    }
    _atomic_write_json(WORK / "physical_selection.json", dict(policy=FPS_POLICY, tasks=outcome))
    entries_by_task = {entry.task.task_id: entry for entry in entries}
    return selected, jobs_by_task, reports, entries_by_task


def write_tolerance_task_manifests(entries_by_task, selected, jobs_by_task, reports, render_workers):
    pairs_by_task = {task: [] for task in entries_by_task}
    pending = []
    for task, seeds in selected.items():
        entry = entries_by_task[task]
        source_dir = entry.output_dir
        relative = source_dir.relative_to(OUTPUT_NOMINAL)
        task_dir = OUTPUT_TOLERANCE / relative
        for seed in seeds:
            job = jobs_by_task[task][seed]
            pending.append((task, job, reports[task][seed], str(task_dir)))

    with ProcessPoolExecutor(
        max_workers=render_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_collection_worker,
    ) as pool:
        futures = {
            pool.submit(render_worker, task, job, probe, task_dir): task
            for task, job, probe, task_dir in pending
        }
        for index, future in enumerate(as_completed(futures), 1):
            task = futures[future]
            pair = future.result()
            pairs_by_task[task].append(pair)
            print(json.dumps(dict(
                phase="tolerance_render", completed=index, target=len(pending),
                task=task, seed=pair["seed"],
            )), flush=True)

    for task, entry in entries_by_task.items():
        source_dir = entry.output_dir
        relative = source_dir.relative_to(OUTPUT_NOMINAL)
        target_dir = OUTPUT_TOLERANCE / relative
        source_manifest = read(source_dir / "manifest.json")
        pairs = sorted(pairs_by_task[task], key=lambda row: row["episode_index"])
        _atomic_write_json(target_dir / "pairs.json", dict(task_id=task, pairs=pairs))
        _atomic_write_json(target_dir / "manifest.json", {
            **source_manifest,
            "episode_count": len(pairs),
            "last_operation": {
                "mode": "same_seed_tolerance_replay",
                "selection_policy": FPS_POLICY,
                "status": "complete",
            },
            "episodes": [{
                field: row[field] for field in (
                    "path", "episode_index", "seed", "frames", "instruction_index",
                    "instruction", "success", "termination_reason", "execution_variant",
                    "action_is_nominal",
                )
            } for row in pairs],
        })


def audit_and_publish(selected, selection):
    source_index = read(source_dataset_manifest_path())
    tasks = {}
    total_tolerance = 0
    for entry in registrations(OUTPUT_NOMINAL):
        task = entry.task.task_id
        relative = entry.output_dir.relative_to(OUTPUT_NOMINAL)
        nominal_dir = entry.output_dir
        tolerance_dir = OUTPUT_TOLERANCE / relative
        nominal_manifest = read(nominal_dir / "manifest.json")
        tolerance_manifest = read(tolerance_dir / "manifest.json")
        nominal_rows = nominal_manifest["episodes"]
        tolerance_rows = tolerance_manifest["episodes"]
        if len(nominal_rows) != 50 or len(tolerance_rows) != len(selected[task]):
            raise ValueError(f"Episode count audit failed for {task}")
        pair_doc = read(tolerance_dir / "pairs.json")
        if [row["seed"] for row in pair_doc["pairs"]] != [row["seed"] for row in tolerance_rows]:
            raise ValueError(f"Pair/manifest seed mismatch for {task}")
        tolerance_by_seed = {row["seed"]: row for row in tolerance_rows}
        nominal_by_seed = {row["seed"]: row for row in nominal_rows}
        if set(tolerance_by_seed) != set(selected[task]) or not set(tolerance_by_seed) <= set(nominal_by_seed):
            raise ValueError(f"Selected tolerance seeds do not match the nominal pool for {task}")
        labels_by_convention = {}
        episodes = []
        for row in nominal_rows:
            nominal_episode = nominal_dir / row["path"]
            nominal_sha = sha256(nominal_episode / "trajectory.json")
            nominal_label = read(nominal_episode / "tolerance_labels.json")
            convention = nominal_label["coordinate_convention"]
            labels_by_convention[convention] = labels_by_convention.get(convention, 0) + 1
            episode = dict(
                seed=row["seed"],
                nominal=str(nominal_episode.relative_to(OUTPUT_DATASET)),
                nominal_sha256=nominal_sha,
            )
            if row["seed"] in tolerance_by_seed:
                tolerance_row = tolerance_by_seed[row["seed"]]
                tolerance_episode = tolerance_dir / tolerance_row["path"]
                pair = read(tolerance_episode / "pair.json")
                tolerance_sha = sha256(tolerance_episode / "trajectory.json")
                if (pair["nominal_sha256"] != nominal_sha or pair["paired_sha256"] != tolerance_sha
                        or not pair["success"] or pair["execution_variant"] != "tolerance"):
                    raise ValueError(f"Pair provenance audit failed: {tolerance_episode}")
                nominal_doc = read(nominal_episode / "trajectory.json")
                tolerance_doc = read(tolerance_episode / "trajectory.json")
                if [frame["action"] for frame in nominal_doc["trajectory"]] != [
                    frame["action"] for frame in tolerance_doc["trajectory"]
                ]:
                    raise ValueError(f"Action stream changed for {tolerance_episode}")
                for name, digest in pair["video_sha256"].items():
                    if sha256(tolerance_episode / name) != digest:
                        raise ValueError(f"Video checksum mismatch: {tolerance_episode / name}")
                episode.update(
                    tolerance=str(tolerance_episode.relative_to(OUTPUT_DATASET)),
                    tolerance_sha256=tolerance_sha,
                )
            episode["training_path"] = episode.get("tolerance", episode["nominal"])
            episodes.append(episode)
        total_tolerance += len(tolerance_rows)
        tasks[task] = dict(
            source=source_index["tasks"][task]["source"],
            selected_seeds=selected[task],
            fps_queue=selection["tasks"][task]["ordered_seeds"],
            labels_by_convention=labels_by_convention,
            episodes=episodes,
            nominal_count=50,
            tolerance_count=len(tolerance_rows),
        )

    shutil.copy2(WORK / "physical_selection.json", OUTPUT_DATASET / "seed_selection.json")
    source_snapshot = OUTPUT_DATASET / "source_dataset_manifest.json"
    source_manifest = source_dataset_manifest_path()
    if source_snapshot.exists():
        if sha256(source_snapshot) != sha256(source_manifest):
            raise ValueError(f"Source manifest snapshot changed: {source_snapshot}")
    else:
        shutil.copy2(source_manifest, source_snapshot)
    dataset_manifest = dict(
        status="verified",
        policy=FPS_POLICY,
        robot="panda",
        nominal_episodes=800,
        tolerance_episodes=total_tolerance,
        mixed_training_episodes=800,
        mixed_training_nominal=800 - total_tolerance,
        mixed_training_tolerance=total_tolerance,
        source_dataset=str(SOURCE_DATASET),
        source_dataset_manifest_file=source_snapshot.name,
        source_dataset_manifest_path=str(source_snapshot),
        source_dataset_manifest_sha256=sha256(source_snapshot),
        seed_selection_sha256=sha256(OUTPUT_DATASET / "seed_selection.json"),
        min_component_deg=DEFAULT_MIN_COMPONENT_DEG,
        changed_tasks=source_index.get("changed_tasks", []),
        tasks=tasks,
    )
    _atomic_write_json(OUTPUT_DATASET / "dataset_manifest.json", dataset_manifest)
    print(json.dumps(dict(
        phase="dataset_audit", status="verified", tasks=len(tasks),
        nominal=800, tolerance=total_tolerance, mixed=800,
    )), flush=True)


def generate_dataset(workers: int, render_workers: int):
    selection = read(WORK / "seed_selection.json")
    ensure_output_dataset()
    entries = registrations(OUTPUT_NOMINAL)
    prepare_tolerance_task_dirs(entries)
    selected, jobs_by_task, reports, entries_by_task = probe_ranked_candidates(workers, entries)
    write_tolerance_task_manifests(entries_by_task, selected, jobs_by_task, reports, render_workers)
    audit_and_publish(selected, selection)


def prepare_nominal_labels(source_episode: Path, copied_episode: Path, task: str, seed: int):
    """Revalidate legacy numeric caps in the current chart, only in the new copy.

    This does not convert an XYZ box into an equivalent APP ZXY box or claim
    a new CBO optimum. The full current-chart kinematic replay is the evidence
    that the original numeric bounds can be used with the maintained backend.
    Physical validation remains part of tolerance seed collection.
    """
    source_path = source_episode / "tolerance_labels.json"
    target_path = copied_episode / "tolerance_labels.json"
    label = read(source_path)
    metadata = tolerance_label_metadata()
    if label.get("coordinate_convention") == metadata["coordinate_convention"]:
        if sha256(source_path) != sha256(target_path):
            raise ValueError(f"Nominal label copy changed: {target_path}")
        load_rotation_tolerance(copied_episode)
        return
    if (label.get("coordinate_convention") != "fixed_axis_xyz_rpy"
            or label.get("rotation_composition") != "Rz(yaw) @ Ry(pitch) @ Rx(roll)"):
        raise ValueError(f"Unknown source tolerance chart: {source_path}")
    for key, value in metadata.items():
        if key not in ("coordinate_convention", "rotation_composition") and label.get(key) != value:
            raise ValueError(f"Invalid source label metadata {key}: {source_path}")

    record_path = VECTOR_ROOT / task / f"seed_{seed}.json"
    record = read(record_path)
    trajectory_digest = sha256(copied_episode / "trajectory.json")
    if (record.get("task") != task or record.get("seed") != seed
            or record.get("trajectory_sha256") != trajectory_digest
            or trajectory_digest != sha256(source_episode / "trajectory.json")
            or label.get("trajectory_sha256") != trajectory_digest
            or record.get("label_sha256") != sha256(source_path)
            or not record.get("success") or not record["evaluation"].get("trajectory_complete")):
        raise ValueError(f"Legacy caps lack a successful current-chart replay: {source_path}")
    indices = [row["subtask_index"] for row in label["subtasks"]]
    vector = phase_end_release_vector(record["evaluation"], indices)
    if list(vector) != record["vector_deg"]:
        raise ValueError(f"Phase-end replay vector changed: {record_path}")
    trials = label["source"]["selected_trials"]
    if (len(trials) != 1 or len(indices) != 1
            or trials[0]["path"] != record["trial_path"]
            or trials[0]["sha256"] != record["trial_sha256"]
            or sha256(Path(trials[0]["path"])) != record["trial_sha256"]):
        raise ValueError(f"Legacy caps replay has changed trial provenance: {source_path}")
    point = [math.degrees(value) for stage in ("pregrasp", "postgrasp")
             for value in label["subtasks"][0][stage]]
    if not close_tree(point, record["selected_point"]):
        raise ValueError(f"Legacy caps differ from the replayed boundary: {source_path}")

    aliases = label["source"].get("observed_to_semantic_subtask")
    if aliases is None:
        # The validated cohort has one semantic subtask. Pair-derived legacy
        # labels may omit aliases, including the strict terminal return index.
        frames = read(source_episode / "trajectory.json")["trajectory"]
        aliases = {str(index): 0 for index in sorted({row["subtask_index"] for row in frames})}
    source = {
        **label["source"],
        "observed_to_semantic_subtask": aliases,
        "method": "source CBO numeric caps revalidated by full current-chart kinematic replay",
        "source_label_method": label["source"]["method"],
        "chart_revalidation": {
            # Preserve the recorded location when the source directory is
            # renamed, so cached labels and probe hashes remain unchanged.
            "source_label": record["label_path"],
            "source_label_sha256": sha256(source_path),
            "source_coordinate_convention": label["coordinate_convention"],
            "phase_end_record": str(record_path),
            "phase_end_record_sha256": sha256(record_path),
            "numeric_caps_preserved": True,
            "cbo_search_rerun": False,
        },
    }
    expected = {
        **metadata,
        "trajectory_sha256": trajectory_digest,
        "frame_count": label["frame_count"],
        "source": source,
        "subtasks": label["subtasks"],
    }
    if sha256(target_path) == sha256(source_path):
        write_tolerance_labels(
            copied_episode, label["subtasks"], expected_trajectory_sha256=trajectory_digest,
            source=source, overwrite=True,
        )
    elif read(target_path) != expected:
        raise ValueError(f"Revalidated nominal labels changed: {target_path}")
    load_rotation_tolerance(copied_episode)


def ensure_output_dataset():
    WORK.mkdir(parents=True, exist_ok=True)
    marker_path = WORK / "dataset_target.json"
    marker = dict(
        output=str(OUTPUT_DATASET),
        source_dataset_manifest_sha256=sha256(source_dataset_manifest_path()),
    )
    if OUTPUT_DATASET.exists() and not marker_path.exists():
        raise FileExistsError(f"Refusing to use unregistered dataset target {OUTPUT_DATASET}")
    if marker_path.exists() and read(marker_path) != marker:
        raise ValueError(f"Dataset target marker changed: {marker_path}")
    if not marker_path.exists():
        _atomic_write_json(marker_path, marker)
    OUTPUT_DATASET.mkdir(parents=True, exist_ok=True)
    if not OUTPUT_NOMINAL.exists():
        shutil.copytree(SOURCE_NOMINAL, OUTPUT_NOMINAL, copy_function=shutil.copy2)
    for entry in registrations(SOURCE_NOMINAL):
        source_manifest = read(entry.output_dir / "manifest.json")
        output_dir = OUTPUT_NOMINAL / entry.output_dir.relative_to(SOURCE_NOMINAL)
        output_manifest = read(output_dir / "manifest.json")
        if len(output_manifest.get("episodes", [])) != 50:
            raise ValueError(f"Copied nominal manifest is incomplete: {output_dir}")
        for row in source_manifest["episodes"]:
            source_episode = entry.output_dir / row["path"]
            copied_episode = output_dir / row["path"]
            for name in ("trajectory.json", "main_rgb.mp4", "wrist_rgb.mp4"):
                source_file, copied_file = source_episode / name, copied_episode / name
                if not source_file.is_file() or sha256(source_file) != sha256(copied_file):
                    raise ValueError(f"Nominal copy audit failed: {copied_file}")
            prepare_nominal_labels(source_episode, copied_episode, entry.task.task_id, row["seed"])
        metadata_path = output_dir / source_manifest["task_metadata_file"]
        metadata = read(metadata_path)
        metadata["tolerance_labels"] = tolerance_label_metadata()
        _atomic_write_json(metadata_path, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("vectors", "select", "dataset", "all"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--render-workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or args.render_workers < 1:
        parser.error("Worker counts must be positive")
    if args.step in ("vectors", "all"):
        backfill_vectors(args.workers)
    if args.step in ("select", "all"):
        build_selection()
    if args.step in ("dataset", "all"):
        generate_dataset(args.workers, args.render_workers)


if __name__ == "__main__":
    main()
