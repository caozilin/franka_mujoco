"""Publish sparse labels using a frozen 5-degree CC-GP and up to three subspace starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import multiprocessing
from unittest.mock import patch

import numpy as np
import torch

import botorch_joint_search as engine
from benchmark_custom_sequential_t1 import custom_spec
from label_franka_nominal_dsp import (
    CounterfactualTrialSpec, declared_stage_rotation_masks, evaluate,
    prepare_dataset_nominal_trial, read, sha, split_recorded_subtasks, stage_caps, write,
)
from recover_dsp_random_fit import retry_factory
import robust_tolerance_postprocess as robust
from tasktol.counterfactual.runner import PreparedNominalTrial, _setup_trial
from tasktol.data.annotation_io import discover
from tasktol.data.tolerance_labels import write_tolerance_labels
from tasktol.simulation.layouts import CUSTOM_LAYOUT_ROOT

ROOT = Path(__file__).resolve().parent

def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen provenance changed: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path, value)


def verified_trial(row):
    path = Path(row["raw_trial_path"])
    if sha(path) != row["raw_trial_sha256"]:
        raise ValueError(f"Raw trial changed: {path}")
    record = read(path)
    if record["point"] != robust.caps(row):
        raise ValueError(f"Raw trial coordinates do not match the observation: {path}")
    raw = record["result"]
    if raw["spec"]["execution_mode"] != "kinematic" or raw["evaluation"]["physics_steps"] != 0:
        raise ValueError(f"Expected a kinematic trial: {path}")
    return raw


def archived_inputs(job):
    annotation_path = Path(job["annotation"])
    checkpoint_path = annotation_path.with_name("checkpoint.json")
    trajectory = Path(job["trajectory"])
    for source, key in ((annotation_path, "annotation_sha256"),
                        (checkpoint_path, "checkpoint_sha256"), (trajectory, "trajectory_sha256")):
        if sha(source) != job[key]:
            raise ValueError(f"Archived source changed: {source}")
    annotation = read(annotation_path)
    checkpoint = read(checkpoint_path)["state"]
    if annotation["observations"] != checkpoint["observations"]:
        raise ValueError("CBO annotation and checkpoint disagree")
    root = Path(job["archived_root"])
    history = [dict(row, raw_trial_path=str(annotation_path.parent / Path(row["raw_trial_path"]).relative_to(root)))
               for row in checkpoint["observations"]]
    checkpoint["observations"] = history
    spec = CounterfactualTrialSpec(**verified_trial(history[0])["spec"])
    document = read(trajectory)
    (frames,), aliases = split_recorded_subtasks(document, 1)
    prepared = prepare_dataset_nominal_trial(spec, frames, fixed_training=job.get("fixed_training", True))
    env = document["episode"]["domain_randomization"]
    if (set(prepared.metadata["active_scene_bodies"]) != set(env["active_scene_bodies"])
            or prepared.metadata["table_offset_m"] != env["table_offset_m"]):
        raise ValueError("Prepared scene differs from recorded trajectory")
    return checkpoint, spec, prepared, frames, aliases


def custom_inputs(job, folder, search_path):
    if sha(search_path) != job["search_sha256"]:
        raise ValueError("Custom CBO archive changed")
    checkpoint = read(search_path)["state"]
    layout = Path(job["source_path"])
    snapshot = folder / "layout.json"
    if not snapshot.exists():
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(layout.read_bytes())
    if sha(snapshot) != job["layout_sha256"] or sha(layout) != job["layout_sha256"]:
        raise ValueError("Saved layout changed")
    spec = custom_spec(job, snapshot)
    model, data, _, _, executor, metadata = _setup_trial(spec, kinematic_only=True)
    if executor._pending_subtask_planners:
        raise ValueError("Expected one subtask for saved layout")
    frames = tuple(executor.frames)
    masks = declared_stage_rotation_masks(model, spec.scene, spec.task,
                                          has_grasp=any(f.gripper_closed for f in frames))
    if not np.array_equal(np.repeat(masks, 2).ravel() > 0,
                          np.asarray(checkpoint["configuration"]["maximum"]) > 0):
        raise ValueError("Saved-layout mask differs from the archived search")
    archived_raw = verified_trial(checkpoint["observations"][0])
    # Verify the old CBO actually evaluated this saved pose/variant.
    archived_layout = Path(archived_raw["spec"]["custom_layout_path"])
    if (sha(archived_layout) != job["layout_sha256"]
            or archived_raw["spec"]["scene_variant_index"] != job["variant_index"]):
        raise ValueError("Custom CBO source layout does not match the current saved placement")
    spec = replace(spec, sqp_stage_rotation_masks=masks)
    return checkpoint, spec, PreparedNominalTrial(model, data, spec.robot_uid, frames, metadata), None, {"0": 0}


def publish(job, output, folder, aliases, result):
    if result["accepted"] is None:
        return
    values = np.radians(result["caps_deg"]).tolist()
    source = dict(method=robust.METHOD,
                  result_path=str(folder/"result.json"), result_sha256=sha(folder/"result.json"),
                  status=result["status"])
    if "layout_name" in job:
        freeze(folder/"tolerance_annotation.json", dict(caps_deg=result["caps_deg"], source=source))
        return
    trajectory = Path(job["trajectory"])
    dst = output/"nominal"/trajectory.parent.relative_to(trajectory.parents[4])
    dst.mkdir(parents=True, exist_ok=True)
    for filename in ("trajectory.json", "main_rgb.mp4", "wrist_rgb.mp4"):
        link, original = dst/filename, trajectory.with_name(filename)
        if not link.is_symlink():
            link.symlink_to(original)
        if link.resolve() != original:
            raise ValueError("Label overlay points to a different trajectory or media file")
    labels = [dict(subtask_index=int(i), pregrasp=values[:6], postgrasp=values[6:])
              for i in sorted(aliases, key=int)]
    path = dst/"tolerance_labels.json"
    if not path.exists():
        write_tolerance_labels(dst, labels, expected_trajectory_sha256=job["trajectory_sha256"], source=source)
    elif read(path)["source"] != source or read(path)["subtasks"] != labels:
        raise ValueError("Existing overlay label changed")


def run_job(job, output):
    torch.set_num_threads(1)
    custom = "layout_name" in job
    if custom:
        folder = output/"custom"/job["task_id"]/job["layout_name"]
        if job.get("search_path") is None:
            freeze(folder/"result.json", dict(status="missing_custom_cbo", accepted=None))
            return {"case": str(folder.relative_to(output)), "status": "missing_custom_cbo", "verified": False}
    else:
        folder = output/"cases"/job["task"]/f"seed_{job['seed']:02d}"
    path = folder/"result.json"
    if path.exists():
        result = read(path)
        if result.get("method") != robust.METHOD or result.get("job") != job:
            raise ValueError(f"Result belongs to a different labeling protocol or job: {path}")
        publish(job, output, folder, result["aliases"], result)
    else:
        with patch("mujoco.mj_step", side_effect=AssertionError("Kinematic annotation only")), \
             patch.object(engine, "fit_gpytorch_mll", retry_factory(engine.fit_gpytorch_mll, [])):
            checkpoint, spec, prepared, frames, aliases = (
                custom_inputs(job, folder, Path(job["search_path"])) if custom else archived_inputs(job)
            )
            threshold = robust.CLEARANCE if robust.requires_clearance(checkpoint) else None

            def replay(caps, stage):
                trial_spec = stage_caps(spec, caps, spec.sqp_stage_rotation_masks)
                row, _ = evaluate(folder/stage, trial_spec, prepared, frames, caps,
                                  dict(job=job, stage=stage), fixed_clearance={"threshold_m": threshold})
                return row, verified_trial(row)

            result = robust.postprocess(checkpoint, verified_trial, replay)
        result.update(job=job, aliases=aliases)
        freeze(path, result)
        publish(job, output, folder, aliases, result)
    return {"case": str(folder.relative_to(output)), "status": result["status"],
            "verified": result["accepted"] is not None, "reliability": result["reliability"],
            "tightened_axes": result["axes"], "travel_excess_rad": result.get("travel_excess_rad"),
            "replays": len(result["replays"])}


def recorded_jobs(manifest_path, limit):
    """Accept both the reusable archive index and a standard single-subtask CBO run."""
    manifest = read(manifest_path)
    for job in manifest["jobs"][:limit]:
        if "annotation" in job:
            yield job
            continue
        if job["semantic_count"] != 1:
            raise ValueError("This overlay runner requires one semantic subtask per episode")
        folder = manifest_path.parent/"cases"/job["relative_case"]/"subtask_00"
        annotation = folder/"annotation.json"
        yield dict(task=job["task"], seed=job["seed"], fixed_training=job.get("fixed_training", False),
                   trajectory=str(Path(job["episode"])/"trajectory.json"),
                   trajectory_sha256=job["files_sha256"]["trajectory.json"],
                   annotation=str(annotation), annotation_sha256=sha(annotation),
                   checkpoint_sha256=sha(folder/"checkpoint.json"), archived_root=str(folder))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-manifest", type=Path, required=True)
    parser.add_argument("--custom-searches", type=Path, required=True,
                        help="Root containing cases/custom/<task>__<layout>/cbo.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Smoke-test limit within each cohort")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Worker count and smoke-test limit must be positive")
    output = args.output.resolve()
    archive_manifest = args.archive_manifest.resolve()
    custom_root = args.custom_searches.resolve()
    if any(output == source or output in source.parents or source in output.parents
           for source in (archive_manifest.parent, custom_root)):
        parser.error("Use a separate output directory outside the source runs")
    recorded = list(recorded_jobs(archive_manifest, args.limit))
    custom = []
    for job in discover(CUSTOM_LAYOUT_ROOT):
        if job["robot"] != "panda":
            continue
        path = custom_root/"cases"/"custom"/f"{job['task_id']}__{job['layout_name']}"/"cbo.json"
        custom.append(dict(job, search_path=str(path) if path.exists() else None,
                           search_sha256=sha(path) if path.exists() else None))
    jobs = recorded + custom[:args.limit]
    freeze(output/"manifest.json", dict(archive=str(archive_manifest), archive_sha256=sha(archive_manifest),
           method=robust.METHOD, radius_deg=robust.RADIUS, target=robust.TARGET,
           posterior="frozen_after_cbo", subspace_max_starts=robust.SUBSPACE_MAX_STARTS,
           clearance_m=robust.CLEARANCE, clearance_drop_mm=robust.CLEARANCE_DROP_MM,
           clearance_exception="constraint_metric=null in CBO checkpoint means record only",
           relative_travel_goal=robust.RELATIVE_TRAVEL,
           jobs=jobs, code_sha256={name:sha(ROOT/name) for name in (
               "label_franka_robust_postprocess.py", "robust_tolerance_postprocess.py",
               "sparse_tolerance_selection.py",
               "botorch_joint_search.py", "literature_botorch_search.py", "label_franka_nominal_dsp.py",
               "tasktol/counterfactual/runner.py", "tasktol/tasks/evaluation/predicates/contact.py",
           )}))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        reports = list(pool.map(run_job, jobs, [output]*len(jobs)))
    freeze(output/"completion.json", dict(cases=reports))


if __name__ == "__main__":
    main()
