"""Paired long-task annotation after strict versus tolerance-enabled prefixes.

Scheduling and read-only snapshot collection only. Both dynamic carriers and
frozen per-subtask annotations call the single public counterfactual backend.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import copy
import json
import multiprocessing
import os
from pathlib import Path
from statistics import mean
import tarfile
import time
import traceback
from unittest.mock import patch

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from tasktol.data.annotation_io import write_json
from benchmark_joint_pre_post_t1_60 import result_outcome
from benchmark_paper_cbo import stable_seed
from benchmark_reduced_joint_init_t1_60 import reduced_initial_design
from benchmark_stage_joint_search import digest, read, sha
from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec, PreparedNominalTrial, run_counterfactual_trial,
)
from tasktol.data.task_sets import training_tasks
from tasktol.simulation.robot import ee_pose, find_handles
from tasktol.tasks.planning.types import TaskFrame
from tasktol.tolerance.context import long_task_subtask_stage_rotation_masks
from tasktol.tolerance.labeling import SEARCH_SOLUTION_LABEL_POLICY, search_solution_label


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "analysis_results/long_task_reannotation_30_dsp32_20261025"
METRICS = ("mean_joint_velocity_rad_s", "mean_joint_acceleration_rad_s2",
           "mean_manipulability", "minimum_sigma_min_velocity_normalized")
STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def tasks():
    return {t.task_id: (s, t, long_task_subtask_stage_rotation_masks(t.runtime_task))
            for s, t in training_tasks() if long_task_subtask_stage_rotation_masks(t.runtime_task)}


def base_spec(task_id, seed):
    scene, task, _ = tasks()[task_id]
    return CounterfactualTrialSpec(
        scene=scene.runtime_scene, task=task.runtime_task, robot_uid="panda", seed=seed,
        environment_seed=seed, environment_randomization_probability=1.,
        angle_deg=0, maximum_frames=10000, execution_mode="kinematic",
        controller_mode="sqp_release", sqp_loss_profile="delta_q_squared_only",
        sqp_max_time_s=0., ipopt_max_iterations=20,
        kinematic_check_table_collisions=True, kinematic_record_robot_table_clearance=True,
        kinematic_continue_after_table_contact=True,
    )


def stage_caps(spec, caps, masks):
    values = np.asarray(caps, float).reshape(2, 6)
    if (not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 30)
            or np.any(values.reshape(2, 3, 2)[np.asarray(masks) == 0])):
        raise ValueError("Caps must respect the authored mask and [0,30] domain")
    return replace(spec, sqp_subtask_stage_rotation_masks=(),
        sqp_subtask_stage_negative_limits_deg=(), sqp_subtask_stage_positive_limits_deg=(),
        sqp_stage_rotation_masks=tuple(tuple(m) for m in masks),
        sqp_stage_negative_limits_deg=tuple(tuple(v) for v in values[:, 0::2]),
        sqp_stage_positive_limits_deg=tuple(tuple(v) for v in values[:, 1::2]))


def carrier_spec(spec, labels, descriptors):
    caps = np.asarray(labels, float).reshape(len(descriptors), 2, 6)
    masks = tuple(tuple(tuple(m) for m in stage_masks) for _, stage_masks in descriptors)
    for box, mask in zip(caps, masks):
        stage_caps(spec, box, mask)
    return replace(spec, sqp_subtask_stage_rotation_masks=masks,
        sqp_subtask_stage_negative_limits_deg=tuple(tuple(tuple(v) for v in c[:, 0::2]) for c in caps),
        sqp_subtask_stage_positive_limits_deg=tuple(tuple(tuple(v) for v in c[:, 1::2]) for c in caps))


class CaptureSubtasks:
    """Observe boundary plans and FK entry states; never solve or mutate them."""
    def __init__(self):
        self.snapshots = {}
        self.model = None

    def __call__(self, context):
        if not context.subtask_nominal_frames:
            return
        if context.subtask_index in self.snapshots:
            raise ValueError("Duplicate subtask boundary")
        self.model = context.model
        handles = context.controller.handles
        state = np.empty(mujoco.mj_stateSize(context.model, STATE))
        mujoco.mj_getState(context.model, context.data, state, STATE)
        position, rotation = ee_pose(context.data, handles)
        self.snapshots[context.subtask_index] = dict(
            subtask_index=context.subtask_index, global_frame=context.frame_index,
            initial_state=state.tolist(), initial_q=context.data.qpos[handles.qpos_ids].tolist(),
            entry_position_m=position.tolist(), entry_rotation=rotation.tolist(),
            frames=[dict(position=f.position.tolist(), rotation=f.rotation.tolist(),
                gripper_closed=f.gripper_closed, phase=f.phase) for f in context.subtask_nominal_frames])


def collect_carrier(folder, spec):
    """Run dynamic successor planning, or load an immutable completed carrier."""
    folder = Path(folder)
    path = folder / "carrier.json"
    identity = digest(asdict(spec))
    if path.exists():
        record = read(path)
        if (record["spec_sha256"] != identity
                or record["model_sha256"] is not None and sha(folder / "model.mjb") != record["model_sha256"]):
            raise ValueError("Changed carrier configuration or model")
        return record
    observer = CaptureSubtasks()
    started = time.monotonic()
    result = run_counterfactual_trial(spec, kinematic_step_observer=observer).as_dict()
    # Setup/planning failures have no snapshot. Preserve their result as failure.
    folder.mkdir(parents=True, exist_ok=True)
    model_hash = None
    if observer.model is not None:
        mujoco.mj_saveModel(observer.model, str(folder / "model.mjb"), None)
        model_hash = sha(folder / "model.mjb")
    record = dict(spec_sha256=identity, model_sha256=model_hash, result=result,
        snapshots=[observer.snapshots[i] for i in sorted(observer.snapshots)],
        seconds=time.monotonic()-started)
    write_json(path, record)
    return record


def prepared_snapshot(folder, record, snapshot):
    model = mujoco.MjModel.from_binary_path(str(Path(folder) / "model.mjb"))
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, np.asarray(snapshot["initial_state"]), STATE)
    mujoco.mj_forward(model, data)
    frames = tuple(TaskFrame(np.asarray(f["position"]), np.asarray(f["rotation"]),
        f["gripper_closed"], f["phase"]) for f in snapshot["frames"])
    return PreparedNominalTrial(model, data, "panda", frames,
        copy.deepcopy(record["result"]["domain_randomization"]))


def best(rows):
    good = [r for r in rows if r["success"]]
    return min(good, key=lambda r: (r["velocity_rad_s"], r["index"])) if good else None


def evaluate(folder, spec, prepared, point, snapshot_hash):
    point = list(map(float, point))
    path = folder / "evaluations" / digest(point) / "trial.json"
    identity = digest(dict(spec=asdict(spec), snapshot=snapshot_hash, point=point))
    if path.exists():
        raw = read(path)
        if raw["identity_sha256"] != identity:
            raise ValueError("Changed evaluation input")
    else:
        start = time.monotonic()
        result = run_counterfactual_trial(spec, prepared_nominal=prepared).as_dict()
        row = result_outcome(result)
        row.update(actual_pre_caps_deg=point[:6], actual_post_caps_deg=point[6:])
        raw = dict(identity_sha256=identity, row=row, result=result, seconds=time.monotonic()-start)
        write_json(path, raw)
    return dict(raw["row"], raw_trial_path=str(path.resolve()), raw_trial_sha256=sha(path))


def annotate(folder, base, prepared, snapshot, masks, settings):
    from literature_botorch_search import LiteratureJointSearch
    maximum = np.repeat(np.asarray(masks)*30., 2, axis=1).ravel().tolist()
    design = reduced_initial_design(maximum[:6], maximum[6:])
    identity = digest(dict(snapshot=snapshot, spec=asdict(base), settings=settings, design=design))
    checkpoint = folder / "checkpoint.json"
    report_path = folder / "annotation.json"
    if report_path.exists():
        report = read(report_path)
        if report["identity_sha256"] != identity:
            raise ValueError("Changed completed annotation")
        for row in report["observations"]:
            if sha(row["raw_trial_path"]) != row["raw_trial_sha256"]:
                raise ValueError("Changed completed raw trial")
        return report
    snap_hash = digest(snapshot)
    def query(point):
        return evaluate(folder, stage_caps(base, point, masks), prepared, point, snap_hash)
    initial = [dict(query(point), index=i, query_index=i)
               for i, point in enumerate(design["initial_caps_deg"])]
    saved = read(checkpoint) if checkpoint.exists() else None
    if saved and saved["identity_sha256"] != identity:
        raise ValueError("Changed search checkpoint")
    search = None
    if any(maximum):
        search = LiteratureJointSearch(maximum, settings["search_seed"], initial,
            state=saved["state"] if saved else None, profile="dsp", fit_maxiter=100,
            sobol_points=1024, restarts=8, optimizer_maxiter=100)
        while len(search.state["observations"]) < len(initial)+settings["extra"]:
            point = search.ask()
            row = query(point)
            search.tell(point, row)
            write_json(checkpoint, dict(identity_sha256=identity, state=search.state))
        rows = search.state["observations"]
    else:
        rows = initial
    selected = best(rows)
    label, metrics = None, None
    if selected:
        raw = read(selected["raw_trial_path"])["result"]
        label = search_solution_label(dict(success=True, trajectory_complete=True,
            velocity_rad_s=selected["velocity_rad_s"],
            pre_caps_deg=selected["actual_pre_caps_deg"], post_caps_deg=selected["actual_post_caps_deg"],
            rollout=dict(subtask_release_statistics=raw["evaluation"]["sqp_subtask_stage_release_extrema_deg"])))
        label["semantic_subtask_index"] = snapshot["subtask_index"]
        label["subtask_tolerance_labels_deg"][0]["subtask_index"] = snapshot["subtask_index"]
        metrics = {k: raw["trajectory_kinematics"][k] for k in METRICS}
    report = dict(identity_sha256=identity, design=design, observations=rows,
        best=selected, tolerance_annotation=label, metrics=metrics,
        complete=True, additional_queries=len(rows)-len(initial), query_count=len(rows),
        initial_state= {k: snapshot[k] for k in ("initial_q", "entry_position_m", "entry_rotation")})
    write_json(report_path, report)
    return report


def compare_snapshots(old, new):
    q_delta = np.asarray(new["initial_q"])-old["initial_q"]
    angle = np.linalg.norm(Rotation.from_matrix(
        np.asarray(new["entry_rotation"]) @ np.asarray(old["entry_rotation"]).T).as_rotvec())
    result = dict(entry_rotation_difference_deg=float(np.degrees(angle)),
        entry_position_difference_m=float(np.linalg.norm(np.asarray(new["entry_position_m"])-old["entry_position_m"])),
        entry_joint_l2_difference_rad=float(np.linalg.norm(q_delta)),
        old_frames=len(old["frames"]), new_frames=len(new["frames"]))
    if len(old["frames"]) == len(new["frames"]):
        result["max_nominal_rotation_difference_deg"] = max(float(np.degrees(np.linalg.norm(
            Rotation.from_matrix(np.asarray(b["rotation"]) @ np.asarray(a["rotation"]).T).as_rotvec())))
            for a, b in zip(old["frames"], new["frames"]))
    return result


def compare_annotations(old, new):
    a, b = old["tolerance_annotation"], new["tolerance_annotation"]
    if a is None or b is None:
        return dict(both_have_feasible_label=False)
    left = np.asarray(a["pre_caps_deg"]+a["post_caps_deg"])
    right = np.asarray(b["pre_caps_deg"]+b["post_caps_deg"])
    return dict(both_have_feasible_label=True, old_caps_deg=left.tolist(), new_caps_deg=right.tolist(),
        caps_change_deg=(right-left).tolist(), max_caps_change_deg=float(np.max(np.abs(right-left))),
        old_metrics=old["metrics"], new_metrics=new["metrics"],
        velocity_change_pct=100*(b["velocity_rad_s"]/a["velocity_rad_s"]-1))


def run_case(job):
    import torch
    from threadpoolctl import threadpool_limits
    import botorch_joint_search as engine
    from recover_dsp_random_fit import retry_factory
    task_id, seed, output, manifest = job
    torch.set_num_threads(1)
    limiter = threadpool_limits(limits=1)
    verify(manifest)
    root = Path(output) / "cases" / task_id / f"seed_{seed:03d}"
    if (root / "report.json").exists():
        return read(root / "report.json")
    descriptors = tasks()[task_id][2]
    spec = base_spec(task_id, seed)
    started = time.monotonic()
    fit_trace = []
    print(json.dumps(dict(event="start", task=task_id, seed=seed)), flush=True)
    with patch("mujoco.mj_step", side_effect=AssertionError("Physics forbidden in annotation")), \
         patch.object(engine, "fit_gpytorch_mll", retry_factory(engine.fit_gpytorch_mll, fit_trace)):
        strict = collect_carrier(root / "strict", carrier_spec(spec, np.zeros((len(descriptors), 12)), descriptors))
        first = {}
        for snapshot in strict["snapshots"]:
            i = snapshot["subtask_index"]
            settings = dict(manifest["settings"], search_seed=stable_seed(20261025, task_id, seed, i))
            first[i] = annotate(root / "strict" / f"subtask_{i:02d}", spec,
                prepared_snapshot(root / "strict", strict, snapshot), snapshot, descriptors[i][1], settings)
            print(json.dumps(dict(event="annotated", round="strict", task=task_id, seed=seed, subtask=i,
                found=first[i]["best"] is not None, queries=first[i]["query_count"])), flush=True)
        status = "missing_first_round_label"
        comparisons, second = [], None
        if len(first) == len(descriptors) and all(r["best"] for r in first.values()):
            labels = [r["tolerance_annotation"]["pre_caps_deg"]+r["tolerance_annotation"]["post_caps_deg"]
                      for _, r in sorted(first.items())]
            second = collect_carrier(root / "released", carrier_spec(spec, labels, descriptors))
            old_snapshots = {s["subtask_index"]: s for s in strict["snapshots"]}
            if second["snapshots"]:
                first_snapshot = second["snapshots"][0]
                if (first_snapshot["initial_state"] != old_snapshots[0]["initial_state"]
                        or first_snapshot["frames"] != old_snapshots[0]["frames"]):
                    raise ValueError("The first subtask must start from the same randomized state and nominal")
            for snapshot in second["snapshots"]:
                i = snapshot["subtask_index"]
                if i == 0:
                    continue
                settings = dict(manifest["settings"], search_seed=stable_seed(20261025, task_id, seed, i))
                prepared = prepared_snapshot(root / "released", second, snapshot)
                annotation = annotate(root / "released" / f"subtask_{i:02d}", spec,
                    prepared, snapshot, descriptors[i][1], settings)
                # Transfer test is outside both search budgets and never enters a GP.
                old_point = labels[i]
                transferred = evaluate(root / "released" / f"subtask_{i:02d}",
                    stage_caps(spec, old_point, descriptors[i][1]), prepared, old_point, digest(snapshot))
                comparisons.append(dict(subtask_index=i, subtask_label=descriptors[i][0],
                    **compare_snapshots(old_snapshots[i], snapshot),
                    **compare_annotations(first[i], annotation),
                    old_label_on_new_nominal=transferred,
                    new_zero_candidate=annotation["observations"][0],
                    old_zero_candidate=first[i]["observations"][0]))
                print(json.dumps(dict(event="annotated", round="released", task=task_id, seed=seed, subtask=i,
                    found=annotation["best"] is not None, queries=annotation["query_count"])), flush=True)
            status = "paired" if len(comparisons) == len(descriptors)-1 else "released_prefix_failed"
    report = dict(task_id=task_id, seed=seed, status=status, seconds=time.monotonic()-started,
        strict_carrier_outcome=result_outcome(strict["result"]),
        released_carrier_outcome=result_outcome(second["result"]) if second else None,
        first_round_subtasks={str(i): dict(best=r["best"], metrics=r["metrics"],
            tolerance_annotation=r["tolerance_annotation"]) for i, r in first.items()},
        comparisons=comparisons, fit_attempts=fit_trace,
        manifest_sha256=sha(Path(output) / "manifest.json"))
    write_json(root / "report.json", report)
    limiter.restore_original_limits()
    return report


def source_files():
    return [*sorted(ROOT.glob("*.py")), *sorted((ROOT / "tasktol").rglob("*.py")),
            ROOT / "uv.lock", ROOT / "pyproject.toml",
            ROOT / "experiment_records/2026-10-25_long_task_reannotation/protocol_zh.md"]


def verify(manifest):
    if any(sha(ROOT / p) != h for p, h in manifest["code_sha256"].items()):
        raise ValueError("Source changed during resumable experiment")


def summarize(output, manifest):
    reports = [read(p) for p in sorted(output.glob("cases/*/seed_*/report.json"))]
    errors = [read(p) for p in sorted(output.glob("cases/*/seed_*/error.json"))
              if not (p.parent / "report.json").exists()]
    pairs = [p for r in reports for p in r["comparisons"]]
    good = [p for p in pairs if p["both_have_feasible_label"]]
    result = dict(complete=len(reports) == len(manifest["jobs"]) and not errors,
        total_cases=len(manifest["jobs"]), completed_cases=len(reports), errors=errors,
        paired_cases=sum(r["status"] == "paired" for r in reports),
        expected_comparisons=sum(len(tasks()[t][2])-1 for t, _ in manifest["jobs"]),
        reached_comparisons=len(pairs), feasible_pairs=len(good),
        old_label_transfer_successes=sum(p["old_label_on_new_nominal"]["success"] for p in pairs),
        mean_entry_rotation_difference_deg=mean(p["entry_rotation_difference_deg"] for p in pairs) if pairs else None,
        mean_max_caps_change_deg=mean(p["max_caps_change_deg"] for p in good) if good else None,
        mean_velocity_change_pct=mean(p["velocity_change_pct"] for p in good) if good else None,
        reports=reports)
    write_json(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--extra", type=int, default=32)
    parser.add_argument("--task", action="append", choices=sorted(tasks()))
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.analyze_only:
        print(json.dumps(summarize(output, read(output / "manifest.json")), ensure_ascii=False), flush=True)
        return
    if args.seeds < 1 or args.workers < 1 or args.extra < 0:
        parser.error("Require positive seeds/workers and nonnegative extra")
    jobs = [(task, seed) for seed in range(args.seeds) for task in (args.task or sorted(tasks()))]
    settings = dict(extra=args.extra, label_policy=SEARCH_SOLUTION_LABEL_POLICY,
        physics=False, domain_randomization_probability=1., model_fit_max_attempts=5)
    if (output / "manifest.json").exists():
        manifest = read(output / "manifest.json")
        if manifest["jobs"] != [list(j) for j in jobs] or manifest["settings"] != settings:
            raise ValueError("Changed resume cohort or settings")
        verify(manifest)
    else:
        paths = source_files()
        manifest = dict(jobs=jobs, settings=settings, code_sha256={str(p.relative_to(ROOT)): sha(p) for p in paths},
            protocol="strict carrier -> independent per-subtask DSP labels -> dynamically replanned released carrier -> relabel subtasks >=1",
            base_specs={task: asdict(base_spec(task, 0)) for task in (args.task or sorted(tasks()))},
            workers=args.workers, search_seed_policy="same task/seed/subtask search seed in both rounds",
            transfer_probe="old caps on new path; outside search budget, never used for GP or selection")
        write_json(output / "manifest.json", manifest)
        with tarfile.open(output / "source_snapshot.tar.gz", "w:gz") as archive:
            for path in paths:
                archive.add(path, arcname=str(path.relative_to(ROOT)))
        # Read back normalized lists so fresh and resumed jobs are identical.
        manifest = read(output / "manifest.json")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(run_case, (t, s, str(output), manifest)): (t, s) for t, s in jobs}
        for future in as_completed(futures):
            task, seed = futures[future]
            try:
                report = future.result()
                print(json.dumps(dict(event="case_complete", task=task, seed=seed, status=report["status"])), flush=True)
            except Exception as error:
                write_json(output / "cases" / task / f"seed_{seed:03d}" / "error.json",
                    dict(task_id=task, seed=seed, error=str(error), traceback=traceback.format_exc()))
                print(json.dumps(dict(event="case_error", task=task, seed=seed, error=str(error))), flush=True)
            summary = summarize(output, manifest)
            print(json.dumps({k: summary[k] for k in ("completed_cases", "total_cases", "paired_cases", "reached_comparisons")}), flush=True)


if __name__ == "__main__":
    main()
