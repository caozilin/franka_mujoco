"""Small peak-label contraction and local robustness experiment.

Only schedules the SAME formal FK backend; no substitute rollout/solve loop.
Current EMA=1 generator is primary; historical EMA=0 is a contraction control.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import mujoco
import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import digest, read, sha
from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial,
    run_counterfactual_trial,
)

SOURCE = Path("analysis_results/pre60_velocity_four_metrics_20261014/summary.json")
CUSTOM = Path("analysis_results/custom_lying01_velocity_post_pre_20261015/result.json")
OUTPUT = Path("analysis_results/peak_label_robustness5_20261017")
PICKS = (("adjust_cylindrical_bottle", 4), ("adjust_rectangular_bottle", 33),
         ("cylinder_to_narrow_box", 40), ("geometry_region_cylinder_upright", 746))
STAGES = ("pregrasp", "postgrasp")


def source_cases():
    report = read(SOURCE)
    if not report["complete"]:
        raise ValueError("Incomplete source speed reranking")
    cases = []
    for task, seed in PICKS:
        row = next(r for r in report["cases"] if r["task_id"] == task and r["seed"] == seed)
        points = row["points"]
        old_best = row["best"]
        cases.append(dict(case=row["case"], task_id=task, seed=seed,
            old_best_path=old_best["measurement_raw_path"],
            old_best_sha256=old_best["measurement_raw_sha256"],
            candidates=[dict(path=p["measurement_raw_path"], sha256=p["measurement_raw_sha256"])
                        for p in points]))
    custom = read(CUSTOM)
    best = custom["pre"]["best"]
    cases.append(dict(case="geometry_region_cylinder_lying/layout_01", task_id="geometry_region_cylinder_lying",
        seed=0, old_best_path=best["raw_trial_path"], old_best_sha256=best["raw_trial_sha256"],
        candidates=[dict(path=p["raw_trial_path"], sha256=p["raw_trial_sha256"])
                    for p in custom["pre"]["points"]]))
    for case in cases:
        for point in case["candidates"]:
            if sha(point["path"]) != point["sha256"]:
                raise ValueError("Changed historical candidate")
    return cases


def physical_caps(raw):
    return np.asarray([raw["pre_caps_deg"], raw["post_caps_deg"]], dtype=float)


def with_caps(spec, caps):
    caps = np.asarray(caps, dtype=float)
    if caps.shape != (2, 6) or not np.all(np.isfinite(caps)) or np.any((caps < 0) | (caps > 30)):
        raise ValueError("Require physical PRE/POST bounds in [0,30]")
    negative = tuple(tuple(float(v) for v in row[::2]) for row in caps)
    positive = tuple(tuple(float(v) for v in row[1::2]) for row in caps)
    masks = tuple(tuple(int(negative[s][i] > 0 or positive[s][i] > 0) for i in range(3)) for s in range(2))
    return replace(spec, controller_mode="sqp_release" if any(any(m) for m in masks) else "sqp_specific",
        sqp_subtask_stage_rotation_masks=(masks,),
        sqp_subtask_stage_negative_limits_deg=(negative,),
        sqp_subtask_stage_positive_limits_deg=(positive,))


def result_peaks(result):
    item = result["evaluation"]["sqp_subtask_stage_release_extrema_deg"][0]
    peak = np.array([[item[s][side][i] for i in range(3) for side in ("negative", "positive")]
                     for s in STAGES], dtype=float)
    if not np.all(np.isfinite(peak)) or np.any(peak < 0) or np.any(peak > 30 + 1e-5):
        raise ValueError("Invalid measured release envelope")
    # Only suppress solver residuals beyond the hard legal 30-degree ceiling.
    return np.minimum(peak, 30.)


def local_requests(center, allowed, *, radius=3., random_count=8, seed=20261017):
    center, allowed = np.asarray(center, float), np.asarray(allowed, bool)
    if center.shape != (2, 6) or allowed.shape != center.shape or radius <= 0:
        raise ValueError("Require two physical signed boxes and positive radius")
    requests = []
    for stage, direction in zip(*np.where(allowed)):
        for delta in (-radius, -1., 1., radius):
            candidate = center.copy()
            candidate[stage, direction] = np.clip(candidate[stage, direction] + delta, 0, 30)
            if np.array_equal(candidate, center):
                continue
            requests.append(dict(kind="single_direction", stage=STAGES[stage], direction_index=int(direction),
                requested_delta_deg=delta, caps=candidate.tolist()))
    for delta in (-radius, radius):
        candidate = center.copy()
        candidate[allowed] = np.clip(candidate[allowed] + delta, 0, 30)
        requests.append(dict(kind="joint_equal_offset", requested_delta_deg=delta, caps=candidate.tolist()))
    rng = np.random.default_rng(seed)
    lower, upper = np.maximum(center-radius, 0), np.minimum(center+radius, 30)
    for i in range(random_count):
        candidate = center.copy()
        candidate[allowed] = rng.uniform(lower[allowed], upper[allowed])
        requests.append(dict(kind="joint_random", draw=i, caps=candidate.tolist()))
    return requests


class TraceObserver:
    """Read-only observer; live backend alone performs every control step."""
    def __init__(self):
        self.rows = []
        self.last_data = self.handles = None

    def __call__(self, context):
        self.last_data, self.handles = context.data, context.controller.handles
        self.rows.append(dict(frame=context.frame_index, phase=context.phase,
            q=context.data.qpos[self.handles.qpos_ids].copy().tolist()))

    def result(self):
        q = [row["q"] for row in self.rows]
        if self.last_data is not None:
            q.append(self.last_data.qpos[self.handles.qpos_ids].copy().tolist())
        return dict(before_steps=self.rows, q_with_final=q)


def summarize_result(result):
    e = result["evaluation"]
    complete = bool(e["trajectory_complete"])
    clearance = e.get("robot_table_clearance", {}).get("distribution", {}).get("minimum_m")
    qualified = bool(complete and e.get("kinematic_feasible_without_table", False)
                     and clearance is not None and math.isfinite(clearance) and clearance >= .005)
    return dict(complete=complete, qualified=qualified, reason=result["termination_reason"],
        clearance_mm=None if clearance is None else clearance*1000,
        velocity_rad_s=result["trajectory_kinematics"]["mean_joint_velocity_rad_s"] if complete else None,
        sigma_min=result["trajectory_kinematics"].get("minimum_sigma_min_velocity_normalized") if complete else None,
        frames=e["executed_frames"], expected_frames=e["expected_frames"],
        hard_failure_reasons=result["hard_failure_reasons"])


def compare(reference, candidate):
    left, right = reference["summary"], candidate["summary"]
    answer = dict(qualified=candidate["summary"]["qualified"],
        velocity_change_pct=(100*(right["velocity_rad_s"]/left["velocity_rad_s"]-1)
                             if right["velocity_rad_s"] is not None and left["velocity_rad_s"] is not None else None),
        q_bitwise_equal=False, q_within_1e_6_rad=False, max_q_difference_rad=None,
        solver_statuses_equal=reference["result"]["evaluation"]["optimizer_statuses"] ==
                              candidate["result"]["evaluation"]["optimizer_statuses"])
    if left["complete"] and right["complete"]:
        a, b = np.asarray(reference["trace"]["q_with_final"]), np.asarray(candidate["trace"]["q_with_final"])
        if a.shape == b.shape:
            maximum = float(np.max(np.abs(a-b)))
            answer.update(q_bitwise_equal=np.array_equal(a,b), q_within_1e_6_rad=maximum <= 1e-6,
                          max_q_difference_rad=maximum)
    return answer


def evaluate(folder, spec, prepared, tag, *, force=False):
    path = folder/(tag+".json")
    identity = digest(asdict(spec))
    if path.exists() and not force:
        record = read(path)
        if record["spec_sha256"] != identity:
            raise ValueError("Changed local replay configuration")
        return record
    observer = TraceObserver()
    started = time.monotonic()
    result = run_counterfactual_trial(spec, prepared_nominal=prepared,
                                    kinematic_step_observer=observer).as_dict()
    if result["termination_reason"].startswith("runner_error:"):
        raise RuntimeError(result["evaluation"].get("error", result["termination_reason"]))
    if result["evaluation"]["physics_steps"] != 0:
        raise AssertionError("Physics forbidden")
    record = dict(spec_sha256=identity, tag=tag, elapsed_seconds=time.monotonic()-started,
                  summary=summarize_result(result), trace=observer.result(), result=result)
    write_json(path, record)
    return record


def run_case(job):
    case, output, fingerprint = job
    if code_fingerprint() != fingerprint or sha(case["old_best_path"]) != case["old_best_sha256"]:
        raise ValueError("Changed backend/source")
    folder = Path(output)/"cases"/case["case"]
    old = read(case["old_best_path"])
    source_spec = CounterfactualTrialSpec(**old["rollout"]["counterfactual_result"]["spec"])
    base = replace(source_spec, execution_mode="kinematic", sqp_loss_profile="delta_q_squared_only",
        sqp_loss_weights=(1., 0., 1.), sqp_squared_acceleration_weight=0.,
        sqp_max_time_s=0., ipopt_max_iterations=20,
        kinematic_check_table_collisions=True, kinematic_record_robot_table_clearance=True,
        kinematic_continue_after_table_contact=True, kinematic_sampling_stride=1)
    reports = {}
    started = time.monotonic()
    with patch("mujoco.mj_step", side_effect=AssertionError("Physics forbidden")):
        model, data, _, _, executor, metadata = _setup_trial(base, kinematic_only=True)
        if executor._pending_subtask_planners:
            raise ValueError("Only complete single-subtask plans are in this small experiment")
        nominal = dict(initial_qpos=data.qpos.tolist(), initial_qvel=data.qvel.tolist(),
            body_positions=model.body_pos.tolist(), frames=[dict(position=f.position.tolist(),
                rotation=f.rotation.tolist(),gripper_closed=f.gripper_closed,phase=f.phase)
                for f in executor.frames],
            metadata=metadata)
        nominal_hash = digest(nominal)
        nominal_path = folder/"nominal.json"
        if nominal_path.exists() and read(nominal_path)["sha256"] != nominal_hash:
            raise ValueError("Frozen nominal changed on resume")
        write_json(nominal_path, dict(nominal, sha256=nominal_hash))
        prepared = PreparedNominalTrial(model, data, base.robot_uid, tuple(executor.frames), metadata)
        # Source caps are candidates, not asserted optima of the changed generator.
        reranked = []
        for i, point in enumerate(case["candidates"]):
            raw = read(point["path"])
            if raw["post_caps_deg"] != old["post_caps_deg"]:
                raise ValueError("Historical candidates do not share the fixed POST")
            spec = with_caps(base, physical_caps(raw))
            record = evaluate(folder/"current_reranking", spec, prepared, f"point_{i:03d}")
            if record["summary"]["qualified"]:
                reranked.append((record["summary"]["velocity_rad_s"], i, record))
        current_best = min(reranked, key=lambda r:(r[0],r[1]))[2] if reranked else None
        for profile, weight in (("current_ema1",1.), ("historical_ema0",0.)):
            sub = folder/profile
            best_spec = (CounterfactualTrialSpec(**current_best["result"]["spec"])
                         if weight == 1. and current_best is not None else
                         with_caps(replace(base, sqp_loss_weights=(1.,0.,weight)), physical_caps(old)))
            baseline = evaluate(sub, best_spec, prepared, "original_box")
            repeat = evaluate(sub, best_spec, prepared, "original_box_repeat")
            report = dict(original=baseline["summary"], reproducibility=compare(baseline,repeat),
                original_caps_deg=[list(best_spec.sqp_subtask_stage_negative_limits_deg[0][s]) for s in range(2)],
                current_reranked_candidates=len(case["candidates"]) if weight else None,
                current_reranked_feasible=len(reranked) if weight else None,
                historical_speed_rad_s=old["velocity_rad_s"], contractions=[], perturbations=[])
            if not baseline["summary"]["qualified"]:
                report["status"] = "original_box_not_qualified_no_label_contraction"
                reports[profile] = report
                continue
            peak = result_peaks(baseline["result"])
            neg, pos = best_spec.sqp_subtask_stage_negative_limits_deg[0], best_spec.sqp_subtask_stage_positive_limits_deg[0]
            original_caps = np.array([[neg[s][i//2] if i%2 == 0 else pos[s][i//2] for i in range(6)] for s in range(2)])
            report.update(status="complete", original_caps_deg=original_caps.tolist(), peak_label_deg=peak.tolist())
            center = None
            for name, stages in (("pre_only",(0,)), ("post_only",(1,)), ("both",(0,1))):
                caps = original_caps.copy()
                for s in stages:
                    caps[s] = peak[s]
                record = evaluate(sub/"contractions", with_caps(best_spec,caps), prepared, name)
                report["contractions"].append(dict(name=name, caps_deg=caps.tolist(),
                    summary=record["summary"], **compare(baseline,record)))
                if name == "both":
                    center = record
            if weight == 1.:
                masks = baseline["result"]["evaluation"]["declared_subtask_stage_rotation_masks"][0]
                allowed = np.repeat(np.asarray(masks,dtype=bool), 2, axis=1)
                seed = int(hashlib.sha256(case["case"].encode()).hexdigest()[:8],16)
                requests = local_requests(peak,allowed,seed=seed)
                cached = {}
                for i, request in enumerate(requests):
                    key = digest(request["caps"])
                    if key not in cached:
                        cached[key] = evaluate(sub/"perturbations", with_caps(best_spec,request["caps"]), prepared, key)
                    record = cached[key]
                    report["perturbations"].append(dict(request, summary=record["summary"],
                        vs_original=compare(baseline,record), vs_contracted=compare(center,record),
                        raw_path=str((sub/"perturbations"/(key+".json")).resolve())))
                report["local_unique_queries"] = len(cached)
            reports[profile] = report
    report = dict(case=case["case"], task_id=case["task_id"], seed=case["seed"],
        nominal_sha256=nominal_hash, historical_scene_metadata_equal=(
            {k:v for k,v in old["rollout"]["counterfactual_result"]["domain_randomization"].items()
             if k != "execution_mode"} == metadata), profiles=reports, elapsed_seconds=time.monotonic()-started)
    write_json(folder/"report.json",report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--case-limit", type=int, default=5)
    args = parser.parse_args(argv)
    cases = source_cases()[:args.case_limit]
    output = args.output.resolve()
    fingerprint = code_fingerprint()
    manifest = dict(cases=cases, backend_sha256=fingerprint, script_sha256=sha(__file__),
        source_sha256=sha(SOURCE), custom_source_sha256=sha(CUSTOM), radius_deg=3.,
        primary_generator="same runtime objective: delta-q squared + nominal-action EMA release, weights1/1",
        control_generator="same backend, historical EMA weight0; contraction only",
        selection="five prespecified tasks; rerank only existing PRE candidates under current generator; fixed old POST",
        truth_scope="best observed in finite saved candidate pool; no new BO or global optimum claim",
        contraction="raw per-direction running peaks from each own fresh baseline; residuals above30 within1e-5 clipped",
        perturbations="each allowed PRE/POST signed direction +/-1,+/-3 clipped; two all-offset corners; eight joint random draws",
        replay="frozen shared PreparedNominalTrial; same public run_counterfactual_trial; zero physics; 10Hz IPOPT20",
        acceptance="complete non-table kinematic feasibility and minimum table clearance>=5mm")
    if (output/"manifest.json").exists() and read(output/"manifest.json") != manifest:
        raise ValueError("Changed experiment manifest")
    write_json(output/"manifest.json",manifest)
    started = time.monotonic()
    reports, errors = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_case,(case,str(output),fingerprint)):case for case in cases}
        for future in as_completed(jobs):
            case = jobs[future]
            try:
                reports.append(future.result())
                print(json.dumps(dict(case=case["case"],status="complete")),flush=True)
            except Exception as error:
                errors.append(dict(case=case["case"],error=repr(error)))
                print(json.dumps(errors[-1]),flush=True)
            write_json(output/"progress.json",dict(completed=len(reports),errors=errors,total=len(cases),
                elapsed_seconds=time.monotonic()-started))
    write_json(output/"summary.json",dict(complete=len(reports)==len(cases) and not errors,
        cases=sorted(reports,key=lambda r:r["case"]), errors=errors,
        elapsed_seconds=time.monotonic()-started,manifest_sha256=sha(output/"manifest.json")))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
