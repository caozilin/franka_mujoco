"""Same-state one-step acceleration ablation on the frozen coefficient-0 bank.

The public FK backend alone advances the carrier trajectory. Its pre-step
observer forks solver state and calls the SAME canonical stage-relative solve
for each coefficient. Candidate probes never advance the carrier trajectory.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from dataclasses import asdict, replace
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import mujoco
import numpy as np

from benchmark_acceleration_objective_sweep import LABELS, TASK_IDS, WEIGHTS, _digest, _dump, _json_default
from main import _worker_environment
from tasktol.control.pose import TargetPose
from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial,
    _body_subtree_ids, _robot_body_ids, _kinematic_collision_failure,
    run_counterfactual_trial,
)
from tasktol.tasks.planning.types import TaskFrame
from tasktol.tolerance.runtime import solve_stage_relative_target


SOURCE = Path("experiment_records/2026-10-16_acceleration_sweep_self_collision")


def summarize_steps(steps):
    rows = []
    for weight in WEIGHTS:
        valid = [(step, next(p for p in step["probes"] if p["weight"] == weight)) for step in steps]
        paired = [(s,p) for s,p in valid if p["valid"] and s["probes"][0]["valid"]]
        row = {"weight": weight, "attempted_steps": len(valid), "valid_steps": sum(p["valid"] for s,p in valid), "paired_steps": len(paired),
               "solver_failures": sum(not p["feasible"] for s,p in valid), "self_collisions": sum(p.get("collision") is not None for s,p in valid)}
        for metric, first_valid in (("velocity", 1), ("acceleration", 2)):
            values = np.array([p[metric] for s,p in paired])
            baseline = np.array([s["probes"][0][metric] for s,p in paired])
            row[metric+"_mean"] = float(values.mean()) if len(values) else None
            row[metric+"_baseline_mean"] = float(baseline.mean()) if len(values) else None
            row[metric+"_improved_steps"] = int(np.sum(values < baseline-1e-10))
            row[metric+"_worsened_steps"] = int(np.sum(values > baseline+1e-10))
            row[metric+"_equal_steps"] = int(np.sum(np.abs(values-baseline) <= 1e-10))
            eligible = [(s,p) for s,p in paired if s["frame"] >= first_valid]
            row[metric+"_historical_domain_mean"] = float(np.mean([p[metric] for s,p in eligible])) if eligible else None
            row[metric+"_historical_domain_baseline_mean"] = float(np.mean([s["probes"][0][metric] for s,p in eligible])) if eligible else None
            row[metric+"_historical_domain_steps"] = len(eligible)
            row[metric+"_historical_domain_improved_steps"] = sum(p[metric] < s["probes"][0][metric]-1e-10 for s,p in eligible)
            row[metric+"_historical_domain_worsened_steps"] = sum(p[metric] > s["probes"][0][metric]+1e-10 for s,p in eligible)
        for name in ("raw_delta_q_squared", "raw_acceleration_squared", "base_cost", "cost"):
            row[name+"_mean"] = float(np.mean([p[name] for s,p in paired])) if paired and name in paired[0][1] else None
        # Detect objective tradeoffs versus failures to improve the weighted NLP.
        tol = 1e-9
        row["weighted_cost_better_than_baseline_steps"] = sum(p["cost"] < s["probes"][0]["base_cost"] + weight*s["probes"][0]["raw_acceleration_squared"] - tol for s,p in paired)
        row["weighted_cost_worse_than_baseline_steps"] = sum(p["cost"] > s["probes"][0]["base_cost"] + weight*s["probes"][0]["raw_acceleration_squared"] + tol for s,p in paired)
        rows.append(row)
    return rows


class OneStepObserver:
    def __init__(self, stream=None):
        self.steps = []
        self.stream = stream
        self.expected_next_q = None
        self.maximum_replay_q_error = 0.0
        self.live_controller = None
        self.probe_data = None

    def __call__(self, context):
        live = context.controller
        handles = live.handles
        measured = context.data.qpos[handles.qpos_ids].copy()
        if self.expected_next_q is not None:
            error = float(np.max(np.abs(measured-self.expected_next_q)))
            self.maximum_replay_q_error = max(self.maximum_replay_q_error, error)
            if error > 1e-10:
                raise AssertionError("Coefficient-0 shadow changed the carrier replay")
        self.live_controller = live
        last = measured if live._xopt is None else live._xopt.copy()
        previous = last if live._previous_state is None else live._previous_state.copy()
        previous2 = previous if live._previous_state2 is None else live._previous_state2.copy()
        assert np.allclose(measured, last, atol=1e-12, rtol=0)
        assert not live.has_pending_block
        if self.probe_data is None:
            self.probe_data = mujoco.MjData(context.model)
            self.robot_bodies = _robot_body_ids(context.model, handles.spec.base_body)
            self.gripper_bodies = set().union(*(_body_subtree_ids(context.model, int(context.model.jnt_bodyid[j])) for j in handles.finger_joint_ids))
        record = {
            "frame": context.frame_index, "phase": context.phase,
            "subtask_index": context.subtask_index, "dt": context.dt,
            "last_command": last.tolist(), "previous_command": previous.tolist(),
            "previous2_command": previous2.tolist(),
            "warm_start": None if live._warm_start is None else live._warm_start.tolist(),
            "target_position": context.target.position.tolist(), "target_rotation": context.target.rotation.tolist(),
            "probes": [],
        }
        release_hash = None
        for weight in WEIGHTS:
            controller = live.fork(objective_settings=replace(live.objective_settings, squared_acceleration_weight=weight))
            tolerance = copy.deepcopy(context.tolerance)
            release = copy.deepcopy(context.release_state)
            release.rotation_for_joint = lambda q, controller=controller: controller.kinematics.evaluate(q, include_manipulability=False, include_link_points=False).rotation
            data = self.probe_data
            mujoco.mj_copyData(data, context.model, context.data)
            try:
                q, diagnostics, _, _, step = solve_stage_relative_target(
                    controller, data,
                    TargetPose(context.target.position.copy(), context.target.rotation.copy()),
                    tolerance, release, context.active_dofs.copy(),
                )
                current_hash = _digest(asdict(step))
                if release_hash is None:
                    release_hash = current_hash
                    record["frozen_release_step"] = asdict(step)
                assert release_hash == current_hash, "Probe constraints differ"
                collision = None
                if diagnostics.feasible:
                    data.qpos[handles.qpos_ids] = q
                    mujoco.mj_forward(context.model, data)
                    collision = _kinematic_collision_failure(context.model, data, self.robot_bodies, set(), self.gripper_bodies, check_table_collisions=False)
                dq = q-last
                ddq = q-2*last+previous
                raw_acc = float(ddq @ ddq)
                probe = {
                    "weight": weight, "q": q.tolist(), "feasible": bool(diagnostics.feasible),
                    "valid": bool(diagnostics.feasible and collision is None), "collision": collision,
                    "velocity": float(np.linalg.norm(dq)/context.dt),
                    "acceleration": float(np.linalg.norm(ddq)/context.dt**2),
                    "raw_delta_q_squared": float(dq @ dq), "raw_acceleration_squared": raw_acc,
                    "cost": float(diagnostics.cost), "base_cost": float(diagnostics.cost-weight*raw_acc),
                    "task_costs": diagnostics.task_costs, "status": diagnostics.status,
                    "iterations": diagnostics.iterations, "converged": bool(diagnostics.converged),
                    "position_residual": diagnostics.position_residual,
                    "rotation_residual": diagnostics.strict_rotation_residual,
                    "constraint_violation": diagnostics.effective_constraint_violation,
                }
            except (FloatingPointError, ValueError, RuntimeError) as error:
                probe = {"weight":weight, "feasible":False, "valid":False, "collision":None, "exception":repr(error)}
            record["probes"].append(probe)
        if not record["probes"][0]["valid"]:
            raise AssertionError("The coefficient-0 carrier probe failed")
        self.expected_next_q = np.asarray(record["probes"][0]["q"])
        if self.stream is not None:
            self.stream.write(json.dumps(record, default=_json_default, allow_nan=False)+"\n")
        self.steps.append(record)

    def finalize(self, result, historical_metrics):
        assert result.evaluation["trajectory_complete"]
        assert result.evaluation["physics_steps"] == 0
        assert result.evaluation["collision_scope"] == ["robot_self"]
        assert len(self.steps) == result.evaluation["planned_frames"]
        final_error = float(np.max(np.abs(self.live_controller._xopt-self.expected_next_q)))
        self.maximum_replay_q_error = max(self.maximum_replay_q_error, final_error)
        assert self.maximum_replay_q_error <= 1e-10
        # Ensure instrumentation and forks did not change the original rollout.
        for name, value in historical_metrics.items():
            actual = result.trajectory_kinematics[name]
            if value is None:
                assert actual is None
            else:
                assert np.isclose(actual, value, rtol=1e-10, atol=1e-12), (name, actual, value)
        rows = summarize_steps(self.steps)
        for metric, name in (("velocity", "mean_joint_velocity_rad_s"), ("acceleration", "mean_joint_acceleration_rad_s2")):
            assert np.isclose(rows[0][metric+"_historical_domain_mean"], historical_metrics[name], atol=1e-12, rtol=1e-10)
        return rows


def run_case(task, seed, source, output):
    started = time.monotonic()
    source, output = Path(source), Path(output)
    folder = output/"cases"/task/f"seed_{seed:02d}"
    summary_path = folder/"summary.json"
    if summary_path.exists():
        return {"task_id":task, "seed":seed, "cached":True}
    old_folder = source/"raw"/task/f"seed_{seed:02d}"
    old = json.loads((old_folder/"acc_0.json").read_text())
    nominal = json.loads((old_folder/"nominal.json").read_text())
    nominal_hash = nominal.pop("sha256")
    assert _digest(nominal) == nominal_hash == old["nominal_sha256"]
    spec = CounterfactualTrialSpec(**old["result"]["spec"])
    assert spec.sqp_squared_acceleration_weight == 0
    folder.mkdir(parents=True, exist_ok=True)
    raw_path = folder/"steps.jsonl.gz"
    temporary = raw_path.with_suffix(".gz.tmp")
    with patch("mujoco.mj_step", side_effect=AssertionError("Physics forbidden")):
        # Restore the OLD frozen plan instead of selecting a new plan using a
        # new source-cache key. The normal setup still owns DR/model creation.
        model, data, _, _, _, _ = _setup_trial(replace(spec, nominal_plan_selection_enabled=False), kinematic_only=True)
        for actual, saved in ((data.qpos, nominal["initial_qpos"]), (data.qvel, nominal["initial_qvel"]), (model.body_pos, nominal["model_body_pos"])):
            np.testing.assert_allclose(actual, saved, atol=1e-12, rtol=0)
        frames = tuple(TaskFrame(np.asarray(f["position"]), np.asarray(f["rotation"]), f["gripper_closed"], f["phase"]) for f in nominal["frames"])
        prepared = PreparedNominalTrial(model, data, spec.robot_uid, frames, nominal["domain_randomization"])
        with gzip.open(temporary, "wt") as stream:
            observer = OneStepObserver(stream)
            result = run_counterfactual_trial(spec, prepared_nominal=prepared, kinematic_step_observer=observer)
        rows = observer.finalize(result, old["result"]["trajectory_kinematics"])
    temporary.replace(raw_path)
    payload = {
        "task_id":task, "seed":seed, "nominal_sha256":nominal_hash,
        "carrier_weight":0, "carrier_reproduces_historical_metrics":True,
        "max_shadow_carrier_joint_error":observer.maximum_replay_q_error,
        "steps":len(observer.steps), "physics_steps":0, "collision_scope":["robot_self"],
        "statistics":rows, "carrier_result":result.as_dict(), "elapsed_s":time.monotonic()-started,
        "raw_sha256":hashlib.sha256(raw_path.read_bytes()).hexdigest(),
    }
    _dump(summary_path, payload)
    return {"task_id":task, "seed":seed, "steps":len(observer.steps), "elapsed_s":payload["elapsed_s"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    project = Path(__file__).resolve().parent
    fingerprint = hashlib.sha256()
    for path in [Path(__file__), *sorted((project/"tasktol").rglob("*.py"))]:
        fingerprint.update(str(path.relative_to(project)).encode())
        fingerprint.update(path.read_bytes())
    manifest = {
        "source":str(args.source.resolve()), "source_completion_sha256":hashlib.sha256((args.source/"completion.json").read_bytes()).hexdigest(),
        "source_sha256":fingerprint.hexdigest(), "tasks":TASK_IDS, "seeds":list(range(args.seeds)),
        "weights":WEIGHTS, "workers":args.workers, "carrier_weight":0,
        "protocol":"All weights fork identical live state, history, warm start, target, tolerance, release box. Only coefficient 0 advances carrier. Every endpoint checks self collision. No physics, no task-success evaluation.",
        "metrics":"velocity=norm(q_candidate-q_previous)/dt; acceleration=norm(q_candidate-2*q_previous+q_previous2)/dt²; initial history stationary. Also report historical valid sample domains (omit first 1/2 frames).",
    }
    path = args.output/"manifest.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
        raise RuntimeError("Changed manifest; use a fresh output directory")
    _dump(path, manifest)
    jobs = [(task, seed) for seed in range(args.seeds) for task in TASK_IDS]
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(run_case,task,seed,str(args.source.resolve()),str(args.output.resolve())) for task,seed in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            info = future.result()
            print(json.dumps({"cases_done":count,"total":len(jobs),**info}), flush=True)
            _dump(args.output/"progress.json", {"cases_done":count,"total":len(jobs),"elapsed_s":time.monotonic()-started})


if __name__ == "__main__":
    if os.environ.get("TASKTOL_ONE_STEP_RUNTIME") != "1":
        env = _worker_environment()
        env["TASKTOL_ONE_STEP_RUNTIME"] = "1"
        os.execve(sys.executable,[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]],env)
    main()
