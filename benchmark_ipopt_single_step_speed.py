"""Paired single-step speed regression using the maintained preset runner.

No rollout or physics implementation lives here. Baseline methods are loaded
from the pre-change source snapshot; both variants use _run_condition and the
same PresetSimulationBackend, planner, evaluator, and tolerance runtime.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from benchmark_geometry_metric_diagnostics import _run_condition
from tasktol.control.ipopt import IpoptIK, IpoptSettings
from tasktol.control.task_space.kinematics import RobotKinematics
from tasktol.control.task_space.objective import ObjectiveSettings, TaskObjective
from tasktol.data.task_sets import training_tasks
from tasktol.simulation.preset_runtime import PresetSimulationBackend
from tasktol.tolerance.frame import TOLERANCE_FRAME_MODES


ROOT = Path(__file__).resolve().parent
RECORD = ROOT / "experiment_records/2026-10-24_ipopt_single_step_optimization"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def load_baseline(name, package, record=RECORD):
    record = Path(record).resolve()
    identity = hashlib.sha256(str(record).encode()).hexdigest()[:12]
    module_name = f"{package}._speed_baseline_{identity}_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = record / "baseline" / f"{name}.py"
    sources = {"kinematics": "tasktol/control/task_space/kinematics.py",
               "controller": "tasktol/control/ipopt/controller.py",
               "objective": "tasktol/control/task_space/objective.py"}
    manifest = json.loads((record / "baseline_manifest.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[sources[name]]:
        raise ValueError(f"Baseline source hash mismatch: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def baseline_methods(record=RECORD):
    """Restore all snapshotted methods, including helpers called by solve."""
    with ExitStack() as stack:
        for name, package, cls in (
            ("kinematics", "tasktol.control.task_space", RobotKinematics),
            ("objective", "tasktol.control.task_space", TaskObjective),
            ("controller", "tasktol.control.ipopt", IpoptIK),
        ):
            if not (Path(record) / "baseline" / f"{name}.py").exists():
                continue
            module = load_baseline(name, package, record)
            for attribute, value in vars(getattr(module, cls.__name__)).items():
                if inspect.isfunction(value) or isinstance(value, (staticmethod, classmethod, property)):
                    stack.enter_context(patch.object(cls, attribute, value, create=True))
        yield


def stats(values):
    a = np.asarray(values, dtype=float)
    return dict(count=len(a), mean=float(a.mean()) if len(a) else 0.,
        p50=float(np.percentile(a, 50)) if len(a) else 0.,
        p95=float(np.percentile(a, 95)) if len(a) else 0.,
        p99=float(np.percentile(a, 99)) if len(a) else 0.,
        max=float(a.max()) if len(a) else 0.)


def frame_arrays(frames):
    return {
        "q_command": np.asarray([f["optimizer"]["joint_target_rad"] for f in frames]),
        "q_measured": np.asarray([f["joint_state"]["position_rad"] for f in frames]),
        "dq_measured": np.asarray([f["joint_state"]["velocity_rad_s"] for f in frames]),
        "ee_position": np.asarray([f["ee_state"]["position_m"] for f in frames]),
        "ee_rotation_vector": np.asarray([f["ee_state"]["rotation_vector_base_rad"] for f in frames]),
        "nominal_position": np.asarray([f["vla_nominal_target_pose"]["position_m"] for f in frames]),
        "nominal_rotation_vector": np.asarray([f["vla_nominal_target_pose"]["rotation_vector_base_rad"] for f in frames]),
        "actions": np.asarray([f["action"] for f in frames]),
        "cost": np.asarray([f["optimizer"]["cost"] for f in frames]),
        "iterations": np.asarray([f["optimizer"]["iterations"] for f in frames]),
        "publishable": np.asarray([f["optimizer"]["publishable"] for f in frames]),
        "position_residual": np.asarray([f["optimizer"]["position_residual"] for f in frames]),
        "rotation_residual": np.asarray([f["optimizer"]["strict_rotation_residual"] for f in frames]),
        "constraint_violation": np.asarray([f["optimizer"]["effective_constraint_violation"] for f in frames]),
        "ema": np.asarray([f["tolerance"].get("nominal_action_ema", [0.] * 3) for f in frames]),
        "release": np.asarray([f["tolerance"].get("optimizer_release_error_rad", [0.] * 3) for f in frames]),
    }


def require_available_variant(variant, baseline_record):
    if variant == "optimized" and (Path(baseline_record) / "WITHDRAWN.json").exists():
        raise RuntimeError("This candidate was withdrawn; the maintained code must not be relabeled as the archived optimized candidate.")


def run_one(scene, task, seed, condition, variant, budget, output, *, ema_weight=10., physics_digest=False,
            frame_mode="stage_endpoint", baseline_record=RECORD):
    require_available_variant(variant, baseline_record)
    output.mkdir(parents=True, exist_ok=True)
    row = dict(task_id=task.task_id, scene=scene.runtime_scene, task=task.runtime_task,
               seed=seed, condition=condition, variant=variant, budget=budget,
               ema_weight=ema_weight, tolerance_frame_mode=frame_mode,
               baseline_record=str(Path(baseline_record).resolve()))
    measured = []
    ema_calls, ema_ns, ema_nonzero = 0, 0, 0
    active = {}
    physics_hash = hashlib.sha256()
    physics_steps = 0
    # A stopped run may leave the environment's exclusive output directory.
    # Preserve it and use a fresh attempt directory when resuming.
    backend_output = output / "backend"
    attempt = 1
    while backend_output.exists():
        backend_output = output / f"backend_attempt_{attempt}"
        attempt += 1
    row["backend_output"] = str(backend_output)

    def observe_initial(environment, policy_step):
        if not active:
            active.update(controller=environment.ik, kinematics=environment.ik.kinematics,
                          environment=environment)
            row["initial_qpos"] = environment.data.qpos.tolist()
            row["initial_qvel"] = environment.data.qvel.tolist()
            row["physics_dt"] = float(environment.model.opt.timestep)
        return policy_step

    def observe_trajectory(frames):
        arrays = frame_arrays(frames)
        np.savez_compressed(output / "trace.npz", **arrays)
        row["statuses"] = [f["optimizer"]["status"] for f in frames]
        row["phases"] = [f["phase"] for f in frames]
        row["subtasks"] = [f["subtask_index"] for f in frames]
        row["ema_nonzero_frames"] = int(np.sum(np.any(arrays["ema"] > 0., axis=1)))
        row["positive_ema_cost_frames"] = sum(any(
            name.endswith("_ema_release") and value > 0.
            for name, value in f["optimizer"]["task_costs"].items()) for f in frames)

    with ExitStack() as stack:
        if variant == "baseline":
            stack.enter_context(baseline_methods(baseline_record))
        solve = IpoptIK.solve
        ema_loss = TaskObjective._ema_release_loss
        physics_step = PresetSimulationBackend.step_physics

        def hashed_physics_step(self, *args, **kwargs):
            nonlocal physics_steps
            result = physics_step(self, *args, **kwargs)
            environment = active.get("environment")
            if environment is not None and self is environment.simulation_backend:
                for field in ("qpos", "qvel", "qacc", "act", "ctrl", "qfrc_applied"):
                    physics_hash.update(np.ascontiguousarray(getattr(self.data, field)).tobytes())
                physics_hash.update(np.asarray(self.data.time).tobytes())
                physics_steps += 1
            return result

        def timed_solve(self, *args, **kwargs):
            started = time.perf_counter_ns()
            result = solve(self, *args, **kwargs)
            if self is active.get("controller"):
                measured.append((time.perf_counter_ns() - started) / 1e6)
            return result

        def timed_ema(self, *args, **kwargs):
            nonlocal ema_calls, ema_ns, ema_nonzero
            if self.kinematics is not active.get("kinematics"):
                return ema_loss(self, *args, **kwargs)
            started = time.perf_counter_ns()
            result = ema_loss(self, *args, **kwargs)
            ema_ns += time.perf_counter_ns() - started
            ema_calls += 1
            ema_nonzero += int(result[0] != 0.)
            return result

        stack.enter_context(patch.object(IpoptIK, "solve", timed_solve))
        stack.enter_context(patch.object(TaskObjective, "_ema_release_loss", timed_ema))
        if physics_digest:
            stack.enter_context(patch.object(PresetSimulationBackend, "step_physics", hashed_physics_step))
        started = time.perf_counter()
        try:
            row["result"] = _run_condition(
                scene.scene_id, scene.runtime_scene, task.task_id, task.runtime_task,
                task.instructions[0], seed, condition, backend_output,
                objective_settings_override=ObjectiveSettings.delta_q_squared_conditioning_safeguard(
                    ema_release_loss_weight=ema_weight),
                ipopt_settings=IpoptSettings(max_cpu_time_s=0.095 if budget == "production" else 1e6),
                preset_horizon=1, record_media=False, environment_randomization=False,
                tolerance_frame_mode=frame_mode,
                trajectory_observer=observe_trajectory, policy_step_transform=observe_initial)
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
        row["episode_wall_s"] = time.perf_counter() - started
    row["controller_wall_ms"] = stats(measured)
    row["physics_state_digest"] = (dict(steps=physics_steps, sha256=physics_hash.hexdigest())
                                   if physics_digest else None)
    row["controller_wall_samples_ms"] = measured
    row["ema_scalar_profile"] = dict(calls=ema_calls, nonzero_calls=ema_nonzero,
        total_ms=ema_ns / 1e6,
        fraction_of_controller_time=(ema_ns / 1e6 / sum(measured)) if sum(measured) else 0.)
    write_json(output / "result.json", row)
    return row


def compare_pair(folder):
    folder = folder.resolve()
    paths = [folder / v / "result.json" for v in ("baseline", "optimized")]
    if not all(p.exists() for p in paths):
        return None
    old, new = [json.loads(p.read_text()) for p in paths]
    pair = dict(task_id=old["task_id"], seed=old["seed"], condition=old["condition"],
                budget=old["budget"], folder=str(folder.relative_to(ROOT))
                if folder.is_relative_to(ROOT) else str(folder))
    pair["errors"] = [v.get("error") for v in (old, new)]
    if any(pair["errors"]):
        return pair
    pair["same_initial_state"] = (old["initial_qpos"] == new["initial_qpos"]
                                  and old["initial_qvel"] == new["initial_qvel"])
    pair["same_success"] = old["result"]["task_success"] == new["result"]["task_success"]
    pair["same_multirate_metrics"] = old["result"]["trajectory_metric_domains"] == new["result"]["trajectory_metric_domains"]
    pair["same_task_evaluation"] = old["result"]["task_evaluation"] == new["result"]["task_evaluation"]
    pair["same_physics_digest"] = (old["physics_state_digest"] == new["physics_state_digest"]
                                   if old.get("physics_state_digest") and new.get("physics_state_digest") else None)
    pair["physics_steps"] = [v.get("physics_state_digest", {}).get("steps", 0)
                             if v.get("physics_state_digest") else 0 for v in (old, new)]
    pair["success"] = [v["result"]["task_success"] for v in (old, new)]
    pair["frames"] = [v["result"]["frames"] for v in (old, new)]
    pair["same_statuses"] = old["statuses"] == new["statuses"]
    pair["same_phases"] = old["phases"] == new["phases"] and old["subtasks"] == new["subtasks"]
    pair["executor_finished"] = [v["result"]["executor_finished"] for v in (old, new)]
    pair["rejected"] = [v["result"]["optimizer_rejected_frames"] for v in (old, new)]
    pair["controller_p50_ms"] = [v["controller_wall_ms"]["p50"] for v in (old, new)]
    pair["controller_p95_ms"] = [v["controller_wall_ms"]["p95"] for v in (old, new)]
    pair["speedup_p50"] = pair["controller_p50_ms"][0] / pair["controller_p50_ms"][1]
    pair["ema_positive_cost_frames"] = [v["positive_ema_cost_frames"] for v in (old, new)]
    pair["ema_scalar_fraction"] = [v["ema_scalar_profile"]["fraction_of_controller_time"] for v in (old, new)]
    with np.load(folder / "baseline/trace.npz") as a, np.load(folder / "optimized/trace.npz") as b:
        pair["max_absolute_difference"] = {
            key: (float(np.max(np.abs(a[key].astype(float) - b[key].astype(float))))
                  if a[key].shape == b[key].shape and a[key].size else None)
            for key in a.files}
    write_json(folder / "comparison.json", pair)
    return pair


def summarize(output):
    """Keep task failures and truncated trajectories in paired regression stats."""
    pairs = []
    for folder in sorted(output.glob("*/*/seed_*/*")):
        if folder.is_dir():
            pair = compare_pair(folder)
            if pair is not None:
                pairs.append(pair)
    groups = []
    for budget, condition in sorted({(p["budget"], p["condition"]) for p in pairs}):
        selected = [p for p in pairs if p["budget"] == budget and p["condition"] == condition]
        valid = [p for p in selected if not any(p["errors"])]
        raw = [[json.loads((ROOT / p["folder"] / variant / "result.json").read_text())
                for p in valid] for variant in ("baseline", "optimized")]
        timing = [stats([v for r in rows for v in r["controller_wall_samples_ms"]]) for rows in raw]
        exact = [p for p in valid if p["same_initial_state"] and p["same_statuses"]
                 and p["same_phases"] and p["frames"][0] == p["frames"][1]
                 and all(v == 0. for v in p["max_absolute_difference"].values())]
        groups.append(dict(budget=budget, condition=condition, pairs=len(selected),
            errors=len(selected) - len(valid), numeric_exact_pairs=len(exact),
            successes=[sum(p["success"][i] for p in valid) for i in (0, 1)],
            success_regressions=sum(p["success"] == [True, False] for p in valid),
            success_improvements=sum(p["success"] == [False, True] for p in valid),
            baseline_failure_pairs=[p["task_id"] + ":" + str(p["seed"])
                                    for p in valid if not p["success"][0]],
            same_task_evaluation=sum(p["same_task_evaluation"] for p in valid),
            same_multirate_metrics=sum(p["same_multirate_metrics"] for p in valid),
            same_physics_digest=sum(p["same_physics_digest"] is True for p in valid),
            controller_wall_ms=timing,
            pooled_p50_speedup=timing[0]["p50"] / timing[1]["p50"] if valid else None,
            median_paired_speedup=float(np.median([p["speedup_p50"] for p in valid])) if valid else None,
            ema_scalar_fraction=[sum(r["ema_scalar_profile"]["total_ms"] for r in rows)
                / max(sum(sum(r["controller_wall_samples_ms"]) for r in rows), 1e-30)
                for rows in raw],
            positive_ema_cost_frames=[sum(r["positive_ema_cost_frames"] for r in rows) for rows in raw],
            frames=[sum(p["frames"][i] for p in valid) for i in (0, 1)]))
    tolerance = []
    for strict in pairs:
        if strict["condition"] != "strict" or any(strict["errors"]):
            continue
        folder = ROOT / strict["folder"]
        opened = folder.parent / "release_30deg"
        if not (opened / "comparison.json").exists():
            continue
        release = json.loads((opened / "comparison.json").read_text())
        if any(release["errors"]):
            continue
        row = dict(task_id=strict["task_id"], seed=strict["seed"], budget=strict["budget"])
        for variant in ("baseline", "optimized"):
            a = json.loads((folder / variant / "result.json").read_text())
            b = json.loads((opened / variant / "result.json").read_text())
            with np.load(folder / variant / "trace.npz") as x, np.load(opened / variant / "trace.npz") as y:
                delta = (float(np.max(np.abs(x["q_command"] - y["q_command"])))
                         if x["q_command"].shape == y["q_command"].shape else None)
            row[variant] = dict(success_strict=a["result"]["task_success"],
                success_release=b["result"]["task_success"], max_command_difference_rad=delta,
                frames=[a["result"]["frames"], b["result"]["frames"]],
                rejection_counts=[a["result"]["optimizer_rejected_frames"], b["result"]["optimizer_rejected_frames"]],
                termination=[a["result"]["termination_reason"], b["result"]["termination_reason"]],
                controller_p50_ms=[a["controller_wall_ms"]["p50"], b["controller_wall_ms"]["p50"]],
                standard_metrics=[a["result"]["standard_metrics"], b["result"]["standard_metrics"]])
        tolerance.append(row)
    write_json(output / "summary.json", dict(groups=groups, pairs=pairs, tolerance_effect=tolerance))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--budget", choices=("matched_iterations", "production"), default="matched_iterations")
    parser.add_argument("--output", type=Path, default=RECORD / "rollouts")
    parser.add_argument("--baseline-record", type=Path, default=RECORD)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--ema-weight", type=float, default=10.)
    parser.add_argument("--condition", action="append", choices=("strict", "release_30deg"))
    parser.add_argument("--variant", action="append", choices=("baseline", "optimized"))
    parser.add_argument("--physics-digest", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--frame-mode", choices=sorted(TOLERANCE_FRAME_MODES), default="stage_endpoint")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.summarize_only:
        print(json.dumps(summarize(args.output), ensure_ascii=False, indent=2))
        return
    for variant in args.variant or ("baseline", "optimized"):
        require_available_variant(variant, args.baseline_record)
    tasks = [(s, t) for s, t in training_tasks() if not args.task_id or t.task_id in args.task_id]
    if args.task_id and set(args.task_id) - {t.task_id for _, t in tasks}:
        parser.error("Unknown training task id")
    source_files = ("tasktol/control/task_space/kinematics.py", "tasktol/control/ipopt/controller.py",
                "tasktol/control/task_space/objective.py", "benchmark_geometry_metric_diagnostics.py")
    write_json(args.output / args.budget / "manifest.json", dict(
        tasks=[t.task_id for _, t in tasks], seeds=args.seeds,
        objective="delta_q_squared_ema_release", ema_weight=args.ema_weight, horizon=1,
        tolerance_conditions=args.condition or ["strict", "release_30deg"], randomization=False,
        tolerance_frame_mode=args.frame_mode, physics_digest=args.physics_digest,
        backend="PresetSimulationBackend via maintained _run_condition",
        baseline_record=str(args.baseline_record.resolve()),
        source_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in source_files}))
    pairs = []
    for index, (scene, task) in enumerate(tasks):
        for seed in args.seeds:
            for condition in args.condition or ("strict", "release_30deg"):
                folder = args.output / args.budget / task.task_id / f"seed_{seed}" / condition
                variants = ("baseline", "optimized") if (index + seed) % 2 == 0 else ("optimized", "baseline")
                for variant in variants:
                    if args.variant and variant not in args.variant:
                        continue
                    previous = folder / variant / "result.json"
                    if previous.exists():
                        saved = json.loads(previous.read_text())
                        if (saved.get("ema_weight", 10.) != args.ema_weight
                            or saved.get("tolerance_frame_mode", "stage_endpoint") != args.frame_mode
                            or saved.get("baseline_record", str(RECORD)) != str(args.baseline_record.resolve())):
                            raise ValueError(f"Experiment configuration differs at {previous}; use a separate --output")
                        if args.physics_digest and not saved.get("physics_state_digest") and not saved.get("error"):
                            raise ValueError(f"Physics digest was not recorded at {previous}; use a separate --output")
                    retry = (args.retry_errors and previous.exists()
                             and json.loads(previous.read_text()).get("error"))
                    if not previous.exists() or retry:
                        row = run_one(scene, task, seed, condition, variant, args.budget,
                                      folder / variant, ema_weight=args.ema_weight,
                                      physics_digest=args.physics_digest, frame_mode=args.frame_mode,
                                      baseline_record=args.baseline_record)
                        print(task.task_id, seed, condition, variant,
                              row.get("error", f"{row['controller_wall_ms']['p50']:.2f} ms"), flush=True)
                pair = compare_pair(folder)
                if pair is not None:
                    pairs.append(pair)
                write_json(args.output / args.budget / "comparisons.json", pairs)
    summarize(args.output)


if __name__ == "__main__":
    main()
