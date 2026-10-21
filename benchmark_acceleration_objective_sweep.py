"""Paired acceleration-cost ablation through the shared FK execution backend.

Each worker prepares one randomized task/seed, then replays that SAME initial
state and frozen nominal plan for every coefficient. No task evaluator or
physics step is used. Failed prefixes are retained but excluded from complete
trajectory statistics. Resume requires an identical source/protocol manifest.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

# Set before importing any numerical package, including in spawned workers.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

from main import _worker_environment
from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial,
    run_counterfactual_trial,
)
from tasktol.data.task_sets import training_tasks
from tasktol.tasks.planning.types import PlanningInfeasibleError
from tasktol.tolerance.context import declared_stage_rotation_masks

TASK_IDS = (
    "geometry_plate_ball",
    "geometry_plate_cylinder_upright_stable",
    "geometry_plate_cylinder_lying_stable",
    "cylinder_to_narrow_box",
    "box_to_narrow_box",
)
LABELS = dict(zip(TASK_IDS, ("球到浅盘", "圆柱竖直到浅盘平稳", "圆柱水平到浅盘平稳", "圆柱水平到窄盒子", "长方体水平到窄盒子")))
WEIGHTS = (0.0, 0.1, 1.0, 10.0, 100.0)
METRICS = (
    "mean_joint_velocity_rad_s", "mean_joint_acceleration_rad_s2",
    "mean_manipulability", "minimum_sigma_min_full",
)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _dump(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default, allow_nan=False) + "\n")
    temporary.replace(path)


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=_json_default, allow_nan=False).encode()).hexdigest()


def _task_map():
    return {task.task_id: (scene, task) for scene, task in training_tasks() if task.task_id in TASK_IDS}


def _base_spec(task_id, seed):
    scene, task = _task_map()[task_id]
    return CounterfactualTrialSpec(
        scene=scene.runtime_scene, task=task.runtime_task, seed=seed,
        environment_seed=seed, environment_randomization_probability=1.0,
        angle_deg=0, maximum_frames=10000,
        execution_mode="kinematic", controller_mode="sqp_release",
        kinematic_check_table_collisions=False,
        sqp_symmetric_limits_deg=(30.0, 30.0, 30.0),
        sqp_loss_profile="delta_q_squared_only", sqp_loss_weights=(1.0, 0.0, 1.0),
        sqp_max_time_s=0, ipopt_max_iterations=20,
    )


def _group_job(task_id, seed, output_root):
    folder = Path(output_root) / "raw" / task_id / f"seed_{seed:02d}"
    paths = [folder / f"acc_{weight:g}.json" for weight in WEIGHTS]
    if all(path.exists() for path in paths):
        return {"task_id": task_id, "seed": seed, "cached": True}
    started = time.monotonic()
    spec = _base_spec(task_id, seed)
    try:
        # This guard includes planning as well as every shared backend replay.
        with patch("mujoco.mj_step", side_effect=AssertionError("Physics is forbidden in this experiment")):
            model, data, _, _, executor, metadata = _setup_trial(spec, kinematic_only=True)
            masks = declared_stage_rotation_masks(model, spec.scene, spec.task, has_grasp=True)
            masks = tuple(tuple(int(axis) for axis in mask) for mask in masks)
            spec = replace(spec, sqp_stage_rotation_masks=masks)
            nominal = {
                "initial_qpos": data.qpos.copy(), "initial_qvel": data.qvel.copy(),
                "model_body_pos": model.body_pos.copy(), "frames": [asdict(frame) for frame in executor.frames],
                "domain_randomization": metadata, "stage_rotation_masks": masks,
            }
            nominal_hash = _digest(nominal)
            _dump(folder / "nominal.json", {**nominal, "sha256": nominal_hash})
            prepared = PreparedNominalTrial(model, data, spec.robot_uid, tuple(executor.frames), metadata)
            for weight, path in zip(WEIGHTS, paths, strict=True):
                if path.exists():
                    old = json.loads(path.read_text())
                    if old.get("nominal_sha256") != nominal_hash:
                        raise ValueError("Resume nominal mismatch")
                    continue
                trial_spec = replace(spec, sqp_squared_acceleration_weight=weight)
                trial_started = time.monotonic()
                try:
                    result = run_counterfactual_trial(trial_spec, prepared_nominal=prepared)
                    complete = bool(result.evaluation["trajectory_complete"])
                    record = {
                        "task_id": task_id, "seed": seed, "acceleration_weight": weight,
                        "nominal_sha256": nominal_hash, "trajectory_complete": complete,
                        "failure_kind": None if complete else (
                            "robot_self_collision" if "robot_self_collision" in result.hard_failure_reasons
                            else "optimizer_or_backend_failure"
                        ),
                        "elapsed_s": time.monotonic()-trial_started, "result": result.as_dict(),
                    }
                except Exception as error:
                    record = {
                        "task_id": task_id, "seed": seed, "acceleration_weight": weight,
                        "nominal_sha256": nominal_hash, "trajectory_complete": False,
                        "failure_kind": "runtime_exception", "error": repr(error),
                        "traceback": traceback.format_exc(), "spec": asdict(trial_spec),
                    }
                _dump(path, record)
    except Exception as error:
        # Planning failures count for all five conditions; never replace seeds.
        for weight, path in zip(WEIGHTS, paths, strict=True):
            if path.exists():
                continue
            _dump(path, {
                "task_id": task_id, "seed": seed, "acceleration_weight": weight,
                "trajectory_complete": False,
                "failure_kind": "planning_failure" if isinstance(error, PlanningInfeasibleError) else "setup_exception",
                "error": repr(error), "traceback": traceback.format_exc(),
                "context": getattr(error, "context", {}), "spec": asdict(replace(spec, sqp_squared_acceleration_weight=weight)),
            })
    records = [json.loads(path.read_text()) for path in paths]
    return {"task_id": task_id, "seed": seed, "complete": sum(r["trajectory_complete"] for r in records), "elapsed_s": time.monotonic()-started}


def _stats(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {key: None for key in ("mean", "std", "median", "q25", "q75", "min", "max")}
    return {
        "mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values)>1 else 0.0,
        "median": float(np.median(values)), "q25": float(np.quantile(values, .25)),
        "q75": float(np.quantile(values, .75)), "min": float(values.min()), "max": float(values.max()),
    }


def _metrics(record):
    return record.get("result", {}).get("trajectory_kinematics", {})


def summarize(output_root):
    root = Path(output_root)
    records = [json.loads(path.read_text()) for path in sorted((root/"raw").glob("*/seed_*/acc_*.json"))]
    rows, pairs, failures = [], [], []
    for record in records:
        if not record["trajectory_complete"]:
            result = record.get("result", {})
            failures.append({
                "task_id": record["task_id"], "seed": record["seed"], "acceleration_weight": record["acceleration_weight"],
                "failure_kind": record["failure_kind"], "error": record.get("error"),
                "reasons": result.get("hard_failure_reasons", []),
                "details": result.get("evaluation", {}).get("hard_failure_details", []),
                "executed_frames": result.get("evaluation", {}).get("executed_frames", 0),
                "planned_frames": result.get("evaluation", {}).get("planned_frames"),
                "prefix_metrics": _metrics(record),
            })
    for task_id in (*TASK_IDS, "overall"):
        subset = [r for r in records if task_id == "overall" or r["task_id"] == task_id]
        lookup = {(r["task_id"], r["seed"], r["acceleration_weight"]): r for r in subset}
        common = sorted({(r["task_id"], r["seed"]) for r in subset if all(lookup.get((r["task_id"], r["seed"], w), {}).get("trajectory_complete", False) for w in WEIGHTS)})
        for weight in WEIGHTS:
            selected = [r for r in subset if r["acceleration_weight"] == weight]
            complete = [r for r in selected if r["trajectory_complete"]]
            row = {"task_id": task_id, "acceleration_weight": weight, "attempted": len(selected), "complete": len(complete), "failed": len(selected)-len(complete)}
            for metric in METRICS:
                for stat, value in _stats([_metrics(r)[metric] for r in complete]).items():
                    row[f"{metric}_{stat}"] = value
            rows.append(row)
            pair = {"task_id": task_id, "acceleration_weight": weight, "common_complete_seeds": len(common)}
            for metric in METRICS:
                baseline = np.array([_metrics(lookup[(t,s,0.0)])[metric] for t,s in common])
                values = np.array([_metrics(lookup[(t,s,weight)])[metric] for t,s in common])
                pair[f"{metric}_mean"] = float(values.mean()) if len(values) else None
                pair[f"{metric}_baseline_mean"] = float(baseline.mean()) if len(values) else None
                pair[f"{metric}_mean_delta"] = float((values-baseline).mean()) if len(values) else None
                pair[f"{metric}_change_percent"] = float(100*(values.mean()/baseline.mean()-1)) if len(values) and baseline.mean() != 0 else None
            pairs.append(pair)
    _dump(root/"summary.json", {"records": len(records), "statistics": rows, "paired_common_cohort": pairs})
    _dump(root/"failures.json", failures)
    for name, data in (("summary.csv", rows), ("paired_common_cohort.csv", pairs)):
        with (root/name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    lines = ["# 加速度目标系数消融", "", f"已有记录：{len(records)}；完整轨迹：{sum(r['trajectory_complete'] for r in records)}；失败：{len(failures)}。", "", "目标：Δq² + λ‖qₖ−2qₖ₋₁+qₖ₋₂‖² + EMA release，Δq² 与 EMA 权重均为 1。", "", "10 Hz 共享 FK 闭环；无物理步进，无任务成功判定。保留机械臂本体几何碰撞拒绝，关闭环境碰撞拒绝；本体碰撞与求解失败分开记录。域随机化开启；同任务同 seed 的五组共用冻结名义轨迹与初态。30° 仅用于任务声明可释放轴，Grasp/Release 严格约束。IPOPT 每帧最多 20 次迭代，关闭实时超时。", "", "速度和加速度是逐帧关节向量 L2 范数的时间均值（rad/s、rad/s²）；mY 为项目定义的 Yoshikawa 可操作度时间均值；σmin 为原始完整 6×7 雅可比的最小奇异值再取全轨迹最小值。每条完整轨迹等权，失败前缀不混入均值；未执行 seed 不补采。", ""]
    fmt = lambda v: "—" if v is None else f"{v:.6f}"
    for task_id in (*TASK_IDS, "overall"):
        lines += [f"## {LABELS.get(task_id, '整体（各完整轨迹等权）')}", "", "| 加速度系数 | 完整/已测 | 求解/规划/本体碰撞失败 | 速度均值 | 加速度均值 | mY均值 | 全轨迹最小σ均值 |", "|---|---:|---:|---:|---:|---:|---:|"]
        for row in rows:
            if row["task_id"] == task_id:
                lines.append(f"| {row['acceleration_weight']:g} | {row['complete']}/{row['attempted']} | {row['failed']} | " + " | ".join(fmt(row[m+"_mean"]) for m in METRICS) + " |")
        lines += ["", "五组全部完整的同 seed 交集（用于排除失败样本选择差异）：", "", "| 系数 | 成对样本数 | 速度变化% | 加速度变化% | mY变化% | 最小σ变化% |", "|---|---:|---:|---:|---:|---:|"]
        for pair in pairs:
            if pair["task_id"] == task_id:
                lines.append(f"| {pair['acceleration_weight']:g} | {pair['common_complete_seeds']} | " + " | ".join(fmt(pair[m+"_change_percent"]) for m in METRICS) + " |")
        lines.append("")
    lines += ["原始配置、每帧求解状态、失败帧与残差见 raw/；失败前缀与原因见 failures.json；完整分布统计见 summary.csv；公平交集比较见 paired_common_cohort.csv。", ""]
    (root/"report.md").write_text("\n".join(lines))
    return {"records": len(records), "complete": sum(r["trajectory_complete"] for r in records), "failures": len(failures)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--tasks", nargs="+", choices=TASK_IDS, default=TASK_IDS)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.summarize_only:
        print(json.dumps(summarize(args.output)), flush=True)
        return
    if args.seeds < 1 or args.workers < 1:
        parser.error("seeds/workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for path in [Path(__file__), *sorted((root/"tasktol").rglob("*.py"))]:
        source_hash.update(str(path.relative_to(root)).encode())
        source_hash.update(path.read_bytes())
    protocol = {
        "source_sha256": source_hash.hexdigest(), "tasks": args.tasks, "seeds": list(range(args.seeds)),
        "weights": WEIGHTS, "workers": args.workers, "metrics": METRICS,
        "base_specs": {task: asdict(_base_spec(task, 0)) for task in args.tasks},
        "pairing": "one prepared nominal and initial state per task/seed; clone for all weights",
        "failure_policy": "retain every seed, no replacement, complete trajectories only in primary statistics",
    }
    manifest = args.output/"manifest.json"
    normalized = json.loads(json.dumps(protocol))
    if manifest.exists() and json.loads(manifest.read_text()) != normalized:
        raise RuntimeError("Existing output protocol/source differs; choose a new output directory")
    _dump(manifest, protocol)
    jobs = [(task, seed) for seed in range(args.seeds) for task in args.tasks]
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(_group_job, task, seed, str(args.output.resolve())) for task, seed in jobs]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            print(json.dumps({"groups_done": index, "groups_total": len(jobs), **result}, ensure_ascii=False), flush=True)
            _dump(args.output/"progress.json", {"groups_done": index, "groups_total": len(jobs), "elapsed_s": time.monotonic()-started})
    print(json.dumps(summarize(args.output)), flush=True)


if __name__ == "__main__":
    if os.environ.get("TASKTOL_ACCEL_RUNTIME") != "1":
        environment = _worker_environment()
        environment["TASKTOL_ACCEL_RUNTIME"] = "1"
        os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], environment)
    main()
