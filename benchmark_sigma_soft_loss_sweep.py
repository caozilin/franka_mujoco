"""Paired A/B sigma soft-loss sweep on frozen historical task/seed cohorts.

Only the public counterfactual FK backend advances the robot. This scheduler
freezes one nominal plan per case, retains failures, and guards against physics.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tarfile
import time
import traceback
from unittest.mock import patch

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

from main import _worker_environment
from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial, run_counterfactual_trial,
)

SOURCE = Path("analysis_results/full30_low_sigma_normalized_1958_20261016/top50.json")
STANDARD_SOURCE = Path("experiment_records/2026-10-16_acceleration_sweep_self_collision")
WEIGHTS = (0.0001, 0.001, 0.01, 0.1, 1.0)
PROFILES = {
    "A": "delta_q_squared_sigma_min_squared_hinge",
    "B": "delta_q_squared_sigma_min_reciprocal_squared_hinge",
}
CONDITIONS = (("baseline", 0.0), *((kind, w) for w in WEIGHTS for kind in PROFILES))
METRICS = (
    "mean_joint_velocity_rad_s", "mean_joint_acceleration_rad_s2",
    "mean_manipulability", "minimum_sigma_min_velocity_normalized",
)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def dump(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                   default=_json_default, allow_nan=False) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=_json_default,
                                    allow_nan=False).encode()).hexdigest()


def source_files():
    root = Path(__file__).resolve().parent
    return [Path(__file__).resolve(), root / "main.py", *sorted((root / "tasktol").rglob("*.py"))]


def fingerprint():
    root = Path(__file__).resolve().parent
    return digest({str(p.relative_to(root)): sha(p) for p in source_files()})


def condition_name(kind, weight):
    return "baseline" if kind == "baseline" else f"{kind}_{weight:.4f}"


def load_points(cohort):
    if cohort == "low_sigma_top50":
        points = read(SOURCE)["points"]
        assert len(points) == 50
        return points, SOURCE
    if cohort != "standard_five_tasks":
        raise ValueError("Unknown cohort")
    manifest = read(STANDARD_SOURCE/"manifest.json")
    completion = read(STANDARD_SOURCE/"completion.json")
    assert completion["complete"] and completion["manifest_sha256"] == sha(STANDARD_SOURCE/"manifest.json")
    assert manifest["seeds"] == list(range(50)) and len(manifest["tasks"]) == 5
    points = []
    for seed in manifest["seeds"]:
        for task in manifest["tasks"]:
            folder = STANDARD_SOURCE/"raw"/task/f"seed_{seed:02d}"
            path = folder/"acc_0.json"
            assert completion["raw_file_sha256"][str(path.relative_to(STANDARD_SOURCE))] == sha(path)
            nominal_path = folder/"nominal.json"
            assert completion["raw_file_sha256"][str(nominal_path.relative_to(STANDARD_SOURCE))] == sha(nominal_path)
            points.append(dict(task_id=task, seed=seed, rank=len(points)+1,
                reference_format="acceleration_sweep", raw_trial_path=str(path.resolve()),
                raw_trial_sha256=sha(path), nominal_path=str(nominal_path.resolve()),
                nominal_file_sha256=sha(nominal_path)))
    return points, STANDARD_SOURCE/"manifest.json"


def original_result(point):
    raw = read(point["raw_trial_path"])
    return raw["result"] if point.get("reference_format") == "acceleration_sweep" else raw["rollout"]["counterfactual_result"]


def base_spec(point):
    raw = original_result(point)
    spec = CounterfactualTrialSpec(**raw["spec"])
    ema_weight = 1.0 if point.get("reference_format") == "acceleration_sweep" else 0.0
    if (spec.execution_mode != "kinematic" or spec.environment_seed != point["seed"]
            or spec.seed != point["seed"] or spec.environment_randomization_probability != 1
            or spec.sqp_loss_weights != [1.0, 0.0, ema_weight]
            or spec.sqp_loss_profile != "delta_q_squared_only"
            or (ema_weight == 0 and not spec.kinematic_continue_after_table_contact)
            or (ema_weight == 1 and spec.kinematic_check_table_collisions)):
        raise ValueError("Historical cohort protocol differs")
    return replace(spec, sqp_loss_weights=(1.0, 0.0, ema_weight),
                   sqp_squared_acceleration_weight=0.0,
                   sqp_sigma_min_warning_threshold=1.0,
                   sqp_sigma_min_reciprocal_epsilon=0.001)


def condition_spec(spec, kind, weight):
    return replace(spec, sqp_loss_profile=("delta_q_squared_only" if kind == "baseline" else PROFILES[kind]),
                   sqp_loss_weights=(1.0, weight, spec.sqp_loss_weights[2]))


def verify_baseline(point, result):
    old = original_result(point)
    if not result["evaluation"]["trajectory_complete"]:
        raise ValueError("Historical complete baseline did not complete")
    # Exact equality catches a changed plan, scene, objective, or execution path.
    for key, value in old["trajectory_kinematics"].items():
        if result["trajectory_kinematics"].get(key) != value:
            raise ValueError(f"Historical baseline changed: {key}: {value} -> {result['trajectory_kinematics'].get(key)}")
    for key in ("executed_frames", "planned_frames", "optimizer_statuses",
                "sqp_subtask_stage_release_extrema_deg", "robot_table_clearance"):
        if result["evaluation"].get(key) != old["evaluation"].get(key):
            raise ValueError(f"Historical baseline changed: evaluation.{key}")
    if result["domain_randomization"] != old["domain_randomization"]:
        raise ValueError("Historical randomized scene or nominal plan changed")


def group_job(point, output, code_sha, conditions=CONDITIONS):
    if fingerprint() != code_sha or sha(point["raw_trial_path"]) != point["raw_trial_sha256"]:
        raise ValueError("Experiment source changed")
    folder = Path(output) / "raw" / point["task_id"] / f"seed_{point['seed']:05d}"
    spec = base_spec(point)
    started = time.monotonic()
    with patch("mujoco.mj_step", side_effect=AssertionError("Physics forbidden in sigma sweep")):
        model, data, _, _, executor, metadata = _setup_trial(spec, kinematic_only=True)
        if executor._pending_subtask_planners:
            raise ValueError("This frozen cohort must have a complete single-subtask plan")
        nominal = dict(initial_qpos=data.qpos.copy(), initial_qvel=data.qvel.copy(),
                       model_body_pos=model.body_pos.copy(), frames=[asdict(f) for f in executor.frames],
                       domain_randomization=metadata, base_spec=asdict(spec))
        if point.get("nominal_path"):
            assert sha(point["nominal_path"]) == point["nominal_file_sha256"]
            old_nominal = read(point["nominal_path"])
            old_hash = old_nominal.pop("sha256")
            assert digest(old_nominal) == old_hash
            # The new sigma reporting must not alter the original sampled plan.
            for key in ("initial_qpos","initial_qvel","model_body_pos","frames","domain_randomization"):
                if digest(nominal[key]) != digest(old_nominal[key]):
                    raise ValueError(f"Historical frozen nominal changed: {key}")
        nominal_hash = digest(nominal)
        nominal_path = folder / "nominal.json"
        if nominal_path.exists() and read(nominal_path)["sha256"] != nominal_hash:
            raise ValueError("Resume nominal changed")
        dump(nominal_path, dict(nominal, sha256=nominal_hash))
        prepared = PreparedNominalTrial(model, data, spec.robot_uid, tuple(executor.frames), metadata)
        for kind, weight in conditions:
            path = folder / (condition_name(kind, weight) + ".json")
            if path.exists():
                if read(path)["nominal_sha256"] != nominal_hash:
                    raise ValueError("Cached record uses another nominal")
                continue
            trial_started = time.monotonic()
            trial_spec = condition_spec(spec, kind, weight)
            record = dict(task_id=point["task_id"], seed=point["seed"], rank=point["rank"],
                          kind=kind, sigma_weight=weight, nominal_sha256=nominal_hash)
            try:
                result = run_counterfactual_trial(trial_spec, prepared_nominal=prepared).as_dict()
                evaluation = result["evaluation"]
                if evaluation["physics_steps"] != 0:
                    raise AssertionError("Unexpected physics")
                if kind == "baseline":
                    verify_baseline(point, result)
                complete = bool(evaluation["trajectory_complete"])
                reasons = result["hard_failure_reasons"]
                failure = None if complete else (
                    "robot_self_collision" if "robot_self_collision" in reasons else "optimizer_or_backend_failure")
                record.update(trajectory_complete=complete, failure_kind=failure, result=result,
                              exact_historical_baseline=(True if kind == "baseline" else None))
            except Exception as error:
                record.update(trajectory_complete=False, failure_kind="runtime_exception",
                              error=repr(error), traceback=traceback.format_exc(), spec=asdict(trial_spec))
                dump(path, record)
                # Configuration, provenance and runtime errors invalidate an experiment;
                # they are never silently interpreted as optimizer infeasibility.
                raise
            record["elapsed_s"] = time.monotonic() - trial_started
            dump(path, record)
    return dict(task_id=point["task_id"], seed=point["seed"],
                elapsed_s=time.monotonic()-started)


def stats(values):
    values = np.asarray(values, float)
    return {key: (None if not len(values) else float(function(values))) for key, function in (
        ("mean", np.mean), ("median", np.median), ("min", np.min), ("max", np.max))}


def metrics(record):
    return record["result"]["trajectory_kinematics"]


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(output):
    root = Path(output)
    manifest = read(root / "manifest.json")
    conditions = manifest.get("conditions", CONDITIONS)
    records = [read(p) for p in sorted((root / "raw").glob("*/seed_*/*.json")) if p.name != "nominal.json"]
    lookup = {(r["task_id"], r["seed"], r["kind"], r["sigma_weight"]): r for r in records}
    if len(lookup) != len(records):
        raise ValueError("Duplicate records")
    rows, paired, per_case = [], [], []
    tasks = sorted({p["task_id"] for p in manifest["points"]})
    failures = [r for r in records if not r["trajectory_complete"]]
    common = [(p["task_id"], p["seed"]) for p in manifest["points"] if all(
        lookup.get((p["task_id"], p["seed"], k, w), {}).get("trajectory_complete", False)
        for k, w in conditions)]
    for task in ["overall", *tasks]:
        subset = [r for r in records if task == "overall" or r["task_id"] == task]
        for kind, weight in conditions:
            selected = [r for r in subset if r["kind"] == kind and r["sigma_weight"] == weight]
            complete = [r for r in selected if r["trajectory_complete"]]
            row = dict(task_id=task, kind=kind, sigma_weight=weight, attempted=len(selected),
                       complete=len(complete), failed=len(selected)-len(complete))
            for metric in METRICS:
                row.update({metric+"_"+s: v for s,v in stats([metrics(r)[metric] for r in complete]).items()})
            rows.append(row)
            for scope in ("pairwise_complete", "all_conditions_complete"):
                candidates = [r for r in complete if lookup.get((r["task_id"],r["seed"],"baseline",0.0),{}).get("trajectory_complete",False)
                              and (scope == "pairwise_complete" or (r["task_id"],r["seed"]) in common)]
                pair = dict(task_id=task, scope=scope, kind=kind, sigma_weight=weight, paired_cases=len(candidates))
                for metric in METRICS:
                    b = np.array([metrics(lookup[(r["task_id"],r["seed"],"baseline",0.0)])[metric] for r in candidates])
                    c = np.array([metrics(r)[metric] for r in candidates])
                    pair[metric+"_baseline_mean"] = float(b.mean()) if len(b) else None
                    pair[metric+"_mean"] = float(c.mean()) if len(c) else None
                    pair[metric+"_change_percent"] = float(100*(c.mean()/b.mean()-1)) if len(b) and b.mean() else None
                    pair[metric+"_better"] = int(np.sum(c < b-0.0000000001) if metric in METRICS[:2] else np.sum(c > b+0.0000000001))
                paired.append(pair)
    for r in records:
        result = r.get("result", {})
        evaluation = result.get("evaluation", {})
        clearance = evaluation.get("robot_table_clearance", {}).get("distribution", {}).get("minimum_m")
        row = {key:r[key] for key in ("task_id","seed","rank","kind","sigma_weight","trajectory_complete","failure_kind")}
        row.update(executed_frames=evaluation.get("executed_frames"), planned_frames=evaluation.get("planned_frames"),
                   minimum_clearance_m=clearance, table_contact_frames=evaluation.get("table_contact_count",0))
        row.update({m: result.get("trajectory_kinematics",{}).get(m) for m in METRICS})
        per_case.append(row)
    dump(root/"summary.json",dict(records=len(records), expected=len(manifest["points"])*len(conditions),
        complete=sum(r["trajectory_complete"] for r in records), failed=len(failures),
        common_complete_cases=len(common), statistics=rows, paired=paired))
    dump(root/"failures.json",failures)
    write_csv(root/"summary.csv", rows)
    write_csv(root/"paired.csv",paired)
    write_csv(root/"per_case.csv",per_case)
    f = lambda value: "—" if value is None else f"{value:.6f}"
    ema = manifest.get("ema_weight",0)
    weights_text = "、".join(f"{w:g}" for w in manifest.get("weights",WEIGHTS))
    lines = ["# A/B 软损失闭环对比", "",
        f"记录 {len(records)}/{len(manifest['points'])*len(conditions)}；完整 {sum(r['trajectory_complete'] for r in records)}；未完成 {len(failures)}。",
        "", f"系数：{weights_text}；共用一个零基线。阈值 1，B 相对正则化参数 0.001。",
        f"目标为 ||Δq||² + {ema:g} J_EMA + λσ φ(s)，加速度目标权重为 0，保持对应历史基线设置。",
        "A=max(0,1-s)²；B=[max(0,(1-s)/(s+0.001))]²。", "",
        "10 Hz 正式共享 FK 闭环，域随机化开启，同任务同 seed 共用冻结初态和名义轨迹，无物理步进和物体交互。",
        "PRE/POST 沿用任务声明的可释放方向，每个方向 30°；其他方向与抓取/释放阶段保持原约束。",
        "本体碰撞终止；环境碰撞不截断；所有指定样本均保留。每帧 IPOPT 20 次迭代，关闭实时超时。",
        "速度与加速度为逐帧关节向量 L2 范数的时间均值；mY 为原始 Yoshikawa 时间均值；σ 为完整速度能力归一化 Jacobian 的全轨迹最小值。",
        f"失败前缀不进入完整轨迹均值；主比较按候选与零基线都完整的同任务/seed 配对，另输出所有 {len(conditions)} 条件共同完整的交集。",
        ("本样本按基线低 σ 筛选，结果适用于这批困难样本，不能解释为随机总体提升。"
         if manifest.get("cohort","low_sigma_top50") == "low_sigma_top50" else "样本为此前五任务各 seed 0–49，每条完整轨迹等权，未按低 σ 筛选。"), ""]
    for task in ["overall", *tasks]:
        lines += [f"## {task}", "", "| 函数 | 系数 | 完整/已测 | 速度 | 加速度 | mY | 最小归一化σ |", "|---|---:|---:|---:|---:|---:|---:|"]
        for row in rows:
            if row["task_id"] == task:
                lines.append(f"| {row['kind']} | {f(row['sigma_weight'])} | {row['complete']}/{row['attempted']} | " + " | ".join(f(row[m+"_mean"]) for m in METRICS) + " |")
        lines += ["", "相对于同一配对样本零基线的均值变化（速度/加速度下降更好，mY/σ上升更好）：", "",
            "| 函数 | 系数 | 配对数 | 速度% | 加速度% | mY% | 最小σ% |", "|---|---:|---:|---:|---:|---:|---:|"]
        for row in paired:
            if row["task_id"] == task and row["scope"] == "pairwise_complete" and row["kind"] != "baseline":
                lines.append(f"| {row['kind']} | {f(row['sigma_weight'])} | {row['paired_cases']} | " + " | ".join(f(row[m+"_change_percent"]) for m in METRICS) + " |")
        lines.append("")
    lines += ["失败详情见 failures.json；逐样本指标及桌面净空见 per_case.csv；配对数与改善样本数见 paired.csv。", ""]
    (root/"report.md").write_text("\n".join(lines))
    return dict(records=len(records), complete=sum(r["trajectory_complete"] for r in records), failed=len(failures))


def audit(output):
    root = Path(output)
    manifest = read(root/"manifest.json")
    conditions = manifest["conditions"]
    assert fingerprint() == manifest["source_sha256"], "Backend changed during run"
    count = frames = maximum_release = 0
    failures = Counter()
    for p in manifest["points"]:
        folder = root/"raw"/p["task_id"]/f"seed_{p['seed']:05d}"
        nominal = read(folder/"nominal.json")
        nominal_hash = nominal.pop("sha256")
        assert digest(nominal) == nominal_hash
        for kind, weight in conditions:
            r = read(folder/(condition_name(kind,weight)+".json"))
            assert r["nominal_sha256"] == nominal_hash
            assert r["failure_kind"] != "runtime_exception"
            result = r["result"]
            spec, ev = result["spec"], result["evaluation"]
            assert ev["physics_steps"] == 0 and ev["control_rate_hz"] == 10
            assert not ev["task_interaction"] and not ev["objects_considered"]
            assert "robot_self" in ev["collision_scope"]
            assert spec == json.loads(json.dumps(asdict(condition_spec(base_spec(p),kind,weight))))
            assert ev["planned_frames"] == len(nominal["frames"])
            assert ev["trajectory_complete"] == r["trajectory_complete"]
            if kind == "baseline":
                verify_baseline(p, result)
            if r["trajectory_complete"]:
                assert ev["executed_frames"] == ev["planned_frames"]
                assert all(np.isfinite(metrics(r)[m]) and metrics(r)[m]>=0 for m in METRICS)
            else:
                failures[(kind,weight,r["failure_kind"])] += 1
            for subtask in ev["sqp_subtask_stage_release_extrema_deg"]:
                for stage in ("pregrasp","postgrasp"):
                    for values in subtask[stage].values():
                        maximum_release = max(maximum_release,float(np.max(np.abs(values))))
            frames += ev["executed_frames"]
            count += 1
    assert maximum_release <= 30.00001
    assert count == len(manifest["points"])*len(conditions)
    dump(root/"completion.json", dict(complete=True, records=count, cases=len(manifest["points"]),
        physics_steps=0, recorded_frames=frames, max_release_deg=maximum_release,
        exact_historical_baselines=len(manifest["points"]), manifest_sha256=sha(root/"manifest.json"),
        summary_sha256=sha(root/"summary.json"),
        failures=[dict(kind=k,weight=w,failure=f,count=n) for (k,w,f),n in sorted(failures.items())],
        raw_sha256={str(p.relative_to(root)):sha(p) for p in sorted((root/"raw").rglob("*.json"))}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cohort", choices=("low_sigma_top50","standard_five_tasks"), default="low_sigma_top50")
    parser.add_argument("--weights", nargs="+", type=float, default=list(WEIGHTS))
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.summarize_only:
        print(summarize(args.output),flush=True)
        return
    if not 1 <= args.workers <= 10 or (args.limit is not None and args.limit < 1):
        parser.error("workers 1..10; positive optional limit")
    if any(not np.isfinite(w) or w <= 0 or float(f"{w:.4f}") != w for w in args.weights) or len(set(args.weights)) != len(args.weights):
        parser.error("weights must be distinct positive finite values with at most four decimal places")
    conditions = (("baseline",0.0),*((kind,w) for w in args.weights for kind in PROFILES))
    points, source = load_points(args.cohort)
    assert len({(p['task_id'],p['seed']) for p in points}) == len(points)
    if args.limit:
        points = points[:args.limit]
    for point in points:
        assert sha(point["raw_trial_path"]) == point["raw_trial_sha256"]
        base_spec(point)
    protocol = dict(points=points, cohort=args.cohort, source_cohort=str(source.resolve()), source_cohort_sha256=sha(source),
        source_sha256=fingerprint(), weights=args.weights, profiles=PROFILES, conditions=conditions,
        warning_threshold=1.0, reciprocal_epsilon=0.001, motion_weight=1.0,
        ema_weight=base_spec(points[0]).sqp_loss_weights[2],
        acceleration_weight=0.0, workers=args.workers, metrics=METRICS,
        policy="paired frozen nominal; original declared PRE/POST bounds; ignore environment collision rejection; self collision abort; zero physics")
    protocol = json.loads(json.dumps(protocol))
    manifest_path = args.output/"manifest.json"
    if manifest_path.exists() and read(manifest_path) != protocol:
        raise ValueError("Existing experiment protocol/source differs")
    dump(manifest_path,protocol)
    with tarfile.open(args.output/"source_snapshot.tar.gz","w:gz") as archive:
        project = Path(__file__).resolve().parent
        for path in source_files():
            archive.add(path,arcname=str(path.relative_to(project)))
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(group_job,p,str(args.output.resolve()),protocol["source_sha256"],conditions) for p in points]
        for index, future in enumerate(as_completed(futures),1):
            result = future.result()
            progress = dict(groups_done=index, groups_total=len(points), **result)
            # Each group has its own elapsed time; the overall progress is separate.
            progress["total_elapsed_s"] = time.monotonic()-started
            dump(args.output/"progress.json",progress)
            print(json.dumps(progress,ensure_ascii=False),flush=True)
    print(summarize(args.output),flush=True)
    audit(args.output)


if __name__ == "__main__":
    if os.environ.get("TASKTOL_SIGMA_SWEEP_RUNTIME") != "1":
        environment = _worker_environment()
        environment["TASKTOL_SIGMA_SWEEP_RUNTIME"] = "1"
        os.execve(sys.executable,[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]],environment)
    main()
