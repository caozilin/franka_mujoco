"""Schedule paired squared-L2 EMA ablations through the formal FK backend."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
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

from benchmark_sigma_soft_loss_sweep import dump, read, sha, digest, stats, write_csv, METRICS
from main import _worker_environment
from tasktol.counterfactual.runner import CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial, run_counterfactual_trial
from tasktol.data.task_sets import training_tasks
from tasktol.tasks.planning.types import PlanningInfeasibleError
from tasktol.tolerance.context import declared_stage_rotation_masks

TASKS = {"adjust_cylindrical_bottle": "扶圆柱瓶", "adjust_rectangular_bottle": "扶长方体瓶"}
WEIGHTS = (0.0, 1.0, 10.0, 100.0)


def base_spec(task_id, seed):
    scene, task = next((s,t) for s,t in training_tasks() if t.task_id == task_id)
    return CounterfactualTrialSpec(
        scene=scene.runtime_scene, task=task.runtime_task, seed=seed,
        environment_seed=seed, environment_randomization_probability=1.0,
        angle_deg=0, maximum_frames=10000, execution_mode="kinematic",
        controller_mode="sqp_release", kinematic_check_table_collisions=False,
        sqp_symmetric_limits_deg=(30.0,30.0,30.0),
        sqp_loss_profile="delta_q_squared_only", sqp_loss_weights=(1.0,0.0,0.0),
        sqp_squared_acceleration_weight=0, sqp_max_time_s=0, ipopt_max_iterations=20,
    )


def files():
    root = Path(__file__).resolve().parent
    return [Path(__file__).resolve(), root/"benchmark_sigma_soft_loss_sweep.py", root/"main.py",
            root/"uv.lock", *sorted((root/"tasktol").rglob("*.py"))]


def fingerprint():
    root = Path(__file__).resolve().parent
    return digest({str(p.relative_to(root)):sha(p) for p in files()})


def job(task_id, seed, output, code_hash):
    assert fingerprint() == code_hash, "Source changed during experiment"
    folder = Path(output)/"raw"/task_id/f"seed_{seed:02d}"
    spec = base_spec(task_id,seed)
    started = time.monotonic()
    with patch("mujoco.mj_step", side_effect=AssertionError("Physics forbidden in EMA L2 experiment")):
        try:
            model, data, _, _, executor, metadata = _setup_trial(spec,kinematic_only=True)
        except PlanningInfeasibleError as error:
            for weight in WEIGHTS:
                dump(folder/f"ema_{weight:g}.json",dict(task_id=task_id,seed=seed,ema_weight=weight,
                    trajectory_complete=False,failure_kind="planning_failure",error=str(error),
                    context=error.context,spec=asdict(replace(spec,sqp_loss_weights=(1,0,weight)))))
            return dict(task_id=task_id,seed=seed,complete=0,elapsed_s=time.monotonic()-started)
        if executor._pending_subtask_planners:
            raise ValueError("Paired experiment requires a complete frozen nominal plan")
        masks = tuple(tuple(int(v) for v in m) for m in declared_stage_rotation_masks(model,spec.scene,spec.task,has_grasp=True))
        spec = replace(spec,sqp_stage_rotation_masks=masks)
        nominal = dict(initial_qpos=data.qpos.copy(),initial_qvel=data.qvel.copy(),
            model_body_pos=model.body_pos.copy(),frames=[asdict(f) for f in executor.frames],
            metadata=metadata,base_spec=asdict(spec))
        nominal_hash = digest(nominal)
        if (folder/"nominal.json").exists():
            assert read(folder/"nominal.json")["sha256"] == nominal_hash
        dump(folder/"nominal.json",dict(nominal,sha256=nominal_hash))
        prepared = PreparedNominalTrial(model,data,spec.robot_uid,tuple(executor.frames),metadata)
        for weight in WEIGHTS:
            path = folder/f"ema_{weight:g}.json"
            if path.exists():
                previous = read(path)
                assert previous["nominal_sha256"] == nominal_hash and previous["failure_kind"] != "runtime_exception"
                continue
            samples = []
            # Read the already maintained signal only; this observer never solves
            # or advances the robot and never mutates controller/release state.
            def observe_signal(context):
                samples.append(context.tolerance.nominal_action_ema.tolist())
            trial = replace(spec,sqp_loss_weights=(1.0,0.0,weight))
            trial_started = time.monotonic()
            record = dict(task_id=task_id,seed=seed,ema_weight=weight,nominal_sha256=nominal_hash)
            try:
                result = run_counterfactual_trial(trial,prepared_nominal=prepared,
                    kinematic_step_observer=observe_signal).as_dict()
                ev = result["evaluation"]
                assert ev["physics_steps"] == 0
                complete = bool(ev["trajectory_complete"])
                reasons = result["hard_failure_reasons"]
                failure = None if complete else (
                    "robot_self_collision" if "robot_self_collision" in reasons else
                    "optimizer_failure" if any(r.startswith("optimizer") for r in reasons) else "backend_failure")
                record.update(result=result,trajectory_complete=complete,failure_kind=failure,
                    nominal_action_ema=dict(samples=len(samples),mean_xyz=np.mean(samples,axis=0).tolist() if samples else None,
                        active_frames=sum(any(v>0 for v in s) for s in samples)))
            except Exception as error:
                record.update(trajectory_complete=False,failure_kind="runtime_exception",
                    error=repr(error),traceback=traceback.format_exc(),spec=asdict(trial))
                dump(path,record)
                raise
            record["elapsed_s"] = time.monotonic()-trial_started
            dump(path,record)
    return dict(task_id=task_id,seed=seed,complete=sum(read(folder/f"ema_{w:g}.json")["trajectory_complete"] for w in WEIGHTS),
        elapsed_s=time.monotonic()-started)


def summarize(root):
    root = Path(root)
    manifest = read(root/"manifest.json")
    records = [read(p) for p in sorted((root/"raw").glob("*/seed_*/ema_*.json"))]
    lookup = {(r["task_id"],r["seed"],r["ema_weight"]):r for r in records}
    assert len(lookup) == len(records)
    common = [(t,s) for t,s in manifest["cases"] if all(lookup.get((t,s,w),{}).get("trajectory_complete",False) for w in WEIGHTS)]
    metric = lambda r,m: r["result"]["trajectory_kinematics"][m]
    rows,paired,per_case = [],[],[]
    for task in ("overall",*TASKS):
        subset = [r for r in records if task == "overall" or r["task_id"] == task]
        for weight in WEIGHTS:
            selected = [r for r in subset if r["ema_weight"] == weight]
            complete = [r for r in selected if r["trajectory_complete"]]
            row = dict(task_id=task,ema_weight=weight,attempted=len(selected),complete=len(complete),failed=len(selected)-len(complete))
            for m in METRICS:
                row.update({m+"_"+k:v for k,v in stats([metric(r,m) for r in complete]).items()})
            rows.append(row)
            for scope in ("pairwise_complete","all_weights_complete"):
                candidates = [r for r in complete if lookup.get((r["task_id"],r["seed"],0),{}).get("trajectory_complete",False)
                    and (scope=="pairwise_complete" or (r["task_id"],r["seed"]) in common)]
                pair = dict(task_id=task,ema_weight=weight,scope=scope,cases=len(candidates))
                for m in METRICS:
                    baseline=np.array([metric(lookup[(r["task_id"],r["seed"],0)],m) for r in candidates])
                    values=np.array([metric(r,m) for r in candidates])
                    pair[m+"_mean"] = float(values.mean()) if len(values) else None
                    pair[m+"_baseline_mean"] = float(baseline.mean()) if len(values) else None
                    pair[m+"_change_percent"] = float(100*(values.mean()/baseline.mean()-1)) if len(values) and baseline.mean() else None
                    pair[m+"_better"] = int(np.sum(values<baseline-0.0000000001) if m in METRICS[:2] else np.sum(values>baseline+0.0000000001))
                paired.append(pair)
    for r in records:
        row = {k:r[k] for k in ("task_id","seed","ema_weight","trajectory_complete","failure_kind")}
        row.update({m:r.get("result",{}).get("trajectory_kinematics",{}).get(m) for m in METRICS})
        per_case.append(row)
    failures=[r for r in records if not r["trajectory_complete"]]
    summary=dict(records=len(records),expected=len(manifest["cases"])*len(WEIGHTS),
        complete=len(records)-len(failures),failed=len(failures),common_complete_cases=len(common),statistics=rows,paired=paired)
    dump(root/"summary.json",summary)
    dump(root/"failures.json",failures)
    for name, data in (("summary",rows),("paired",paired),("per_case",per_case)):
        write_csv(root/f"{name}.csv",data)
    fmt=lambda v:"—" if v is None else f"{v:.6f}"
    lines=["# 普通平方 L2 EMA 系数实验","",f"共 {len(records)} 条，完整 {summary['complete']}，未完成 {len(failures)}。", "",
        "目标：||Δq||² + λEMA Σ eᵢrᵢ²；系数 0、1、10、100。额外释放以 rad 计，无 Groove 和额外缩放。σ/加速度目标关闭。",
        "两类扶瓶任务，各 seed 0–49（预跑按 manifest 的子集），域随机化开启。任务声明 PRE/POST 轴 30°；Grasp/Release 严格。",
        "10 Hz 正式共享 FK/IK 后端，0 物理步，无物体交互或物理任务成功率。本体碰撞终止，环境接触忽略。",
        "同任务/seed 各系数共用冻结名义轨迹与初态；IPOPT 每帧 20 次迭代，关闭超时。失败前缀不进入完整均值，不补采。",
        "速度/加速度是关节差分向量 L2 范数时间均值，mY 是 Yoshikawa 时间均值，σ 是完整速度能力归一化 Jacobian 全轨迹最小值。", ""]
    for task in ("overall",*TASKS):
        lines += [f"## {TASKS.get(task,'整体')}","",f"全部系数均完整的同样本配对：","",
            "| EMA系数 | 配对数 | 速度 | 加速度 | mY | 最小归一化σ |","|---|---:|---:|---:|---:|---:|"]
        for p in paired:
            if p["task_id"]==task and p["scope"]=="all_weights_complete":
                lines.append(f"| {p['ema_weight']:.0f} | {p['cases']} | "+" | ".join(fmt(p[m+"_mean"]) for m in METRICS)+" |")
        lines += ["","相对零基线均值变化，速度/加速度负值更好，mY/σ正值更好：","",
            "| EMA系数 | 速度% | 加速度% | mY% | 最小σ% |","|---|---:|---:|---:|---:|"]
        for p in paired:
            if p["task_id"]==task and p["scope"]=="all_weights_complete" and p["ema_weight"]:
                lines.append(f"| {p['ema_weight']:.0f} | "+" | ".join(fmt(p[m+"_change_percent"]) for m in METRICS)+" |")
        lines.append("")
    lines += ["各条件完整/失败数及各自完整均值见 summary.csv；逐条件与零基线配对见 paired.csv；逐 seed 见 per_case.csv；失败类型、帧和残差见 failures.json。", "",
        "本批使用 L2、域随机化和纯运动学，与旧 Groove 物理仿真批次不能直接合并或据此归因损失函数差异。", ""]
    (root/"report.md").write_text("\n".join(lines))
    return {k:summary[k] for k in ("records","complete","failed","common_complete_cases")}


def audit(root):
    root=Path(root); manifest=read(root/"manifest.json")
    assert fingerprint()==manifest["source_sha256"]
    failures=Counter(); frames=0; max_release=0.0
    for task,seed in manifest["cases"]:
        folder=root/"raw"/task/f"seed_{seed:02d}"
        if (folder/"nominal.json").exists():
            nominal=read(folder/"nominal.json"); nominal_hash=nominal.pop("sha256")
            assert digest(nominal)==nominal_hash
        else:
            nominal=None
        for w in WEIGHTS:
            r=read(folder/f"ema_{w:g}.json")
            assert r["failure_kind"]!="runtime_exception"
            if nominal is None:
                assert r["failure_kind"]=="planning_failure"
            else:
                assert r["nominal_sha256"]==nominal_hash
                result=r["result"]; s=result["spec"]; e=result["evaluation"]
                assert s["sqp_loss_weights"]==[1,0,w] and s["sqp_squared_acceleration_weight"]==0
                assert s["execution_mode"]=="kinematic" and s["environment_seed"]==s["seed"]==seed
                assert s["environment_randomization_probability"]==1 and s["ipopt_max_iterations"]==20 and s["sqp_max_time_s"]==0
                assert e["physics_steps"]==0 and e["collision_scope"]==["robot_self"] and not e["task_interaction"]
                assert e["planned_frames"]==len(nominal["frames"]) and e["trajectory_complete"]==r["trajectory_complete"]
                if r["trajectory_complete"]:
                    assert e["executed_frames"]==e["planned_frames"]
                    assert all(np.isfinite(result["trajectory_kinematics"][m]) for m in METRICS)
                for subtask in e["sqp_subtask_stage_release_extrema_deg"]:
                    for stage in ("pregrasp","postgrasp"):
                        for values in subtask[stage].values():
                            max_release=max(max_release,float(np.max(np.abs(values))))
                frames+=e["executed_frames"]
            if not r["trajectory_complete"]:failures[(w,r["failure_kind"])]+=1
    assert max_release<=30.00001
    dump(root/"completion.json",dict(complete=True,cases=len(manifest["cases"]),records=len(manifest["cases"])*len(WEIGHTS),
        physics_steps=0,recorded_frames=frames,max_release_deg=max_release,source_sha256=manifest["source_sha256"],
        manifest_sha256=sha(root/"manifest.json"),summary_sha256=sha(root/"summary.json"),
        failure_counts=[dict(ema_weight=w,kind=k,count=n) for (w,k),n in sorted(failures.items())],
        raw_sha256={str(p.relative_to(root)):sha(p) for p in sorted((root/"raw").rglob("*.json"))}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seeds",type=int,default=50)
    parser.add_argument("--workers",type=int,default=10)
    args=parser.parse_args()
    if args.seeds<1 or not 1<=args.workers<=10:parser.error("Positive seeds, workers 1..10 required")
    cases=[(t,s) for s in range(args.seeds) for t in TASKS]
    protocol=json.loads(json.dumps(dict(cases=cases,weights=WEIGHTS,workers=args.workers,
        objective="delta_q_squared + lambda_EMA * sum_i e_i r_i^2; r in radians",ema_shape="squared_l2_v1",
        sigma_weight=0,acceleration_weight=0,source_sha256=fingerprint(),metrics=METRICS,
        base_specs={t:asdict(base_spec(t,0)) for t in TASKS})))
    if (args.output/"manifest.json").exists():assert read(args.output/"manifest.json")==protocol
    dump(args.output/"manifest.json",protocol)
    with tarfile.open(args.output/"source_snapshot.tar.gz","w:gz") as archive:
        root=Path(__file__).resolve().parent
        for p in files():archive.add(p,arcname=str(p.relative_to(root)))
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        futures=[pool.submit(job,t,s,str(args.output.resolve()),protocol["source_sha256"]) for t,s in cases]
        for n,future in enumerate(as_completed(futures),1):
            progress=dict(groups_done=n,groups_total=len(cases),**future.result(),total_elapsed_s=time.monotonic()-started)
            dump(args.output/"progress.json",progress); print(json.dumps(progress),flush=True)
    print(summarize(args.output),flush=True)
    audit(args.output)


if __name__=="__main__":
    if os.environ.get("TASKTOL_EMA_L2_RUNTIME")!="1":
        env=_worker_environment(); env["TASKTOL_EMA_L2_RUNTIME"]="1"
        os.execve(sys.executable,[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]],env)
    main()
