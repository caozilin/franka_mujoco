"""Audit and aggregate same-state one-step probes, preserving seed pairing."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from analyze_acceleration_sweep import paired_bootstrap
from benchmark_acceleration_objective_sweep import LABELS, TASK_IDS, WEIGHTS, _dump
from benchmark_acceleration_one_step import summarize_steps


def analyze(root, *, expected_seeds=50):
    root = Path(root)
    manifest = json.loads((root/"manifest.json").read_text())
    source = Path(manifest["source"])
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha(source/"completion.json") == manifest["source_completion_sha256"]
    assert manifest["seeds"] == list(range(expected_seeds))
    project = Path(__file__).resolve().parent
    source_files = [project/"benchmark_acceleration_one_step.py", *sorted((project/"tasktol").rglob("*.py"))]
    fingerprint = hashlib.sha256()
    for path in source_files:
        fingerprint.update(str(path.relative_to(project)).encode())
        fingerprint.update(path.read_bytes())
    assert fingerprint.hexdigest() == manifest["source_sha256"]
    paths = sorted((root/"cases").glob("*/seed_*/summary.json"))
    assert len(paths) == len(TASK_IDS)*expected_seeds
    cases, status_counts, fail_counts = [], Counter(), Counter()
    raw_hashes = {}
    total_states = total_probes = common_states = 0
    max_q_error = 0.0
    for path in paths:
        case = json.loads(path.read_text())
        assert case["carrier_reproduces_historical_metrics"]
        assert case["physics_steps"] == 0 and case["collision_scope"] == ["robot_self"]
        max_q_error = max(max_q_error, case["max_shadow_carrier_joint_error"])
        raw = path.parent/"steps.jsonl.gz"
        raw_hashes[str(raw.relative_to(root))] = sha(raw)
        assert raw_hashes[str(raw.relative_to(root))] == case["raw_sha256"]
        with gzip.open(raw, "rt") as stream:
            steps = [json.loads(line) for line in stream]
        assert len(steps) == case["steps"]
        assert [s["frame"] for s in steps] == list(range(case["steps"]))
        previous_baseline_q = None
        for step in steps:
            assert [p["weight"] for p in step["probes"]] == list(WEIGHTS)
            assert step["dt"] == .1
            last, previous = np.asarray(step["last_command"]), np.asarray(step["previous_command"])
            if previous_baseline_q is not None:
                np.testing.assert_allclose(last, previous_baseline_q, atol=1e-10, rtol=0)
            for probe in step["probes"]:
                total_probes += 1
                status_counts[probe.get("status", "exception")] += 1
                if not probe["valid"]:
                    fail_counts[(probe["weight"], "self_collision" if probe["collision"] else "solver_failure")] += 1
                if "q" not in probe:
                    continue
                q = np.asarray(probe["q"])
                dq, ddq = q-last, q-2*last+previous
                assert np.isclose(probe["velocity"], np.linalg.norm(dq)/.1, atol=1e-12)
                assert np.isclose(probe["acceleration"], np.linalg.norm(ddq)/.01, atol=1e-12)
                assert np.isclose(probe["raw_acceleration_squared"], ddq@ddq, atol=1e-14)
                assert np.isclose(probe["task_costs"].get("acceleration_squared",0), probe["weight"]*(ddq@ddq), atol=1e-12)
            previous_baseline_q = step["probes"][0]["q"]
        shared = [s for s in steps if all(p["valid"] for p in s["probes"])]
        common = summarize_steps(shared)
        # Thresholded gains distinguish tiny floating-point changes from gains.
        for row in common:
            for metric, first in (("velocity",1),("acceleration",2)):
                row[metric+"_improved_over_1percent_steps"] = sum(s["frame"] >= first and s["probes"][0][metric] > 1e-6 and next(p for p in s["probes"] if p["weight"] == row["weight"])[metric] < .99*s["probes"][0][metric] for s in shared)
                row[metric+"_improved_over_5percent_steps"] = sum(s["frame"] >= first and s["probes"][0][metric] > 1e-6 and next(p for p in s["probes"] if p["weight"] == row["weight"])[metric] < .95*s["probes"][0][metric] for s in shared)
        cases.append({"task_id":case["task_id"],"seed":case["seed"],"states":case["steps"],"common_states":len(shared),"statistics":common,"unfiltered_statistics":case["statistics"]})
        total_states += len(steps)
        common_states += len(shared)
    assert {(c["task_id"],c["seed"]) for c in cases} == {(t,s) for t in TASK_IDS for s in range(expected_seeds)}
    assert total_probes == total_states*5
    assert max_q_error <= 1e-10
    rows, step_rows, comparisons = [], [], []
    old_summary = json.loads((source/"summary.json").read_text())["statistics"]
    for task in (*TASK_IDS, "overall"):
        selected = [c for c in cases if task == "overall" or c["task_id"] == task]
        for weight in WEIGHTS:
            paired = [(c,next(r for r in c["statistics"] if r["weight"] == weight)) for c in selected]
            row = {"task_id":task,"weight":weight,"cases":len(paired),"shared_states":sum(c["common_states"] for c,r in paired)}
            state_row = dict(row)
            for metric in ("velocity","acceleration"):
                key = metric+"_historical_domain_mean"
                basekey = metric+"_historical_domain_baseline_mean"
                candidates = np.array([r[key] for c,r in paired])
                bases = np.array([r[basekey] for c,r in paired])
                stats = paired_bootstrap(bases,candidates,[c["seed"] for c,r in paired])
                for name,value in stats.items():
                    row[metric+"_"+name] = value
                nkey = metric+"_historical_domain_steps"
                count = sum(r[nkey] for c,r in paired)
                state_row[metric+"_steps"] = count
                state_row[metric+"_mean"] = float(sum(r[key]*r[nkey] for c,r in paired)/count)
                state_row[metric+"_baseline_mean"] = float(sum(r[basekey]*r[nkey] for c,r in paired)/count)
                for suffix in ("improved_steps","worsened_steps"):
                    state_row[metric+"_"+suffix] = sum(r[metric+"_historical_domain_"+suffix] for c,r in paired)
                for suffix in ("improved_over_1percent_steps","improved_over_5percent_steps"):
                    state_row[metric+"_"+suffix] = sum(r[metric+"_"+suffix] for c,r in paired)
                state_row[metric+"_equal_steps"] = count-state_row[metric+"_improved_steps"]-state_row[metric+"_worsened_steps"]
                state_row[metric+"_improved_percent"] = 100*state_row[metric+"_improved_steps"]/count
                old = next(r for r in old_summary if r["task_id"]==task and r["acceleration_weight"]==weight)
                old0 = next(r for r in old_summary if r["task_id"]==task and r["acceleration_weight"]==0)
                oldmetric = "mean_joint_velocity_rad_s_mean" if metric=="velocity" else "mean_joint_acceleration_rad_s2_mean"
                comparisons.append({"task_id":task,"weight":weight,"metric":metric,"one_step_change_percent":stats["change_percent"],"one_step_ci95_low":stats["percent_ci95_low"],"one_step_ci95_high":stats["percent_ci95_high"],"whole_trajectory_change_percent":100*(old[oldmetric]/old0[oldmetric]-1)})
            for name in ("weighted_cost_better_than_baseline_steps","weighted_cost_worse_than_baseline_steps"):
                state_row[name] = sum(r[name] for c,r in paired)
            row["solver_failures"] = sum(next(r for r in c["unfiltered_statistics"] if r["weight"]==weight)["solver_failures"] for c in selected)
            row["self_collisions"] = sum(next(r for r in c["unfiltered_statistics"] if r["weight"]==weight)["self_collisions"] for c in selected)
            rows.append(row)
            step_rows.append(state_row)
    for name,data in (("summary.csv",rows),("step_counts.csv",step_rows),("one_step_vs_whole.csv",comparisons)):
        with (root/name).open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    _dump(root/"summary.json",{"case_equal_statistics":rows,"step_equal_statistics":step_rows,"one_step_vs_whole":comparisons,"cases":cases})
    lines=["# 固定相同状态的单步目标选择对比","",f"{len(cases)} 个任务/seed，{total_states:,} 个共同输入状态，共 {total_probes:,} 次候选单步求解。","","五组均从系数 0 的相同历史轨迹状态出发，固定当前名义目标、前两步命令、求解初值、EMA 与容差状态、阶段参考和硬约束；每步复制控制器，候选不影响后续载体轨迹。正式共享 FK 后端唯一推进载体，候选使用同一 solve_stage_relative_target。旧冻结名义轨迹直接复用，载体全轨迹指标与旧结果逐项核对，系数 0 的候选关节值与实际推进值逐帧核对。","","无物理步进、不评价任务成功。每个候选保留本体碰撞检查，环境接触忽略。所有系数共同有效的步进入主统计；失败单独记录。速度为 ‖q候选−q上一命令‖/dt，加速度为 ‖q候选−2q上一命令+q上上命令‖/dt²，dt=0.1s。为与原实验严格对齐，速度跳过首帧，加速度跳过首两帧；同时保留含初始化帧的统计。主表先在每个任务/seed 内平均，再对各任务/seed 等权。","","系数仅乘未除以 dt² 的二阶差分平方，Δq² 和 EMA release 权重固定 1；σmin 目标关闭。任务声明的 PRE/POST 可释放轴双边 30°，Grasp/Release 严格。每步最多 20 次 IPOPT 迭代，关闭实时超时。","","## 单步与整段结果对照","","下表为相对系数 0 的均值变化；速度和加速度负值表示降低。","","| 系数 | 单步速度变化% | 整段速度变化% | 单步加速度变化% | 整段加速度变化% |","|---|---:|---:|---:|---:|"]
    for weight in WEIGHTS:
        v=next(c for c in comparisons if c["task_id"]=="overall" and c["weight"]==weight and c["metric"]=="velocity")
        a=next(c for c in comparisons if c["task_id"]=="overall" and c["weight"]==weight and c["metric"]=="acceleration")
        lines.append(f"| {weight:g} | {v['one_step_change_percent']:.6f} | {v['whole_trajectory_change_percent']:.6f} | {a['one_step_change_percent']:.6f} | {a['whole_trajectory_change_percent']:.6f} |")
    lines += ["","## 逐步改善数量","","| 系数 | 有效加速度步数 | 改善 | 变差 | 持平 | 改善超过1% | 改善超过5% |","|---|---:|---:|---:|---:|---:|---:|"]
    for r in step_rows:
        if r["task_id"]=="overall":
            lines.append(f"| {r['weight']:g} | {r['acceleration_steps']} | {r['acceleration_improved_steps']} | {r['acceleration_worsened_steps']} | {r['acceleration_equal_steps']} | {r['acceleration_improved_over_1percent_steps']} | {r['acceleration_improved_over_5percent_steps']} |")
    for task in (*TASK_IDS,"overall"):
        lines += ["",f"## {LABELS.get(task,'整体')} — 相同状态单步均值","","| 系数 | 速度 rad/s | 加速度 rad/s² | 加速度变化% | 95%配对区间 | 加速度均值改善的任务/seed | 求解失败 | 本体碰撞 |","|---|---:|---:|---:|---|---:|---:|---:|"]
        for r in rows:
            if r["task_id"]==task:
                lines.append(f"| {r['weight']:g} | {r['velocity_candidate_mean']:.6f} | {r['acceleration_candidate_mean']:.6f} | {r['acceleration_change_percent']:.6f} | [{r['acceleration_percent_ci95_low']:.6f}, {r['acceleration_percent_ci95_high']:.6f}] | {r['acceleration_candidate_lower']}/{r['cases']} | {r['solver_failures']} | {r['self_collisions']} |")
    lines += ["","置信区间：10,000 次配对 bootstrap，以 seed 成组重采样，整体保留同 seed 跨任务相关性。未校正多重比较。单步结论覆盖系数 0 状态轨迹上的这些共同输入，不声称覆盖所有可能的机器人状态。","","完整逐步输入、目标、冻结约束、五个关节候选、成本、求解状态、碰撞结果保存在 cases/*/seed_*/steps.jsonl.gz；summary.csv 为任务/seed 等权，step_counts.csv 同时提供每步等权均值及改善数量。one_step_vs_whole.csv 对照原实验。",""]
    (root/"report.md").write_text("\n".join(lines))
    with tarfile.open(root/"source_snapshot.tar.gz","w:gz") as archive:
        for path in [*source_files,Path(__file__),project/"benchmark_acceleration_objective_sweep.py",project/"analyze_acceleration_sweep.py"]:
            archive.add(path,arcname=str(path.relative_to(project)))
    completion={"complete":True,"cases":len(cases),"states":total_states,"candidate_solves":total_probes,"common_valid_states":common_states,"physics_steps":0,"collision_scope":["robot_self"],"max_shadow_carrier_joint_error":max_q_error,"historical_carrier_metrics_reproduced":True,"failures":[{"weight":w,"type":kind,"count":count} for (w,kind),count in sorted(fail_counts.items())],"solver_status_counts":dict(status_counts),"manifest_sha256":sha(root/"manifest.json"),"summary_sha256":sha(root/"summary.json"),"source_snapshot_sha256":sha(root/"source_snapshot.tar.gz"),"raw_sha256":raw_hashes}
    _dump(root/"completion.json",completion)
    print(json.dumps({k:v for k,v in completion.items() if k!="raw_sha256"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--expected-seeds",type=int,default=50)
    args=parser.parse_args()
    analyze(args.output,expected_seeds=args.expected_seeds)
