"""Fixed-normalization A/B smoke experiment; cached oracle, no simulation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import environment_manifest, unpack
import benchmark_paper_cbo_clearance_only as experiment
from diagnose_paper_cbo_clearance_only import candidate_summary
from prepare_spearmint_reference import DEFAULT_CACHE

OUTPUT = Path("analysis_results/paper_cbo_fixed_norm_small_20261009")
PROTOCOL = Path("experiment_records/2026-10-09_clearance_only/protocol_fixed_norm_small_zh.md")
ARMS = ("a", "b")


def summarize(runs):
    keys = ("first_exact_or_17", "first_1pct_or_17", "near8", "near16", "exact16")
    result = {k:float(np.mean([r[k] for r in runs])) for k in keys}
    result["model_median_seconds"] = float(np.median([r["compute_seconds"] for r in runs]))
    return result


def paired_comparison(before, after):
    if len(before) != len(after) or not before:
        raise ValueError("Nonempty paired runs required")
    deltas = [b["first_exact_or_17"]-a["first_exact_or_17"] for a,b in zip(before,after)]
    a,b = summarize(before),summarize(after)
    return dict(exact_query_ratio=b["first_exact_or_17"]/a["first_exact_or_17"],
                near_query_ratio=b["first_1pct_or_17"]/a["first_1pct_or_17"],
                exact16_difference=b["exact16"]-a["exact16"],
                improved=sum(d<0 for d in deltas), degraded=sum(d>0 for d in deltas),
                tied=sum(d==0 for d in deltas))


def analyze(root, source, manifest):
    cases, divergent, degraded = [], [], []
    for case in experiment.CASES:
        reference = source/"reference"/case/"grid_points.json"
        if experiment.sha(reference) != manifest["references"][case]:
            raise ValueError("Changed reference")
        rows = sorted(experiment.read_json(reference)["points"],key=lambda r:tuple(r["pre_caps_deg"]))
        optimum = min(r["velocity_rad_s"] for r in rows if r["success"])
        states = {}
        item = dict(case=case,optimum_velocity_rad_s=optimum,
                    clearance_only_grid_points=sum(experiment.clearance_only(r) for r in rows),runs={})
        for arm in ARMS:
            item["runs"][arm] = []
            for repeat in range(3):
                checkpoint = root/"search"/case/f"{arm}_{repeat:03d}.json"
                record = experiment.read_json(checkpoint)
                if record["config_sha256"] != experiment.state_digest(record["config"]):
                    raise AssertionError("Checkpoint fingerprint mismatch")
                config = record["config"]
                if (config["reference_sha256"] != manifest["references"][case] or
                    config["code_sha256"] != manifest["search_code_sha256"] or
                    config["normalization_code_sha256"] != manifest["normalization_code_sha256"] or
                    config["normalization_policy"] != "initial_feasible" or
                    (config["burnin"],config["mcmc_iters"],config["reburn"]) != (100,10,False)):
                    raise AssertionError("Changed paired-search conditions")
                state = unpack(record["state"])
                states[arm,repeat] = state
                obs,anchor = state["observations"],state["objective_normalization"]
                if len(obs) != 16 or len({o["index"] for o in obs}) != 16:
                    raise AssertionError("Incomplete or repeated queries")
                for o in obs:
                    if any(o[k] != rows[o["index"]][k] for k in experiment.OUTCOME_KEYS+("success","velocity_rad_s","pre_caps_deg")):
                        raise AssertionError("Oracle disagreement")
                for d in state["diagnostics"]:
                    if "standardization_mean" in d and (d["standardization_mean"] != anchor["offset_rad_s"] or
                                                       d["standardization_scale"] != anchor["scale_rad_s"]):
                        raise AssertionError("Normalization drift")
                    if any(not rows[i]["success"] and (arm=="a" or not experiment.clearance_only(rows[i]))
                           for i in d["objective_indices"]):
                        raise AssertionError("Invalid objective observation")
                score = experiment.score(obs,optimum)
                score["added_objectives"] = score["added_objectives"] if arm=="b" else 0
                score["extra_objectives_used_by_gp"] = len(set(i for d in state["diagnostics"]
                                                              for i in d["added_clearance_indices"]))
                item["runs"][arm].append(dict(repeat=repeat,compute_seconds=record["compute_seconds"],
                                              normalization_anchor=anchor,**score))
        for repeat in range(3):
            a,b = states["a",repeat],states["b",repeat]
            if ([o["index"] for o in a["observations"][:4]] != [o["index"] for o in b["observations"][:4]] or
                a["objective_normalization"] != b["objective_normalization"]):
                raise AssertionError("Unpaired initialization or scale")
            first = next((i for i,(x,y) in enumerate(zip(a["observations"],b["observations"])) if x["index"]!=y["index"]),None)
            comparison = paired_comparison([item["runs"]["a"][repeat]],[item["runs"]["b"][repeat]])
            if first is not None:
                ds = [next(d for d in state["diagnostics"] if d["after_queries"]==first) for state in (a,b)]
                if ds[0]["probability_feasible"] != ds[1]["probability_feasible"]:
                    raise AssertionError("Classifier RNG coupling at first divergence")
                divergence = dict(case=case,repeat=repeat,query=first+1,
                                  extra_objective_indices=ds[1]["added_clearance_indices"],
                                  candidate_summaries={arm:candidate_summary(d,rows,optimum) for arm,d in zip(ARMS,ds)})
                divergent.append(divergence)
            if comparison["degraded"] or item["runs"]["b"][repeat]["regret_pct"] > item["runs"]["a"][repeat]["regret_pct"]+1e-9:
                degraded.append(dict(case=case,repeat=repeat,comparison=comparison,
                    a_score=item["runs"]["a"][repeat],b_score=item["runs"]["b"][repeat],
                    first_divergence=divergence if first is not None else None,
                    a_trace=a["observations"],b_trace=b["observations"]))
        item["summaries"] = {arm:summarize(item["runs"][arm]) for arm in ARMS}
        item["comparison"] = paired_comparison(item["runs"]["a"],item["runs"]["b"])
        cases.append(item)
    runs = {arm:[r for c in cases for r in c["runs"][arm]] for arm in ARMS}
    result = dict(cases=cases,summaries={arm:summarize(r) for arm,r in runs.items()},
                  comparison=paired_comparison(runs["a"],runs["b"]),
                  divergence_diagnostics=divergent,degraded_runs=degraded,
                  searches=18,cached_queries=288,new_simulations=0,
                  audit=dict(initials_paired=True,normalization_fixed_and_paired=True,
                             constraints_identical_at_first_divergence=True,
                             observations_match_oracle=True,only_clearance_failures_added=True,
                             no_repeated_queries=True))
    write_json(root/"analysis.json",result)
    return result


def render(result):
    lines = ["# 固定归一化后：仅净空失败速度的小型配对实验", "",
             "3实例×3固定重复×2组；4共同初始点、16总查询；作者burn100/10状态。18搜索、288缓存查询、0新增物理模拟。",
             "A仅合格速度；B额外使用完整、其他任务验收合格、0<最小净空<5mm的速度。两组共同初始合格速度的offset/scale全程冻结。",
             "核、先验参数、分类模型、CEI、推断预算及独立模型随机流保持相同。网格真值仅用于评分/事后诊断。",
             "", "| 方法 | 首次精确最优均值 | 首次≤1%均值 | 16次精确命中 | 16次≤1%命中 | 模型中位秒 |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm,s in result["summaries"].items():
        lines.append(f"| {arm.upper()} | {s['first_exact_or_17']:.2f} | {s['first_1pct_or_17']:.2f} | "
                     f"{round(9*s['exact16'])}/9 | {round(9*s['near16'])}/9 | {s['model_median_seconds']:.2f} |")
    c = result["comparison"]
    lines += ["", f"加入后精确最优截断查询变化{100*(c['exact_query_ratio']-1):+.1f}%，近最优变化{100*(c['near_query_ratio']-1):+.1f}%。",
              f"按精确最优首次查询比较：改善{c['improved']}，退化{c['degraded']}，持平{c['tied']}。",
              "未在16次找到记17；不是无限预算均值。精确最优仅指既有5°网格的合格速度最优。",
              "", "## 逐实例", "", "| 实例 | A精确最优次数(3重复) | B | A≤1%次数 | B |", "|---|---|---|---|---|"]
    for case in result["cases"]:
        vals = [", ".join(str(r[k]) for r in case["runs"][arm])
                for k in ("first_exact_or_17","first_1pct_or_17") for arm in ARMS]
        lines.append("| "+case["case"]+" | "+" | ".join(vals)+" |")
    lines += ["", "## 归一化基准", "", "| 实例 | 重复 | offset rad/s | scale rad/s | 合格初始点数 | 尺度来源 |",
              "|---|---:|---:|---:|---:|---|"]
    for case in result["cases"]:
        for r in case["runs"]["a"]:
            a = r["normalization_anchor"]
            lines.append(f"| {case['case']} | {r['repeat']} | {a['offset_rad_s']:.9g} | {a['scale_rad_s']:.9g} | "
                         f"{len(a['feasible_anchor_indices'])} | {a['scale_source']} |")
    lines += ["", "## 退化诊断", "",
              "首分叉时分类概率全部相同，归一化严格相同。诊断说明选点机制，不将首分叉干预视为整轮效率的完整因果证明。"]
    for d in result["degraded_runs"]:
        lines += ["",f"### {d['case']} / repeat{d['repeat']}","",
                  f"精确最优{d['a_score']['first_exact_or_17']}→{d['b_score']['first_exact_or_17']}次。",
                  "首分叉信息：`"+json.dumps(d["first_divergence"],ensure_ascii=False)+"`。",
                  "", "| 次数 | A容差 | A合格 | B容差 | B合格 | B仅净空失败 |", "|---|---|---|---|---|---|"]
        for i,(a,b) in enumerate(zip(d["a_trace"],d["b_trace"]),1):
            lines.append(f"| {i} | {a['pre_caps_deg']} | {a['success']} | {b['pre_caps_deg']} | {b['success']} | "
                         f"{experiment.clearance_only(b)} |")
    lines += ["", "## 解释范围", "",
              "这是固定3实例的机制初筛。动态归一化混杂已排除，MCMC收敛和GP模型适配尚未由此实验解决；不将个别搜索变慢解释为真实信息有害。",
              "不自动更改正式方法是否加入违规速度的默认选项。所有结果/完整候选预测/随机状态保存在独立目录。",
              "算法：[Gelbart et al., UAI2014 CEI](https://arxiv.org/abs/1403.5607)。"]
    return "\n".join(lines)+"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--source",type=Path,default=experiment.SOURCE)
    p.add_argument("--workers",type=int,default=10)
    args = p.parse_args()
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        if os.environ.get(key)!="1":
            p.error(f"Set {key}=1 before Python")
    manifest = dict(cases=list(experiment.CASES),arms=list(ARMS),repeats=3,budget=16,initial_points=4,
                    workers=args.workers,runner_sha256=experiment.sha(__file__),
                    search_code_sha256=experiment.sha(experiment.__file__),
                    normalization_code_sha256=experiment.sha("benchmark_paper_cbo.py"),
                    protocol_sha256=experiment.sha(PROTOCOL),
                    references={c:experiment.sha(args.source/"reference"/c/"grid_points.json") for c in experiment.CASES},
                    environment=environment_manifest(DEFAULT_CACHE),new_simulations=0)
    target = args.output/"manifest.json"
    if target.exists() and experiment.read_json(target)!=manifest:
        raise ValueError("Changed small experiment manifest")
    write_json(target,manifest)
    jobs = [(str(args.output),str(args.source),case,arm,r,16,manifest["search_code_sha256"])
            for case in experiment.CASES for r in range(3) for arm in ARMS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(experiment.run_one,j) for j in jobs]
        for n,future in enumerate(as_completed(futures),1):
            progress = dict(completed=n,total=18,**future.result())
            write_json(args.output/"progress.json",progress)
            print(json.dumps(progress),flush=True)
    result = analyze(args.output,args.source,manifest)
    report = render(result)
    (args.output/"report_zh.md").write_text(report)
    Path("experiment_records/2026-10-09_clearance_only/report_fixed_norm_small_zh.md").write_text(report)
    write_json(args.output/"completion.json",dict(complete=True,searches=18,cached_queries=288,new_simulations=0))
    print(json.dumps(dict(summaries=result["summaries"],comparison=result["comparison"])),flush=True)


if __name__ == "__main__":
    main()
