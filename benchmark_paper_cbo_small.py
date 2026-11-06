"""Small paired replay using already-collected full trajectories; no simulation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from tasktol.data.annotation_io import write_json
from analyze_paper_cbo import score_run
from benchmark_paper_cbo import unpack
from benchmark_paper_cbo_ablation import (
    DEFAULT_OUTPUT as SOURCE, VARIANTS, read_json, replay_one, settings_for, sha,
)

OUTPUT=Path("analysis_results/paper_cbo_small_20261008")
CASES=("geometry_plate_ball/layout_01","geometry_plate_ball/layout_02",
       "geometry_region_cylinder_upright/layout_03","adjust_cylindrical_bottle/seed_021",
       "adjust_cylindrical_bottle/seed_036","cylinder_to_narrow_box/seed_002")
LABELS=("球→tray / 自定义01","球→tray / 自定义02","竖直圆柱→白区 / 自定义03",
        "扶圆柱瓶 / seed21","扶圆柱瓶 / seed36","圆柱→窄盒 / seed2")


def exploratory_decision(gain8, first_ratio, gain16, feasible_gain16, improved_cases, cost_ratio):
    quality=gain16>=-1e-12 and feasible_gain16>=-1e-12
    meaningful=gain8>=0.10-1e-12 or first_ratio<=0.80+1e-12
    if not quality:
        return "不建议添加：16次质量退化"
    if not meaningful or improved_cases<3:
        return "暂不添加：未见稳定的明显收益"
    if cost_ratio>2:
        return "质量有收益，成本超限，暂不默认添加"
    return "值得保留为可选，尚不足以默认启用"


def prepare(root,source):
    original=read_json(source/"reference_manifest.json")
    inputs=[]
    for case in CASES:
        source_file=source/"reference_clearance"/case/"grid_points.json"
        data=read_json(source_file)
        if not all(o["minimum_clearance_m"] is not None for o in data["points"] if o["trajectory_complete"]):
            raise ValueError("Selected reference lacks full-trajectory clearance")
        target=root/"reference"/case/"grid_points.json"
        if target.exists() and read_json(target)!=data:
            raise ValueError("Changed small reference")
        write_json(target,data)
        inputs.append({"case":case,"path":str(target.resolve()),"sha256":sha(target),
                       "source":str(source_file.resolve()),"source_sha256":sha(source_file)})
    protocol=Path("experiment_records/2026-10-08_paper_cbo_ablation/small_protocol_zh.md")
    manifest={"cases":list(CASES),"labels":list(LABELS),"inputs":inputs,"replicates":3,"budget":16,
              "workers":10,"settings":settings_for(original),"new_simulations":0,
              "baseline":original["baseline"],"protocol_sha256":sha(protocol),"small_runner_sha256":sha(__file__)}
    target=root/"manifest.json"
    if target.exists() and read_json(target)!=manifest:
        raise ValueError("Changed small experiment settings")
    write_json(target,manifest)
    return manifest


def summarize_cases(cases,variant):
    runs=[r for c in cases for r in c["runs"][variant]]
    return {"budgets":{str(b):{k:float(np.mean([r["scores"][str(b)][k] for r in runs]))
                              for k in ("found_feasible","within_1pct","within_5pct","exact")}
                       for b in (8,16)},
            "first_1pct_censored_mean":float(np.mean([r["first_1pct_or_17"] for r in runs])),
            "compute_p95_seconds":float(np.quantile([r["compute_seconds"] for r in runs],0.95)),
            "compute_median_seconds":float(np.median([r["compute_seconds"] for r in runs]))}


def analyze(root,manifest):
    variants=[v for v in VARIANTS if (root/f"completion_{v}.json").exists()]
    cases=[]
    hashes={}
    for case,label,reference in zip(CASES,LABELS,manifest["inputs"]):
        rows=sorted(read_json(reference["path"])["points"],key=lambda o:tuple(o["pre_caps_deg"]))
        optimum=min(o["velocity_rad_s"] for o in rows if o["success"])
        item={"case":case,"label":label,"optimum":optimum,"runs":{}}
        initial={}
        for variant in variants:
            item["runs"][variant]=[]
            for repeat in range(3):
                p=root/"search"/case/f"{variant}_{repeat:03d}.json"
                record=read_json(p)
                fingerprint=hashlib.sha256(json.dumps(record["config"],sort_keys=True).encode()).hexdigest()
                if record["config_sha256"]!=fingerprint or record["config"]["data_sha256"]!=sha(reference["path"]):
                    raise ValueError("Changed checkpoint or oracle")
                obs=unpack(record["state"])["observations"]
                if len(obs)!=16 or len({o["index"] for o in obs})!=16:
                    raise ValueError("Incomplete or repeated queries")
                for o in obs:
                    expected=rows[o["index"]]
                    keys=("success","velocity_rad_s","pre_caps_deg")
                    if variant!="m0":
                        keys+= ("trajectory_complete","observed_velocity_rad_s","clearance_pass","other_pass","minimum_clearance_m")
                    if any(o[k]!=expected[k] for k in keys):
                        raise ValueError("Observed values disagree with oracle")
                if variant=="m0":
                    old=read_json(Path(manifest["baseline"])/case/f"cbo_{repeat:03d}.json")
                    if obs!=unpack(old["state"])["observations"][:16]:
                        raise ValueError("M0 must reproduce original trace prefix")
                initial[variant,repeat]=[o["index"] for o in obs[:4]]
                hashes[str(p.relative_to(root))]=sha(p)
                item["runs"][variant].append({"replicate":repeat,"compute_seconds":record["compute_seconds"],
                    "first_1pct_or_17":next((i+1 for i,o in enumerate(obs) if o["success"] and
                                             o["velocity_rad_s"]<=optimum*1.01+1e-12),17),
                    "scores":{str(b):score_run(obs,optimum,b,len(rows)) for b in (8,16)},
                    "extra_objective_observations":sum(not o["success"] and
                        o.get("observed_velocity_rad_s") is not None for o in obs)})
        if any(initial[v,r]!=initial["m0",r] for v in variants for r in range(3)):
            raise ValueError("Initial designs differ")
        cases.append(item)
    summaries={v:summarize_cases(cases,v) for v in variants}
    comparisons=[]
    def compare(previous,current):
        before,after=summaries[previous],summaries[current]
        gain8=after["budgets"]["8"]["within_1pct"]-before["budgets"]["8"]["within_1pct"]
        gain16=after["budgets"]["16"]["within_1pct"]-before["budgets"]["16"]["within_1pct"]
        feasible=after["budgets"]["16"]["found_feasible"]-before["budgets"]["16"]["found_feasible"]
        ratio=after["first_1pct_censored_mean"]/before["first_1pct_censored_mean"]
        cost=after["compute_p95_seconds"]/before["compute_p95_seconds"]
        improved=0
        for c in cases:
            a,b=c["runs"][previous],c["runs"][current]
            better8=np.mean([r["scores"]["8"]["within_1pct"] for r in b])>np.mean([r["scores"]["8"]["within_1pct"] for r in a])+1e-12
            earlier=np.mean([r["first_1pct_or_17"] for r in b])<np.mean([r["first_1pct_or_17"] for r in a])-1e-12
            improved+=better8 or earlier
        return {"previous":previous,"current":current,"gain8_1pct":gain8,"gain16_1pct":gain16,
                "gain16_feasible":feasible,"first_1pct_ratio":ratio,"compute_p95_ratio":cost,
                "improved_cases":int(improved),"decision":exploratory_decision(gain8,ratio,gain16,feasible,improved,cost)}
    for previous,current in zip(variants,variants[1:]):
        c=compare(previous,current)
        if previous!="m0":c["versus_m0"]=compare("m0",current)
        comparisons.append(c)
    result={"completed_variants":variants,"summaries":summaries,"cases":cases,"comparisons":comparisons,
            "new_simulations":0,"query_budget":16,"replicates":3,"cohort_size":6,"checkpoint_hashes":hashes,
            "audit":{"original_m0_prefix_equal":True,"initial_designs_paired":True,
                     "observations_match_oracle":True,"no_repeated_queries":True}}
    write_json(root/"analysis.json",result)
    write_json(root/f"analysis_through_{variants[-1]}.json",result)
    return result


def render(result):
    lines=["# CBO 小规模增量消融", "", "6例×3固定重复，4初始点，最多16查询；不新增物理仿真。",
           "沿用固定作者Spearmint与完整轨迹观测适配，未改变采集函数或MCMC参数。",
           "", "| 方法 | 8次≤1% | 16次≤1% | 16次找到可行解 | 首次近最优截断查询均值 | 模型P95(s) |",
           "|---|---:|---:|---:|---:|---:|"]
    for variant,s in result["summaries"].items():
        lines.append(f"| {variant.upper()} | {100*s['budgets']['8']['within_1pct']:.1f}% | "
            f"{100*s['budgets']['16']['within_1pct']:.1f}% | {100*s['budgets']['16']['found_feasible']:.1f}% | "
            f"{s['first_1pct_censored_mean']:.2f} | {s['compute_p95_seconds']:.3f} |")
    lines += ["", "| 增量 | 8次提升(pp) | 16次提升(pp) | 首次近最优查询变化 | 改善实例 | 成本倍率 | 筛选结论 |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for c in result["comparisons"]:
        lines.append(f"| {c['current'].upper()}−{c['previous'].upper()} | {100*c['gain8_1pct']:+.1f} | "
            f"{100*c['gain16_1pct']:+.1f} | {100*(c['first_1pct_ratio']-1):+.1f}% | {c['improved_cases']}/6 | "
            f"{c['compute_p95_ratio']:.2f} | {c['decision']} |")
    lines += ["", "## 逐实例", "", "| 实例 | 方法 | 8次≤1% | 16次≤1% | 首次近最优截断查询均值 |",
              "|---|---|---:|---:|---:|"]
    for c in result["cases"]:
        for v,runs in c["runs"].items():
            lines.append(f"| {c['label']} | {v.upper()} | {100*np.mean([r['scores']['8']['within_1pct'] for r in runs]):.1f}% | "
                f"{100*np.mean([r['scores']['16']['within_1pct'] for r in runs]):.1f}% | "
                f"{np.mean([r['first_1pct_or_17'] for r in runs]):.2f} |")
    lines += ["", "首次近最优未在16次内找到记17，作为截断评分。小样本筛选不是正式显著性证明。",
              "完整参考网格仅用于评分，搜索器只接收已查询结果；各方法4初始点相同。",
              "未完成方法不写结论。若增量改善但仍劣于M0，不建议添加完整组合。",
              "", "## 审计", "", f"`{json.dumps(result['audit'],ensure_ascii=False)}`"]
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--source",type=Path,default=SOURCE)
    args=p.parse_args()
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        if os.environ.get(key)!="1":p.error(f"Set {key}=1 before Python")
    manifest=prepare(args.output,args.source)
    for variant in VARIANTS:
        start=time.monotonic()
        jobs=[(i["path"],str(args.output),variant,r,16,manifest["settings"])
              for r in range(3) for i in manifest["inputs"]]
        with ProcessPoolExecutor(max_workers=10) as pool:
            for n,future in enumerate(as_completed([pool.submit(replay_one,j) for j in jobs]),1):
                progress={"variant":variant,"completed":n,"total":len(jobs),**future.result()}
                write_json(args.output/"progress.json",progress)
                print(json.dumps(progress),flush=True)
        write_json(args.output/f"completion_{variant}.json",{"complete":True,"runs":18,
            "budget":16,"replicates":3,"wall_seconds":time.monotonic()-start})
        result=analyze(args.output,manifest)
        report=render(result)
        (args.output/"report_zh.md").write_text(report)
        document=Path("experiment_records/2026-10-08_paper_cbo_ablation/small_report_zh.md")
        document.write_text(report+"\n数据：`"+str(args.output.resolve())+"`。\n")
        print(json.dumps({"stage_complete":variant,"summary":result["summaries"][variant]},ensure_ascii=False),flush=True)
    write_json(args.output/"completion.json",{"complete":True,"variants":list(VARIANTS),
                                             "runs":72,"new_simulations":0})


if __name__=="__main__":
    main()
