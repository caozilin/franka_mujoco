"""Paired POST CBO: successful objectives vs extra clearance-only objectives.

Replay the same pure-FK oracle, use the existing ClearanceOnlySearch unchanged,
and keep the original standard-CBO traces as a separately labelled reference.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time

import numpy as np

from tasktol.data.annotation_io import write_json
from analyze_paper_cbo import score_run
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import environment_manifest, pack, stable_seed, unpack
from benchmark_paper_cbo_ablation import outcome_from_trial, validate_outcome
from benchmark_paper_cbo_clearance_only import ClearanceOnlySearch, OUTCOME_KEYS, clearance_only
from benchmark_stage_joint_search import read, read_oracle, sha, digest

SOURCE = Path("analysis_results/post_joint_grid_cbo_kinematic_5deg_20261009")
OUTPUT = Path("analysis_results/post_clearance_cbo_paired_kinematic_20261009")
ARMS = ("a", "b")


def rich_row(point, raw):
    if any(raw[k] != point[k] for k in ("pre_caps_deg","post_caps_deg","success","velocity_rad_s","reason","trajectory_complete")):
        raise ValueError("Compact observation differs from original trial")
    payload = raw["rollout"]
    if payload["execution_mode"] != "kinematic" or payload["physics_steps"] != 0:
        raise ValueError("This comparison requires the pure-FK oracle")
    outcome = outcome_from_trial(raw)
    validate_outcome(point["success"],outcome)
    if outcome["trajectory_complete"] != point["trajectory_complete"]:
        raise ValueError("Incomplete trajectory was incorrectly assigned an objective")
    row = dict(point,**outcome)
    if clearance_only(row) and row["reason"] != "robot_table_clearance":
        raise ValueError("Nonclearance failure supplied an objective")
    return row


def prepare(source, output):
    original = read(source/"manifest.json")
    completed = read(source/"completion.json")
    if not completed["complete"] or completed["bo_runs"] != 99:
        raise ValueError("Complete the original 33-case comparison first")
    settings = original["settings"]
    environment = environment_manifest(Path(settings["cache"]))
    if environment != settings["environment"]:
        raise ValueError("Changed author implementation, dependencies, or baseline search code")
    cases, all_inputs = [], {}
    for case in original["cases"]:
        path = source/"reference"/case["case"]/"grid_points.json"
        data,points = read_oracle(path)
        all_inputs[str(path.resolve())] = sha(path)
        rows=[]
        for point in points:
            raw_path=Path(point["raw_trial_path"])
            if sha(raw_path)!=point["raw_trial_sha256"]:
                raise ValueError("Changed raw FK trial")
            rows.append(rich_row(point,read(raw_path)))
        reference=output/"reference"/case["case"]/"grid_points.json"
        record=dict(data,points=rows)
        if reference.exists() and read(reference)!=record:
            raise ValueError("Changed rich oracle")
        write_json(reference,record)
        cases.append(dict(case=case["case"],domain_size=len(rows),reference=str(reference.resolve()),
                          reference_sha256=sha(reference),
                          initial_caps_deg=case["design"]["initial_caps_deg"],
                          clearance_only_points=sum(clearance_only(r) for r in rows)))
        for repeat in range(settings["replicates"]):
            cp=source/"search"/case["case"]/f"cbo_{repeat:03d}.json"
            saved=read(cp)
            if saved["config_sha256"]!=digest(saved["config"]) or saved["config"]["reference_sha256"]!=sha(path):
                raise ValueError("Changed original standard-CBO checkpoint")
            all_inputs[str(cp.resolve())]=sha(cp)
    manifest=dict(source=str(source.resolve()),source_manifest_sha256=sha(source/"manifest.json"),
        settings=settings,cases=cases,inputs=all_inputs,new_backend_evaluations=0,
        code_sha256={p:sha(p) for p in (__file__,"benchmark_paper_cbo_clearance_only.py",
             "benchmark_paper_cbo_ablation.py","benchmark_stage_joint_search.py")},
        arms=dict(a="successful objectives only; paired independent model RNG",
                  b="A plus complete, otherwise qualified, 0<clearance<5mm objectives"),
        independent_model_rng=True,reburn=False,author_priors_unchanged=True,
        common_initials=True,objective_normalization="initial_feasible frozen",
        original_standard_reference="Separate reference: original shared model RNG; not the causal A/B control")
    target=output/"manifest.json"
    if target.exists() and read(target)!=manifest:
        raise ValueError("Changed experiment manifest")
    write_json(target,manifest)
    return manifest


def run_one(job):
    output, case, arm, repeat, settings, code = job
    output=Path(output)
    path=Path(case["reference"])
    if sha(path)!=case["reference_sha256"]:
        raise ValueError("Changed reference")
    _,rows=read_oracle(path)
    seed=stable_seed(settings["master_seed"],case["case"],repeat)
    config=dict(case=case["case"],arm=arm,repeat=repeat,search_seed=seed,settings=settings,
        retain_clearance_only=arm=="b",independent_model_rng=True,reburn=False,
        reference_sha256=sha(path),code_sha256=code,initial_caps_deg=case["initial_caps_deg"])
    fingerprint=digest(config)
    target=output/"search"/case["case"]/f"{arm}_{repeat:03d}.json"
    state,elapsed=None,0.
    if target.exists():
        saved=read(target)
        if saved["config_sha256"]!=fingerprint:
            raise ValueError("Changed paired checkpoint configuration")
        state,elapsed=unpack(saved["state"]),saved["compute_seconds"]
    search=ClearanceOnlySearch([r["post_caps_deg"] for r in rows],seed,
        retain=arm=="b",reburn=False,initial_caps=case["initial_caps_deg"],state=state,
        cache=Path(settings["cache"]),objective_normalization="initial_feasible",
        burnin=settings["burnin"],mcmc_iters=settings["mcmc_iters"])
    while len(search.state["observations"])<min(settings["budget"],len(rows)):
        start=time.monotonic()
        index=search.ask()
        search.tell_outcome(index,rows[index])
        observation=search.state["observations"][-1]
        observation["post_caps_deg"]=observation.pop("pre_caps_deg")
        observation["pre_caps_deg"]=[0]*6
        observation["reason"]=rows[index]["reason"]
        elapsed+=time.monotonic()-start
        write_json(target,dict(config=config,config_sha256=fingerprint,compute_seconds=elapsed,state=pack(search.state)))
    return dict(case=case["case"],arm=arm,repeat=repeat,queries=len(search.state["observations"]),compute_seconds=elapsed)


def score_trace(obs,optimum,compute_seconds,budget,domain_size,*,diagnostics=None,retain=False):
    def first(tolerance):
        return next((i+1 for i,o in enumerate(obs) if o["success"] and
                     o["velocity_rad_s"]<=optimum*(1+tolerance)+1e-9),None)
    return dict(compute_seconds=compute_seconds,first_exact=first(0),first_within_1pct=first(.01),
        first_exact_or_17=first(0) or budget+1,first_1pct_or_17=first(.01) or budget+1,
        scores={str(b):score_run(obs,optimum,b,domain_size) for b in (8,budget)},
        extra_objectives_observed=sum(clearance_only(o) for o in obs) if retain else 0,
        extra_objectives_used=len({i for d in (diagnostics or []) for i in d["added_clearance_indices"]}),
        queries=len(obs))


def compare(before,after):
    if len(before)!=len(after) or not before:
        raise ValueError("Nonempty paired scores required")
    result={}
    for name in ("first_exact_or_17","first_1pct_or_17"):
        deltas=[b[name]-a[name] for a,b in zip(before,after)]
        result[name]=dict(before_mean=float(np.mean([r[name] for r in before])),
            after_mean=float(np.mean([r[name] for r in after])),mean_delta=float(np.mean(deltas)),
            improved=sum(d<0 for d in deltas),degraded=sum(d>0 for d in deltas),tied=sum(d==0 for d in deltas))
    result["worse_final_gap"]=sum(b["scores"]["16"]["relative_gap"]>a["scores"]["16"]["relative_gap"]+1e-12 for a,b in zip(before,after))
    return result


def summarize(runs):
    return dict(runs=len(runs),
        first_exact_censored_mean=float(np.mean([r["first_exact_or_17"] for r in runs])),
        first_1pct_censored_mean=float(np.mean([r["first_1pct_or_17"] for r in runs])),
        budgets={str(b):{k:sum(r["scores"][str(b)][k] for r in runs) for k in ("exact","within_1pct","within_5pct")} for b in (8,16)},
        extra_objectives_observed=sum(r["extra_objectives_observed"] for r in runs),
        extra_objectives_used=sum(r["extra_objectives_used"] for r in runs),
        model_compute_seconds=sum(r["compute_seconds"] for r in runs))


def analyze(output,manifest):
    settings=manifest["settings"]
    source=Path(manifest["source"])
    cases,divergences,degraded=[],[],[]
    for case in manifest["cases"]:
        _,rows=read_oracle(case["reference"])
        optimum=min(r["velocity_rad_s"] for r in rows if r["success"])
        n=min(settings["budget"],len(rows))
        item=dict(case=case["case"],domain_size=len(rows),clearance_only_points=case["clearance_only_points"],runs={k:[] for k in ("original","a","b")})
        for repeat in range(settings["replicates"]):
            states={}
            for arm in ARMS:
                record=read(output/"search"/case["case"]/f"{arm}_{repeat:03d}.json")
                if record["config_sha256"]!=digest(record["config"]) or record["config"]["reference_sha256"]!=sha(case["reference"]):
                    raise ValueError("Changed checkpoint/oracle")
                state=unpack(record["state"])
                states[arm]=state
                obs=state["observations"]
                if len(obs)!=n or len({o["index"] for o in obs})!=n:
                    raise ValueError("Incomplete/repeated paired queries")
                if [o["post_caps_deg"] for o in obs[:len(case["initial_caps_deg"])]]!=case["initial_caps_deg"]:
                    raise ValueError("Changed initial order")
                for o in obs:
                    if any(o[k]!=rows[o["index"]][k] for k in OUTCOME_KEYS+("success","velocity_rad_s","pre_caps_deg","post_caps_deg","reason")):
                        raise ValueError("Paired observation differs from queried oracle")
                anchor=state["objective_normalization"]
                for d in state["diagnostics"]:
                    if "standardization_mean" in d and (d["standardization_mean"]!=anchor["offset_rad_s"] or d["standardization_scale"]!=anchor["scale_rad_s"]):
                        raise ValueError("Objective normalization drift")
                    for i in d["objective_indices"]:
                        if not rows[i]["success"] and (arm=="a" or not clearance_only(rows[i])):
                            raise ValueError("Ineligible failure used by objective GP")
                item["runs"][arm].append(dict(repeat=repeat,**score_trace(obs,optimum,record["compute_seconds"],settings["budget"],len(rows),diagnostics=state["diagnostics"],retain=arm=="b")))
            a,b=states["a"],states["b"]
            if a["objective_normalization"]!=b["objective_normalization"]:
                raise ValueError("Unpaired frozen normalization")
            first=next((i for i,(x,y) in enumerate(zip(a["observations"],b["observations"])) if x["index"]!=y["index"]),None)
            if first is not None:
                ds={arm:next(d for d in states[arm]["diagnostics"] if d["after_queries"]==first) for arm in ARMS}
                if ds["a"]["probability_feasible"]!=ds["b"]["probability_feasible"]:
                    raise ValueError("Constraint-model RNG confound at first divergence")
                if not ds["b"]["added_clearance_indices"]:
                    raise ValueError("A/B diverged before adding any objective information")
                decisions={}
                for arm in ARMS:
                    d=ds[arm]
                    index=states[arm]["observations"][first]["index"]
                    j=d["candidate_indices"].index(index)
                    decisions[arm]=dict(index=index,post_caps_deg=rows[index]["post_caps_deg"],
                        success=rows[index]["success"],reason=rows[index]["reason"],
                        cei=d["cei"][j],ei_rad_s=d["ei_rad_s"][j],probability_feasible=d["probability_feasible"][j],
                        predicted_velocity_rad_s=d["predicted_velocity_rad_s"][j],
                        predicted_velocity_sd_rad_s=d["predicted_velocity_sd_rad_s"][j])
                divergences.append(dict(case=case["case"],repeat=repeat,query=first+1,
                    extra_objective_points=[dict(post_caps_deg=rows[i]["post_caps_deg"],velocity_rad_s=rows[i]["observed_velocity_rad_s"],minimum_clearance_m=rows[i]["minimum_clearance_m"]) for i in ds["b"]["added_clearance_indices"]],
                    equal_constraint_probabilities=True,decisions=decisions))
            if not case["clearance_only_points"] and a["observations"]!=b["observations"]:
                raise ValueError("No-extra-information A/B traces must be identical")
            if item["runs"]["b"][-1]["first_exact_or_17"]>item["runs"]["a"][-1]["first_exact_or_17"] or item["runs"]["b"][-1]["scores"]["16"]["relative_gap"]>item["runs"]["a"][-1]["scores"]["16"]["relative_gap"]+1e-12:
                degraded.append(dict(case=case["case"],repeat=repeat,a_score=item["runs"]["a"][-1],b_score=item["runs"]["b"][-1],a_trace=a["observations"],b_trace=b["observations"]))
            old=read(source/"search"/case["case"]/f"cbo_{repeat:03d}.json")
            original=unpack(old["state"])["observations"]
            for o in original:
                if any(o[k]!=rows[o["index"]][k] for k in ("success","velocity_rad_s","pre_caps_deg","post_caps_deg","reason")):
                    raise ValueError("Original reference differs from paired oracle")
            if unpack(old["state"])["objective_normalization"]!=a["objective_normalization"]:
                raise ValueError("Original normalization/initial design changed")
            item["runs"]["original"].append(dict(repeat=repeat,**score_trace(original,optimum,old["compute_seconds"],settings["budget"],len(rows))))
        item["comparison"]=compare(item["runs"]["a"],item["runs"]["b"])
        cases.append(item)
    groups={"all":cases,"nonexhaustive":[c for c in cases if c["domain_size"]>settings["budget"]],
            "has_clearance_only_points":[c for c in cases if c["clearance_only_points"]],
            "nonexhaustive_and_has_clearance_only":[c for c in cases if c["domain_size"]>settings["budget"] and c["clearance_only_points"]]}
    summaries={}
    for name,selected in groups.items():
        if not selected:continue
        runs={arm:[r for c in selected for r in c["runs"][arm]] for arm in ("original","a","b")}
        summaries[name]=dict(cases=len(selected),methods={arm:summarize(r) for arm,r in runs.items()},
            paired_b_vs_a=compare(runs["a"],runs["b"]),b_vs_original_reference=compare(runs["original"],runs["b"]))
    result=dict(complete=True,cases=cases,summaries=summaries,divergences=divergences,degraded_runs=degraded,
        eligible_grid_points=sum(c["clearance_only_points"] for c in cases),new_backend_evaluations=0,
        completed_new_searches=len(cases)*settings["replicates"]*2,
        audit=dict(initials_paired=True,normalization_fixed_and_paired=True,
            no_repeated_queries=True,only_clearance_failures_added=True,observations_match_oracle=True,
            classifier_identical_at_first_divergence=True,no_extra_cases_have_identical_paired_traces=True))
    write_json(output/"analysis.json",result)
    return result


def render(result):
    lines=["# 同一33例POST：仅净空失败速度的配对CBO", "",
        "PRE0，纯运动学，5°网格，原角点初始化；每例3固定种子、16查询上限，失败仍不可作为最好解。",
        "original为上一轮标准版；A为独立模型随机流的配对控制；B与A只差加入完整且仅净空不足5mm的速度。",
        f"复用862点完整oracle，{result['eligible_grid_points']}点可额外提供速度，0新增后端求解。",
        "", "| 范围 | 方法 | 搜索数 | 8次精确 | 8次≤1% | 16次精确 | 16次≤1% | 首次精确截断均值 | 真正用于GP的额外观测 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scope,group in result["summaries"].items():
        for method,s in group["methods"].items():
            lines.append(f"| {scope} | {method} | {s['runs']} | {s['budgets']['8']['exact']} | {s['budgets']['8']['within_1pct']} | {s['budgets']['16']['exact']} | {s['budgets']['16']['within_1pct']} | {s['first_exact_censored_mean']:.3f} | {s['extra_objectives_used']} |")
    lines += ["", "## 配对B−A：首次精确最优查询", "", "| 范围 | 提前 | 延迟/未命中 | 不变 | 平均查询差 | 16次最终速度变差 |",
              "|---|---:|---:|---:|---:|---:|"]
    for scope,group in result["summaries"].items():
        p=group["paired_b_vs_a"]; d=p["first_exact_or_17"]
        lines.append(f"| {scope} | {d['improved']} | {d['degraded']} | {d['tied']} | {d['mean_delta']:+.3f} | {p['worse_final_gap']} |")
    lines += ["", "未在预算内命中记17。负查询差意味着B更早。小网格完整遍历的16次质量不是BO优势证据；关注nonexhaustive组及首次命中。",
        "", "## 逐例首次精确命中（3组种子）", "", "| 实例 | 域大小 | 可追加速度点 | 原标准版 | 配对A | 改进B |",
        "|---|---:|---:|---|---|---|"]
    for c in result["cases"]:
        lines.append(f"| {c['case']} | {c['domain_size']} | {c['clearance_only_points']} | " +
                     " | ".join(str([r["first_exact"] for r in c["runs"][arm]]) for arm in ("original","a","b"))+" |")
    lines += ["", "original与A/B的模型随机流路由不同；只有B−A隔离新增目标观测的影响。",
        "初次分叉时两组候选可行概率逐项相同；归一化不变，差异只能进入目标拟合/EI及后续路径。最优值只用于评分，不作为停止条件。",
        "analysis.json含首次分叉诊断、额外速度点、退化案例完整16步；search保留模型/随机状态，支持中断恢复。"]
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=SOURCE)
    p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--workers",type=int,default=10)
    args=p.parse_args()
    if args.workers<1:p.error("Positive worker count required")
    for key,value in _THREAD_ENV.items():
        if os.environ.get(key)!=value:p.error(f"Set {key}={value} before Python")
    manifest=prepare(args.source,args.output)
    jobs=[(str(args.output),c,arm,r,manifest["settings"],manifest["code_sha256"])
          for r in range(manifest["settings"]["replicates"]) for c in manifest["cases"] for arm in ARMS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run_one,job) for job in jobs]
        for n,future in enumerate(as_completed(futures),1):
            progress=dict(completed_runs=n,total_runs=len(jobs),**future.result())
            write_json(args.output/"progress.json",progress)
            if n%10==0 or n==len(jobs):print(json.dumps(progress),flush=True)
    result=analyze(args.output,manifest)
    (args.output/"report_zh.md").write_text(render(result))
    write_json(args.output/"completion.json",dict(complete=True,searches=len(jobs),new_backend_evaluations=0))


if __name__=="__main__":
    main()
