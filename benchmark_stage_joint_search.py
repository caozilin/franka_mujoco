"""Complete the pure-FK POST grid, then replay pinned Spearmint constrained EI.

Execution stays in run_trial/run_counterfactual_trial. This file only schedules
queries, checkpoints search state, and scores against the complete finite grid.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from tasktol.data.annotation_io import write_json
from analyze_paper_cbo import score_run
from benchmark_custom_layout_pre_grid import run_trial
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import SpearmintGridSearch, environment_manifest, pack, stable_seed, unpack
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_tolerance_corners import initial_design
from prepare_spearmint_reference import DEFAULT_CACHE

SOURCE = Path("analysis_results/post_first_corners_kinematic_5deg_20261009")
OUTPUT = Path("analysis_results/post_joint_grid_cbo_kinematic_5deg_20261009")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def trial_path(config, caps):
    key = "postgrasp_" + "_".join(f"{float(v):g}" for v in caps)
    return Path(config["root"])/"trials"/f"{key}.json"


def candidates(design):
    levels = design["levels_deg"]
    if len(levels) != 6 or any(not level or level[0] != 0 for level in levels):
        raise ValueError("Require six zero-inclusive direction grids")
    if any(any(not math.isfinite(v) or not 0 <= v <= 30 or
                   not math.isclose(v/5, round(v/5)) for v in level) or
           level != sorted(set(level)) for level in levels):
        raise ValueError("Require canonical five-degree levels within 0..30")
    result = [list(p) for p in product(*levels)]
    if len(result) != design["grid_point_count"]:
        raise ValueError("Incorrect grid size")
    if any(p not in result for p in design["initial_caps_deg"]):
        raise ValueError("Initial corner is not in the candidate grid")
    return result


def prepare(source, output, settings):
    source_manifest = read(source/"manifest.json")
    completion = read(source/"completion.json")
    if not completion["complete"]:
        raise ValueError("Initial-corner experiment is incomplete")
    fingerprint = code_fingerprint()
    cases = []
    for config in source_manifest["configs"]:
        identity = {k:v for k,v in config.items() if k != "config_sha256"}
        if digest(identity) != config["config_sha256"] or config["code_sha256"] != fingerprint:
            raise ValueError("Source configuration/code has changed")
        if (config.get("execution_mode") != "kinematic" or config["search_stage"] != "postgrasp"
                or any(config["fixed_pre_caps_deg"]) or config["step_deg"] != 5
                or config["clearance_m"] != 0.005):
            raise ValueError("This experiment requires pure FK POST/PRE0 and 5-degree, 5-mm annotation")
        if config["snapshot"] and sha(config["snapshot"]) != config["snapshot_sha256"]:
            raise ValueError("Original layout snapshot changed")
        path = Path(config["root"])/"initial_design.json"
        design = read(path)
        expected = initial_design(design["measured_peak_directional_deg"], config["stage_mask"], 5)
        if any(design[k] != v for k,v in expected.items()):
            raise ValueError("Initial design disagrees with measured peak protocol")
        domain = candidates(design)
        if len(design["initial_caps_deg"]) > settings["budget"]:
            raise ValueError("Budget must cover every prescribed initial corner")
        cases.append(dict(case=config["case_id"], config=config, design=design,
                          initial_design_sha256=sha(path), grid_size=len(domain)))
    manifest = dict(source=str(source.resolve()), source_manifest_sha256=sha(source/"manifest.json"),
                    runner_sha256=sha(__file__), backend_code_sha256=fingerprint,
                    settings=settings, cases=cases, total_grid_points=sum(c["grid_size"] for c in cases),
                    stage="postgrasp", pre_fixed_deg=[0]*6, execution_mode="kinematic",
                    bo_scoring="oracle optimum used only after searches; never a stopping rule",
                    grid_order="numeric lexicographic signed-direction coordinates",
                    probe_cost_per_case=1, cached_trials_count_as_search_queries=True)
    target = output/"manifest.json"
    if target.exists() and read(target) != manifest:
        raise ValueError("Changed experiment manifest; use a separate output directory")
    write_json(target, manifest)
    return manifest


def compact_trial(row, config, caps):
    if row["runtime_error"]:
        raise RuntimeError(row.get("error", "Runtime-error trial"))
    if row["config_sha256"] != config["config_sha256"] or row["post_caps_deg"] != caps or any(row["pre_caps_deg"]):
        raise ValueError("Wrong trial configuration or actual bounds")
    payload = row["rollout"]
    if payload["execution_mode"] != "kinematic" or payload["physics_steps"] != 0:
        raise ValueError("Nonkinematic observation")
    minimum = payload["robot_table_clearance"]["distribution"]["minimum_m"]
    velocity = row["velocity_rad_s"]
    if row["success"]:
        if not row["trajectory_complete"] or minimum is None or minimum < 0.005 or velocity is None or not math.isfinite(velocity):
            raise ValueError("Invalid successful trajectory")
    elif velocity is not None:
        raise ValueError("Failed point has a qualified objective")
    path = trial_path(config, caps)
    return dict(post_caps_deg=caps, pre_caps_deg=[0]*6,
                **{k:row[k] for k in ("point_key", "success", "task_success", "reason", "velocity_rad_s", "trajectory_complete")},
                minimum_clearance_m=minimum, raw_trial_path=str(path.resolve()), raw_trial_sha256=sha(path))


def grid_one(job):
    config, caps = job
    start = time.monotonic()
    was_cached = trial_path(config, caps).exists()
    row = run_trial(config, caps)
    return config["case_id"], compact_trial(row, config, caps), was_cached, time.monotonic()-start


def run_grid(output, manifest, workers):
    jobs = []
    points = {c["case"]:[] for c in manifest["cases"]}
    total = manifest["total_grid_points"]
    cached, new = 0, 0
    start = time.monotonic()
    for case in manifest["cases"]:
        for caps in candidates(case["design"]):
            path = trial_path(case["config"], caps)
            if path.exists():
                points[case["case"]].append(compact_trial(read(path), case["config"], caps))
                cached += 1
            else:
                jobs.append((case["config"], caps))
    # Point-level scheduling avoids leaving the 245-point case on one worker.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(grid_one, job) for job in jobs]
        for future in as_completed(futures):
            case_id, point, reused, seconds = future.result()
            points[case_id].append(point)
            new += not reused
            cached += reused
            done = sum(map(len, points.values()))
            progress = dict(phase="grid", completed_points=done, total_points=total,
                            newly_solved_this_invocation=new, reused_this_invocation=cached,
                            elapsed_seconds=time.monotonic()-start)
            write_json(output/"progress.json", progress)
            if done % 20 == 0 or done == total:
                print(json.dumps(progress), flush=True)
    summaries = []
    for case in manifest["cases"]:
        rows = sorted(points[case["case"]], key=lambda p:tuple(p["post_caps_deg"]))
        if [r["post_caps_deg"] for r in rows] != candidates(case["design"]):
            raise ValueError("Missing/duplicate grid points")
        path = output/"reference"/case["case"]/"grid_points.json"
        write_json(path, dict(case=case["case"], grid_config=case, points=rows))
        best = min((p for p in rows if p["success"]), key=lambda p:(p["velocity_rad_s"], p["post_caps_deg"]), default=None)
        summaries.append(dict(case=case["case"], grid_size=len(rows),
                              successful_points=sum(p["success"] for p in rows), optimum=best,
                              failure_reasons=dict(Counter(p["reason"] for p in rows if not p["success"]))))
    write_json(output/"grid_summary.json", dict(complete=True, total_points=total, cases=summaries,
                 newly_solved_this_invocation=new, reused_this_invocation=cached, wall_seconds=time.monotonic()-start))
    return summaries


def read_oracle(path):
    data = read(path)
    rows = data["points"]
    expected = candidates(data["grid_config"]["design"])
    if [r["post_caps_deg"] for r in rows] != expected:
        raise ValueError("Oracle must cover the complete canonical Cartesian grid")
    for row in rows:
        v = row["velocity_rad_s"]
        if any(row["pre_caps_deg"]) or (row["success"] and (v is None or not math.isfinite(v) or v < 0)) or (not row["success"] and v is not None):
            raise ValueError("Invalid oracle observation")
    return data, rows


def bo_one(job):
    output, path, replicate, settings = job
    output, path = Path(output), Path(path)
    data, rows = read_oracle(path)
    case = data["case"]
    seed = stable_seed(settings["master_seed"], case, replicate)
    config = dict(case=case, replicate=replicate, search_seed=seed, reference_sha256=sha(path),
                  candidate_stage="postgrasp", initial_caps_deg=data["grid_config"]["design"]["initial_caps_deg"],
                  **settings)
    identity = digest(config)
    target = output/"search"/case/f"cbo_{replicate:03d}.json"
    state, elapsed = None, 0.0
    if target.exists():
        saved = read(target)
        if saved["config_sha256"] != identity:
            raise ValueError("Changed BO checkpoint configuration/oracle")
        state, elapsed = unpack(saved["state"]), saved["compute_seconds"]
    search = SpearmintGridSearch([r["post_caps_deg"] for r in rows], seed,
        initial_caps=config["initial_caps_deg"], cache=Path(settings["cache"]), state=state,
        objective_normalization="initial_feasible", burnin=settings["burnin"], mcmc_iters=settings["mcmc_iters"])
    # Oracle access occurs only AFTER ask; neither optimum nor future labels
    # enter the model, initial design, normalization, or termination condition.
    while len(search.state["observations"]) < min(settings["budget"], len(rows)):
        start = time.monotonic()
        i = search.ask()
        outcome = rows[i]
        search.tell(i, outcome["success"], outcome["velocity_rad_s"])
        observation = search.state["observations"][-1]
        # The reused generic search historically labels its candidate coords
        # PRE. Correct metadata for this POST experiment without changing GP/EI.
        observation["post_caps_deg"] = observation.pop("pre_caps_deg")
        observation["pre_caps_deg"] = [0]*6
        observation["reason"] = outcome["reason"]
        elapsed += time.monotonic()-start
        write_json(target, dict(config=config, config_sha256=identity, compute_seconds=elapsed,
                                state=pack(search.state)))
    return dict(case=case, replicate=replicate, queries=len(search.state["observations"]), compute_seconds=elapsed)


def analyze(output, manifest):
    settings = manifest["settings"]
    results = []
    for case in manifest["cases"]:
        path = output/"reference"/case["case"]/"grid_points.json"
        _, rows = read_oracle(path)
        optimum = min((r["velocity_rad_s"] for r in rows if r["success"]), default=None)
        initials = case["design"]["initial_caps_deg"]
        initial_rows = [next(r for r in rows if r["post_caps_deg"]==p) for p in initials]
        initial_best = min((r["velocity_rad_s"] for r in initial_rows if r["success"]), default=None)
        best = min((r for r in rows if r["success"]), key=lambda r:(r["velocity_rad_s"],r["post_caps_deg"]), default=None)
        item = dict(case=case["case"], domain_size=len(rows), optimum_velocity_rad_s=optimum,
                    optimum_point=best, initial_best_velocity_rad_s=initial_best, initial_queries=len(initials), runs=[])
        for replicate in range(settings["replicates"]):
            cp = output/"search"/case["case"]/f"cbo_{replicate:03d}.json"
            saved = read(cp)
            if saved["config_sha256"] != digest(saved["config"]) or saved["config"]["reference_sha256"] != sha(path):
                raise ValueError("Invalid checkpoint/oracle fingerprints")
            obs = unpack(saved["state"])["observations"]
            if len(obs) != min(settings["budget"], len(rows)) or len({o["index"] for o in obs}) != len(obs):
                raise ValueError("Incomplete or duplicate BO queries")
            if [o["post_caps_deg"] for o in obs[:len(initials)]] != initials:
                raise ValueError("Changed BO initial order")
            for o in obs:
                if any(o[k] != rows[o["index"]][k] for k in ("success", "velocity_rad_s", "pre_caps_deg", "post_caps_deg", "reason")):
                    raise ValueError("BO observation differs from its queried oracle point")
            best_observation = min((o for o in obs if o["success"]), key=lambda o:(o["velocity_rad_s"],o["post_caps_deg"]), default=None)
            scores = {str(b):score_run(obs, optimum, b, len(rows)) for b in sorted(set((min(8,settings["budget"]),settings["budget"])))}
            def first_hit(tolerance):
                return next((i+1 for i,o in enumerate(obs) if o["success"] and optimum is not None and
                             o["velocity_rad_s"] <= optimum*(1+tolerance)+1e-9), None)
            item["runs"].append(dict(replicate=replicate, queries=len(obs), scores=scores,
                first_exact=first_hit(0), first_within_1pct=first_hit(0.01),
                best_point=best_observation, compute_seconds=saved["compute_seconds"]))
        results.append(item)
    summaries = {}
    for label, chosen in (("all",results), ("nonexhaustive",[c for c in results if c["domain_size"]>settings["budget"]])):
        runs = [r for c in chosen for r in c["runs"]]
        if not runs:
            continue
        scores = [r["scores"][str(settings["budget"])] for r in runs]
        summaries[label] = dict(cases=len(chosen), runs=len(runs),
            **{k:float(np.mean([s[k] for s in scores])) for k in ("exact","within_1pct","within_5pct","queries","relative_gap")},
            exact_runs=sum(s["exact"] for s in scores), near1pct_runs=sum(s["within_1pct"] for s in scores),
            all_replicates_exact_cases=sum(all(r["scores"][str(settings["budget"])]["exact"] for r in c["runs"]) for c in chosen),
            any_replicate_exact_cases=sum(any(r["scores"][str(settings["budget"])]["exact"] for r in c["runs"]) for c in chosen),
            model_compute_seconds=sum(r["compute_seconds"] for r in runs))
    result = dict(complete=True, grid_points=sum(c["domain_size"] for c in results), cases=results,
                  summaries=summaries, query_budget=settings["budget"], replicates=settings["replicates"],
                  bo_queries_per_replicate=sum(min(settings["budget"],c["domain_size"]) for c in results),
                  audit=dict(complete_grid=True, observed_values_match_oracle=True, initial_order_verified=True,
                             no_repeated_queries=True, objective_normalization="initial_feasible frozen",
                             optimum_used_only_for_scoring=True))
    write_json(output/"analysis.json", result)
    return result


def render(result):
    lines = ["# 纯运动学 POST 联合穷举与 Spearmint CBO", "",
        f"33例，PRE固定0，5°网格，总计{result['grid_points']}个组合。",
        f"每例CBO {result['replicates']}组固定种子，最多{result['query_budget']}查询（含初始角点）；每组共{result['bo_queries_per_replicate']}查询。",
        "30°释放探测每例另计一次，两种方法都需要；缓存结果仍计查询次数。穷举记录作为查询oracle，CBO不读取未来标签/速度或最优点。",
        "采用已有固定作者Spearmint标准约束EI，100 burn-in、10 MCMC samples；初始点取既定角点，归一化只用成功初始点并固定。",
        "成功需完整FK求解、机械臂碰撞检查通过且最小桌面净空≥5mm。无物理步进，不是物体操作成功率。失败无合格速度。",
        "", "| 范围 | 实例/搜索次数 | 精确命中 | ≤1% | ≤5% | 平均查询 | 平均速度差距 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for scope,s in result["summaries"].items():
        lines.append(f"| {scope} | {s['cases']}/{s['runs']} | {s['exact_runs']}/{s['runs']} | {s['near1pct_runs']}/{s['runs']} | "
                     f"{100*s['within_5pct']:.2f}% | {s['queries']:.2f} | {100*s['relative_gap']:.4f}% |")
    lines += ["", "nonexhaustive仅统计网格大于查询预算的实例，避免小网格全查完抬高BO命中率。精确最优数值容差1e-9 rad/s。",
        "", "| 实例 | 网格 | 穷举最优POST上限° | 最优速度rad/s | 初始最好速度 | CBO精确命中 | CBO≤1% | 首次精确查询 |",
        "|---|---:|---|---:|---:|---:|---:|---|"]
    for c in result["cases"]:
        runs=c["runs"]
        exact=sum(r["scores"][str(result["query_budget"])]["exact"] for r in runs)
        near=sum(r["scores"][str(result["query_budget"])]["within_1pct"] for r in runs)
        lines.append(f"| {c['case']} | {c['domain_size']} | {c['optimum_point']['post_caps_deg']} | "
                     f"{c['optimum_velocity_rad_s']:.9f} | {c['initial_best_velocity_rad_s']:.9f} | {exact}/{len(runs)} | {near}/{len(runs)} | {[r['first_exact'] for r in runs]} |")
    lines += ["", "最优只指30°探测得到、向上取整5°并限制30°的当前有限POST盒；不覆盖盒外，未优化PRE。",
              "运行中断可恢复：每点原始trial复用；每次BO tell后保存模型超参数和完整RNG状态。固定条件下采样顺序可复现。",
              "全量原始轨迹结果保存在上一轮纯运动学目录的trials中；本轮reference逐点保存其路径和SHA256。",
              "来源脚本 benchmark_stage_joint_search.py；manifest.json保存配置、来源和作者实现指纹。"]
    return "\n".join(lines)+"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=SOURCE)
    p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--phase",choices=("all","grid","bo"),default="all")
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--budget",type=int,default=16)
    p.add_argument("--replicates",type=int,default=3)
    p.add_argument("--master-seed",type=int,default=20261009)
    p.add_argument("--cache",type=Path,default=DEFAULT_CACHE)
    args=p.parse_args()
    if min(args.workers,args.budget,args.replicates)<=0:
        p.error("Positive counts required")
    for key,value in _THREAD_ENV.items():
        if os.environ.get(key)!=value:
            p.error(f"Set {key}={value} before Python")
    settings=dict(budget=args.budget,replicates=args.replicates,master_seed=args.master_seed,
                  burnin=100,mcmc_iters=10,cache=str(args.cache.resolve()),
                  objective_normalization="initial_feasible",environment=environment_manifest(args.cache),
                  objective="successful pure-FK mean joint-L2 velocity, minimize",constraint="complete and collision-free and >=5mm")
    manifest=prepare(args.source,args.output,settings)
    if args.phase in ("all","grid"):
        run_grid(args.output,manifest,args.workers)
    if args.phase in ("all","bo"):
        if not read(args.output/"grid_summary.json")["complete"]:
            raise ValueError("Complete the grid first")
        jobs=[(str(args.output),str(args.output/"reference"/c["case"]/"grid_points.json"),r,settings)
              for r in range(args.replicates) for c in manifest["cases"]]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(bo_one,job) for job in jobs]
            for done,future in enumerate(as_completed(futures),1):
                progress=dict(phase="bo",completed_runs=done,total_runs=len(jobs),**future.result())
                write_json(args.output/"progress.json",progress)
                print(json.dumps(progress),flush=True)
        result=analyze(args.output,manifest)
        (args.output/"report_zh.md").write_text(render(result))
        write_json(args.output/"completion.json",dict(complete=True,grid_points=manifest["total_grid_points"],
            bo_runs=len(jobs),budget=args.budget,replicates=args.replicates))


if __name__=="__main__":
    main()
