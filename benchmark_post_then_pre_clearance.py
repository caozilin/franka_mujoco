"""Small POST-first experiment, then paired PRE CEI with clearance-only speeds.

All real evaluations use run_trial and the maintained FK backend. Search only
sees queried outcomes; optional exhaustive PRE truth is collected AFTER search.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import os
import time

import numpy as np

from tasktol.data.annotation_io import discover, write_json
from analyze_paper_cbo import score_run
from benchmark_custom_layout_pre_grid import DIRECTIONS, run_trial
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import SpearmintGridSearch, environment_manifest, pack, stable_seed, unpack
from benchmark_paper_cbo_clearance_only import ClearanceOnlySearch, OUTCOME_KEYS, clearance_only
from benchmark_paper_cbo_small import CASES as SMALL_CASES
from benchmark_seed_pre_grid_prior import TASK_IDS, code_fingerprint
from benchmark_stage_clearance_compare import rich_row
from benchmark_stage_joint_search import candidates, digest, read, sha
from benchmark_stage_tolerance_corners import initial_design, stage_config
from prepare_spearmint_reference import DEFAULT_CACHE
from tasktol.simulation.layouts import CUSTOM_LAYOUT_ROOT

OUTPUT = Path("analysis_results/post_then_pre_clearance_kinematic_20261009")
PROTOCOL = Path("experiment_records/2026-10-09_post_then_pre_clearance/protocol_zh.md")
ARMS = ("a", "b")
HISTORY_COHORT = Path("analysis_results/seed_pre_grid_prior_5deg_20261007/manifest.json")


def immutable_json(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f"Changed experiment configuration: {path}")
    write_json(path, value)


def additional_seeds(history, excluded, per_task=15):
    """Prespecified enrichment: 8 prior failures, 7 degradations, then fill."""
    result = {}
    for task in TASK_IDS:
        rows = [r for r in history["cohort"][task] if f"{task}/seed_{r['seed']:03d}" not in excluded]
        failed = sorted((r for r in rows if r["selection_category"]=="historical_full30_failed"),key=lambda r:r["seed"])
        worse = sorted((r for r in rows if r["selection_category"]=="historical_velocity_worse"),
            key=lambda r:(-r["relative_change_vs_strict"],r["seed"]))
        selected = failed[:(per_task+1)//2] + worse[:per_task//2]
        seen = {r["seed"] for r in selected}
        for row in failed+worse+sorted(rows,key=lambda r:r["seed"]):
            if len(selected)==per_task:break
            if row["seed"] not in seen:
                selected.append(row)
                seen.add(row["seed"])
        if len(selected)!=per_task:
            raise ValueError("Insufficient additional historical seeds")
        result.update({f"{task}/seed_{r['seed']:03d}":r for r in selected})
    return result


def cohort(layout_root):
    custom = {f"{c['task_id']}/{c['layout_name']}": c for c in discover(layout_root)}
    excluded = set(SMALL_CASES) | set(custom)
    additional = additional_seeds(read(HISTORY_COHORT), excluded)
    identifiers = sorted(excluded | set(additional))
    result = []
    for name in identifiers:
        old_root = Path("analysis_results") / (
            "custom_layout_pre_grid_5deg_20261007" if "/layout_" in name else
            "seed_pre_grid_prior_5deg_20261007") / name
        source = old_root / "grid_config.json"
        old = read(source)
        case = custom.get(name, old["case"])
        result.append(dict(case=name, task=case, pre_mask=old["pre_mask"], post_mask=old["post_mask"],
            original_config=str(source.resolve()), original_config_sha256=sha(source),
            is_custom=name in custom, in_previous_small=name in SMALL_CASES,
            additional_history=additional.get(name)))
    return result


def initialize(output, layout_root, settings):
    if settings["budget"] < 14:
        raise ValueError("Budget must cover all possible 2+2k initial corners")
    cases = cohort(layout_root)
    fingerprint = code_fingerprint()
    for case in cases:
        root = output / "cases" / case["case"]
        task = case["task"]
        snapshot = None
        if case["is_custom"]:
            source = Path(task["source_path"])
            if sha(source) != task["layout_sha256"]:
                raise ValueError("Changed custom layout")
            snapshot = root / "layout.json"
            immutable_json(snapshot, read(source))
        case["base"] = dict(case=task, case_id=case["case"],
            snapshot=str(snapshot.resolve()) if snapshot else None,
            snapshot_sha256=sha(snapshot) if snapshot else None,
            pre_mask=case["pre_mask"], post_mask=case["post_mask"],
            step_deg=5, clearance_m=.005, record_robot_table_clearance=True,
            constraint_only_clearance_recording=True, direction_order=list(DIRECTIONS),
            frame_mode="realtime_nominal", objective="squared_delta_q_only; EMA release=0",
            preset_horizon=1, ipopt_max_iterations=20, ipopt_max_cpu_time_s=1e6,
            execution_mode="kinematic", code_sha256=fingerprint,
            clearance_domain="solved_joint_positions_10hz_fk; no physics/interpolation",
            task_success_semantics="kinematic feasibility, not physical placement")
        config = stage_config(case["base"], "postgrasp", root / "post")
        config["config_sha256"] = digest(config)
        immutable_json(Path(config["root"]) / "base_config.json", config)
        case["post_config"] = config
    code = {p:sha(p) for p in (__file__, "benchmark_stage_tolerance_corners.py",
        "benchmark_stage_joint_search.py", "benchmark_stage_clearance_compare.py",
        "benchmark_paper_cbo_clearance_only.py", "benchmark_paper_cbo_ablation.py")}
    manifest = dict(cases=cases, settings=settings, code_sha256=code,
        environment=environment_manifest(Path(settings["cache"])), protocol_sha256=sha(PROTOCOL),
        backend_code_sha256=fingerprint, layout_root=str(layout_root.resolve()),
        history_cohort_sha256=sha(HISTORY_COHORT), additional_cases_per_task=15,
        post_policy="one ordinary Spearmint CEI, repeat0; best observed feasible only; PRE0",
        pre_policy="same selected POST; A/B independent model RNG; only B retains clearance-only speeds",
        stages=["postgrasp", "pregrasp"], reference_collected_after_all_searches=True)
    immutable_json(output / "manifest.json", manifest)
    return manifest


def trial_file(config, caps):
    return Path(config["root"]) / "trials" / (
        config["search_stage"] + "_" + "_".join(f"{float(v):g}" for v in caps) + ".json")


def observe(config, caps):
    row = run_trial(config, caps, retry_runtime_errors=True)
    if row["runtime_error"]:
        raise RuntimeError(row["error"])
    if row["config_sha256"] != config["config_sha256"]:
        raise ValueError("Wrong trial config")
    expected = (config["fixed_pre_caps_deg"], caps) if config["search_stage"] == "postgrasp" else (
        caps, config["fixed_post_caps_deg"])
    if (row["pre_caps_deg"], row["post_caps_deg"]) != expected:
        raise ValueError("Wrong actual PRE/POST bounds")
    keys = ("point_key", "pre_caps_deg", "post_caps_deg", "success", "task_success",
            "reason", "velocity_rad_s", "trajectory_complete")
    result = rich_row({k:row[k] for k in keys}, row)
    path = trial_file(config, caps)
    result.update(raw_trial_path=str(path.resolve()), raw_trial_sha256=sha(path))
    return result


def probe_design(config):
    probe = run_trial(config, None, retry_runtime_errors=True)
    if probe["runtime_error"]:
        raise RuntimeError(probe["error"])
    stat = probe["rollout"]["release_statistics"][config["search_stage"]]
    design = initial_design(stat["peak_directional_deg"], config["stage_mask"], 5)
    design.update(stage=config["search_stage"], baseline_success=probe["success"],
        baseline_reason=probe["reason"], baseline_complete=probe["trajectory_complete"],
        baseline_stage_samples=stat["samples"],
        grid_point_count=int(np.prod([len(x) for x in design["levels_deg"]])))
    immutable_json(Path(config["root"]) / "initial_design.json", design)
    return design


def search_stage(config, design, settings, code, *, arm="post", repeat=0,
                 stop_velocity_below=None):
    """Query the real maintained backend after ask; no future outcomes loaded."""
    domain = candidates(design)
    if len(design["initial_caps_deg"]) > settings["budget"]:
        raise ValueError("Initial design exceeds budget")
    stage = config["search_stage"]
    if (stage == "postgrasp") != (arm == "post") or arm not in ("post", "a", "b"):
        raise ValueError("POST must use ordinary BO; PRE requires arm A or B")
    seed = stable_seed(settings["master_seed"], config["case_id"], stage, repeat)
    search_config = dict(stage_config_sha256=config["config_sha256"], design_sha256=digest(design),
        arm=arm, repeat=repeat, search_seed=seed, settings=settings, code_sha256=code,
        retain_clearance_only=arm=="b", independent_model_rng=stage=="pregrasp")
    if stop_velocity_below is not None:
        if not np.isfinite(stop_velocity_below) or stop_velocity_below <= 0:
            raise ValueError("Early witness threshold must be a finite positive velocity")
        search_config.update(stop_velocity_below_rad_s=float(stop_velocity_below),
            stop_epsilon_rad_s=1e-12, stop_only_after_initial_design=True)
    target = Path(config["root"]) / "search" / f"{arm}_{repeat:03d}.json"
    state, elapsed = None, 0.
    if target.exists():
        saved = read(target)
        if saved["config_sha256"] != digest(search_config):
            raise ValueError("Changed search checkpoint")
        state, elapsed = unpack(saved["state"]), saved["compute_seconds"]
        for o in state["observations"]:
            if sha(o["raw_trial_path"]) != o["raw_trial_sha256"]:
                raise ValueError("Changed queried trial")
    kwargs = dict(cache=Path(settings["cache"]), initial_caps=design["initial_caps_deg"],
        objective_normalization="initial_feasible", burnin=settings["burnin"],
        mcmc_iters=settings["mcmc_iters"], state=state)
    search = (SpearmintGridSearch(domain, seed, **kwargs) if arm=="post" else
              ClearanceOnlySearch(domain, seed, retain=arm=="b", reburn=False, **kwargs))
    while len(search.state["observations"]) < min(settings["budget"], len(domain)):
        if (stop_velocity_below is not None
                and len(search.state["observations"]) >= len(design["initial_caps_deg"])
                and any(o["success"] and o["velocity_rad_s"] < stop_velocity_below - 1e-12
                        for o in search.state["observations"])):
            break
        started = time.monotonic()
        index = search.ask()
        row = observe(config, domain[index])
        if arm == "post":
            search.tell(index, row["success"], row["velocity_rad_s"])
        else:
            search.tell_outcome(index, row)
        # The shared search's coordinate label is PRE; explicitly record both
        # actual stage boxes so a POST observation cannot masquerade as PRE.
        search.state["observations"][-1].update(row)
        elapsed += time.monotonic() - started
        write_json(target, dict(config=search_config, config_sha256=digest(search_config),
            state=pack(search.state), compute_seconds=elapsed))
    return search.state


def best_observation(observations):
    return min((o for o in observations if o["success"]),
        key=lambda o:(o["velocity_rad_s"], o["index"]), default=None)


def run_case(job):
    case, settings, code = job
    started = time.monotonic()
    post = case["post_config"]
    post_design = probe_design(post)
    post_state = search_stage(post, post_design, settings, code)
    selected = best_observation(post_state["observations"])
    root = Path(post["root"]).parent
    selection = dict(case=case["case"], selected_post_caps_deg=selected["post_caps_deg"] if selected else None,
        selected_post_velocity_rad_s=selected["velocity_rad_s"] if selected else None,
        selected_query=post_state["observations"].index(selected)+1 if selected else None,
        post_queries=len(post_state["observations"]), post_design=post_design,
        post_search_sha256=sha(Path(post["root"])/"search/post_000.json"),
        selection_scope="best observed feasible at POST budget; not exhaustive optimum")
    immutable_json(root / "post_selection.json", selection)
    if selected is None:
        result = dict(selection, status="no_feasible_post_within_budget; PRE not run")
    else:
        config = stage_config(case["base"], "pregrasp", root / "pre",
            fixed_post=selected["post_caps_deg"])
        config["config_sha256"] = digest(config)
        immutable_json(Path(config["root"]) / "base_config.json", config)
        design = probe_design(config)
        for repeat in range(settings["replicates"]):
            for arm in ARMS:
                search_stage(config, design, settings, code, arm=arm, repeat=repeat)
        result = dict(selection, status="searches_complete", pre_config=config, pre_design=design,
            pre_searches=2*settings["replicates"], pre_queries_per_search=min(settings["budget"], design["grid_point_count"]))
    write_json(root / "search_summary.json", result)
    return dict(case=case["case"], status=result["status"], post_domain=post_design["grid_point_count"],
        pre_domain=result.get("pre_design",{}).get("grid_point_count"), elapsed_seconds=time.monotonic()-started)


def reference_point(job):
    config, caps = job
    return dict(case=config["case_id"], point=observe(config, caps))


def collect_references(output, manifest, workers):
    jobs, summaries = [], {}
    for case in manifest["cases"]:
        result = read(output/"cases"/case["case"]/"search_summary.json")
        if result["status"] != "searches_complete":
            continue
        design = result["pre_design"]
        if design["grid_point_count"] > manifest["settings"]["reference_limit"]:
            write_json(output/"cases"/case["case"]/"pre/reference_status.json",
                dict(exhaustive=False, reason="pre_grid_exceeds_prespecified_reference_limit",
                     grid_point_count=design["grid_point_count"]))
            continue
        jobs.extend((result["pre_config"], caps) for caps in candidates(design))
        summaries[case["case"]] = dict(config=result["pre_config"], design=design, points=[])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(reference_point, job) for job in jobs]
        for n, future in enumerate(as_completed(futures),1):
            result = future.result()
            summaries[result["case"]]["points"].append(result["point"])
            write_json(output/"progress_reference.json", dict(completed=n,total=len(jobs),case=result["case"]))
            if n % 20 == 0 or n == len(jobs):
                print(json.dumps(dict(phase="reference", completed=n, total=len(jobs))),flush=True)
    for name, result in summaries.items():
        result["points"].sort(key=lambda r:r["pre_caps_deg"])
        result["exhaustive"] = True
        immutable_json(output/"cases"/name/"pre/grid_points.json", result)


def trace_score(state, optimum, budget, domain_size):
    obs = state["observations"]
    def first(factor):
        return next((i+1 for i,o in enumerate(obs) if o["success"] and optimum is not None and
            o["velocity_rad_s"] <= optimum*factor+1e-9), None)
    return dict(first_exact=first(1), first_within_1pct=first(1.01),
        first_exact_censored=first(1) or budget+1, first_1pct_censored=first(1.01) or budget+1,
        scores={str(b):score_run(obs, optimum,b,domain_size) for b in (8,budget)},
        extra_objectives_used=len({i for d in state.get("diagnostics",[]) for i in d["added_clearance_indices"]}))


def analyze(output, manifest):
    settings, items, divergences, degraded = manifest["settings"], [], [], []
    for case in manifest["cases"]:
        root = output/"cases"/case["case"]
        summary = read(root/"search_summary.json")
        item = dict(case=case["case"], custom=case["is_custom"], previous_small=case["in_previous_small"],
            selected_post_caps_deg=summary["selected_post_caps_deg"],status=summary["status"])
        if summary["status"] != "searches_complete":
            items.append(item)
            continue
        config, design = summary["pre_config"], summary["pre_design"]
        ref_path = root/"pre/grid_points.json"
        rows = read(ref_path)["points"] if ref_path.exists() else None
        optimum = min((r["velocity_rad_s"] for r in rows if r["success"]),default=None) if rows else None
        item.update(domain_size=design["grid_point_count"],exhaustive_reference=rows is not None,
            optimum_velocity_rad_s=optimum, effective_dimensions=design["effective_dimensions"],
            clearance_only_grid_points=sum(clearance_only(r) for r in rows) if rows else None,
            feasible_grid_points=sum(r["success"] for r in rows) if rows else None, runs={a:[] for a in ARMS})
        if rows is not None and [r["pre_caps_deg"] for r in rows] != candidates(design):
            raise ValueError("Incomplete or unordered PRE reference")
        for repeat in range(settings["replicates"]):
            states = {}
            for arm in ARMS:
                saved = read(root/"pre/search"/f"{arm}_{repeat:03d}.json")
                if saved["config_sha256"] != digest(saved["config"]):
                    raise ValueError("Checkpoint fingerprint mismatch")
                state = states[arm] = unpack(saved["state"])
                obs = state["observations"]
                if len(obs) != min(settings["budget"],design["grid_point_count"]) or len({o["index"] for o in obs}) != len(obs):
                    raise ValueError("Incomplete/repeated PRE search")
                if [o["pre_caps_deg"] for o in obs[:len(design["initial_caps_deg"])]] != design["initial_caps_deg"]:
                    raise ValueError("Changed initial design")
                for o in obs:
                    if o["post_caps_deg"] != summary["selected_post_caps_deg"] or sha(o["raw_trial_path"]) != o["raw_trial_sha256"]:
                        raise ValueError("Wrong selected POST or changed trial")
                    if rows is not None and any(o[k] != rows[o["index"]][k] for k in OUTCOME_KEYS+("success","velocity_rad_s","pre_caps_deg","post_caps_deg","reason")):
                        raise ValueError("Observed trial differs from PRE oracle")
                for d in state["diagnostics"]:
                    selected_rows = [obs[next(j for j,o in enumerate(obs) if o["index"]==i)] for i in d["objective_indices"]]
                    if any(not o["success"] and (arm=="a" or not clearance_only(o)) for o in selected_rows):
                        raise ValueError("Invalid objective observation")
                    anchor = state["objective_normalization"]
                    if "standardization_mean" in d and (d["standardization_mean"],d["standardization_scale"]) != (anchor["offset_rad_s"],anchor["scale_rad_s"]):
                        raise ValueError("Normalization drift")
                item["runs"][arm].append(dict(repeat=repeat,**trace_score(state,optimum,settings["budget"],design["grid_point_count"])))
            a,b = states["a"],states["b"]
            if a["objective_normalization"] != b["objective_normalization"]:
                raise ValueError("Unpaired normalization")
            first = next((i for i,(x,y) in enumerate(zip(a["observations"],b["observations"])) if x["index"]!=y["index"]),None)
            if first is not None:
                ds = {arm:next(d for d in states[arm]["diagnostics"] if d["after_queries"]==first) for arm in ARMS}
                if ds["a"]["probability_feasible"] != ds["b"]["probability_feasible"] or not ds["b"]["added_clearance_indices"]:
                    raise ValueError("First divergence has a constraint RNG confound or no added information")
                divergences.append(dict(case=case["case"],repeat=repeat,query=first+1,
                    diagnostics=ds,a_choice=a["observations"][first],b_choice=b["observations"][first]))
            if rows is not None and not item["clearance_only_grid_points"] and a["observations"]!=b["observations"]:
                raise ValueError("No-extra-information traces differ")
            sa,sb = item["runs"]["a"][-1],item["runs"]["b"][-1]
            va,vb = sa["scores"][str(settings["budget"])]["best_speed"],sb["scores"][str(settings["budget"])]["best_speed"]
            worse = va is not None and (vb is None or vb>va+1e-9)
            if worse or (optimum is not None and sb["first_exact_censored"]>sa["first_exact_censored"]):
                degraded.append(dict(case=case["case"],repeat=repeat,worse_final_speed=worse,
                    a_score=sa,b_score=sb,a_trace=a["observations"],b_trace=b["observations"]))
        items.append(item)
    scored = [i for i in items if i.get("exhaustive_reference") and i["optimum_velocity_rad_s"] is not None]
    groups = {"all_feasible_reference":scored,"custom": [i for i in scored if i["custom"]],
        "previous_small": [i for i in scored if i["previous_small"]],
        "nonexhaustive_with_extra": [i for i in scored if i["domain_size"]>settings["budget"] and i["clearance_only_grid_points"]]}
    totals = {}
    for name, selected in groups.items():
        if not selected:
            continue
        runs = {arm:[r for i in selected for r in i["runs"][arm]] for arm in ARMS}
        totals[name] = dict(cases=len(selected),runs=len(runs["a"]),methods={})
        for arm, rs in runs.items():
            totals[name]["methods"][arm] = dict(mean_first_exact=float(np.mean([r["first_exact_censored"] for r in rs])),
                mean_first_1pct=float(np.mean([r["first_1pct_censored"] for r in rs])),
                extra_objectives_used=sum(r["extra_objectives_used"] for r in rs),
                budgets={str(b):{k:sum(r["scores"][str(b)][k] for r in rs) for k in ("found_feasible","exact","within_1pct")} for b in (8,settings["budget"])})
        deltas = [b["first_exact_censored"]-a["first_exact_censored"] for a,b in zip(runs["a"],runs["b"])]
        totals[name]["paired"] = dict(improved=sum(d<0 for d in deltas),degraded=sum(d>0 for d in deltas),tied=sum(d==0 for d in deltas),mean_delta=float(np.mean(deltas)))
    result = dict(complete=True,cases=items,summaries=totals,divergences=divergences,degraded_runs=degraded,
        failure_reasons=dict(Counter(i["status"] for i in items)),
        audit=dict(post_selected_only_from_queried_feasible=True,post_fixed_within_each_pair=True,
            pre_initials_paired=True,normalization_fixed_and_paired=True,only_clearance_only_speeds_added=True,
            classifier_identical_at_first_divergence=True,truth_collected_after_searches=True,
            execution_mode="kinematic",physics_steps=0))
    write_json(output/"analysis.json",result)
    return result


def render(result):
    lines = ["# POST普通CBO先行、PRE净空失败速度配对实验", "",
        "全部12个自定义布局及之前小样本3个随机seed，再加4任务各15个不同历史seed，共75例；纯运动学，5°上取整盒，上限30°。",
        "每例先普通POST CBO，PRE=0；固定最好已查询合格POST，然后PRE三重复、A/B各最多16查询。",
        "PRE A只用合格速度；B追加完整且仅0<桌面距离<5mm失败的速度，失败标签不变。",
        "网格最优仅用于事后评分，未命中记17；POST只称预算内最好解，不宣称POST全局最优。", "",
        "| 范围 | 实例/搜索数每组 | A/B 8次精确 | A/B 16次精确 | A/B首次精确均值 | 提前/延迟/不变 |",
        "|---|---|---|---|---|---|"]
    for name,s in result["summaries"].items():
        a,b=s["methods"]["a"],s["methods"]["b"]
        p=s["paired"]
        lines.append(f"| {name} | {s['cases']}/{s['runs']} | {a['budgets']['8']['exact']}/{b['budgets']['8']['exact']} | "
            f"{a['budgets']['16']['exact']}/{b['budgets']['16']['exact']} | {a['mean_first_exact']:.3f}/{b['mean_first_exact']:.3f} | "
            f"{p['improved']}/{p['degraded']}/{p['tied']} |")
    lines += ["", "| 实例 | 选定POST° | PRE网格/额外速度点 | 最优rad/s | A首次精确(3重复) | B |", "|---|---|---|---|---|---|"]
    for c in result["cases"]:
        if "runs" not in c:
            lines.append(f"| {c['case']} | — | {c['status']} | — | — | — |")
            continue
        queries=[str([r['first_exact'] for r in c['runs'][a]]) for a in ARMS]
        lines.append(f"| {c['case']} | {c['selected_post_caps_deg']} | {c['domain_size']}/{c['clearance_only_grid_points']} | "
            f"{c['optimum_velocity_rad_s']} | {queries[0]} | {queries[1]} |")
    lines += ["", "完整记录：analysis.json的首分叉诊断与延迟完整路径，以及cases/<case>/post与pre目录。",
        "无可行POST只表示本预算未找到，不能断言整个POST域不可达；无可行PRE仅在完整参考网格时可判定网格无解。",
        "预算包含初始角点；各阶段30°峰值探测另计。接触/求解未完成的部分速度不加入GP。",
        "A/B相同固定归一化、独立模型随机流、作者burn-in100/MCMC10；不重估动态归一化，不修改作者方法。",
        "纯FK成功不代表物体物理操作成功；桌面净空是10Hz解的几何距离，无物理步进。"]
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--layout-root",type=Path,default=CUSTOM_LAYOUT_ROOT)
    parser.add_argument("--workers",type=int,default=10)
    parser.add_argument("--reference-limit",type=int,default=1000)
    parser.add_argument("--phase",choices=("prepare","search","reference","analyze","all"),default="all")
    args = parser.parse_args()
    if min(args.workers,args.reference_limit)<1:
        parser.error("Positive workers and reference limit required")
    os.environ.update(_THREAD_ENV)
    settings=dict(budget=16,replicates=3,master_seed=20261009,burnin=100,mcmc_iters=10,
        cache=str(DEFAULT_CACHE.resolve()),reference_limit=args.reference_limit)
    manifest=initialize(args.output,args.layout_root,settings)
    if args.phase=="prepare":return
    if args.phase in ("search","all"):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(run_case,(c,settings,manifest["code_sha256"])) for c in manifest["cases"]]
            for n,future in enumerate(as_completed(futures),1):
                progress=dict(phase="search",completed=n,total=len(futures),**future.result())
                write_json(args.output/"progress_search.json",progress)
                print(json.dumps(progress),flush=True)
        write_json(args.output/"search_completion.json",dict(complete=True,cases=len(futures)))
    if args.phase in ("reference","all"):
        if not read(args.output/"search_completion.json")["complete"]:
            raise ValueError("Complete all online searches before collecting truth")
        collect_references(args.output,manifest,args.workers)
    if args.phase in ("analyze","all"):
        result=analyze(args.output,manifest)
        (args.output/"report_zh.md").write_text(render(result))
        write_json(args.output/"completion.json",dict(complete=True,cases=len(result["cases"]),
            exhaustive_pre_cases=sum(i.get("exhaustive_reference",False) for i in result["cases"])))
        print(json.dumps(result["summaries"]),flush=True)


if __name__=="__main__":
    main()
