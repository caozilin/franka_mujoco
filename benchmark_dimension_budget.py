"""Paired dimension-budget continuation and history-selected FK validation.

No changes to Spearmint's GP, classifier or acquisition.  A 16-query run is
the exact prefix of its longer run, including checkpointed MCMC/RNG state.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import math
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import write_json
from analyze_paper_cbo import score_run
from benchmark_full_tolerance_success import task_config
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import environment_manifest, pack, stable_seed, unpack
from benchmark_paper_cbo_clearance_only import ClearanceOnlySearch, OUTCOME_KEYS
from benchmark_post_then_pre_clearance import (
    ARMS, OUTPUT as SOURCE, best_observation, immutable_json, observe,
    probe_design, search_stage, trial_file,
)
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import candidates, digest, read, sha
from benchmark_stage_tolerance_corners import initial_design, stage_config
from benchmark_subtask_pre_search_cost import long_tasks

OUTPUT = Path("analysis_results/dimension_budget_kinematic_20261009")
HISTORY = Path("analysis_results/subtask_pre_search_cost_20261007/pre_search_cost_report.json")
PROTOCOL = Path("experiment_records/2026-10-09_dimension_budget/protocol_zh.md")
EXTRA_TASKS = (
    "round_handle_pot_pear_sequence", "apple_then_banana_to_tray",
    "geometry_plate_ball", "close_handle_pot_lid",
    "geometry_plate_cylinder_lying", "geometry_region_cylinder_lying",
)


def query_budget(design, *, minimum=16, per_dimension=4, maximum=40):
    if any(type(v) is not int or v < 1 for v in (minimum, per_dimension, maximum)):
        raise ValueError("Budget parameters must be positive integers")
    n, k, n0 = design["grid_point_count"], design["effective_dimensions"], len(design["initial_caps_deg"])
    if maximum < max(minimum, n0) or n < n0 or not 0 <= k <= 6:
        raise ValueError("Budget ceiling must cover initialization; invalid domain")
    return min(n, maximum, max(minimum, n0 + per_dimension*k))


def select_extra(history, excluded, per_task=2):
    """Rank per semantic subtask by ceil-5 signed dimension count, then size."""
    long = long_tasks()
    groups = defaultdict(list)
    for row in history["instances"]:
        task = row["task_id"]
        if task not in EXTRA_TASKS or row["status"] != "observed":
            continue
        name = f"{task}/seed_{row['seed']:03d}"
        if name in excluded:
            continue
        raw = read(row["source"])
        mask = row.get("pre_mask", raw["rollout"].get("declared_stage_rotation_masks", [None])[0])
        d = initial_design(row["measured_peak_directional_deg"], mask)
        d["grid_point_count"] = math.prod(map(len, d["levels_deg"]))
        groups[task].append(dict(case=name, task_id=task, seed=row["seed"],
            semantic_subtask_index=row["subtask_index"], semantic_subtask_count=len(long.get(task, (None,))),
            label=row["label"], source=row["source"], source_sha256=sha(row["source"]),
            historical_execution_mode=raw["rollout"].get("execution_mode", "simulation"),
            historical_pre_complete=row.get("pre_completed"), historical_design=d,
            pre_mask=list(mask), post_mask=list(row["post_mask"] if "post_mask" in row else
                raw["rollout"]["declared_stage_rotation_masks"][1])))
    chosen = []
    for task in EXTRA_TASKS:
        rows = sorted(groups[task], key=lambda r:(-r["historical_design"]["effective_dimensions"],
            -r["historical_design"]["grid_point_count"], r["seed"], r["semantic_subtask_index"]))
        seen = set()
        for row in rows:
            if row["seed"] in seen:
                continue
            chosen.append(row)
            seen.add(row["seed"])
            if len(seen) == per_task:
                break
        if len(seen) != per_task:
            raise ValueError(f"Insufficient historical candidates: {task}")
    return chosen


def initialize(output, source, settings):
    old = read(source/"manifest.json")
    if not read(source/"completion.json")["complete"] or old["settings"]["budget"] != 16:
        raise ValueError("Need completed 16-query source")
    # The backend adapter now also accepts isolated semantic subtasks; old
    # raw FK outcomes remain immutable.  Search implementation must be exact.
    for path, expected in old["code_sha256"].items():
        if sha(path) != expected:
            raise ValueError(f"Changed source search implementation: {path}")
    extra = select_extra(read(HISTORY), {c["case"] for c in old["cases"]})
    code = {p:sha(p) for p in (str(Path(__file__).name), "benchmark_paper_cbo.py",
        "benchmark_paper_cbo_clearance_only.py", "benchmark_post_then_pre_clearance.py",
        "benchmark_stage_tolerance_corners.py", "benchmark_custom_layout_pre_grid.py")}
    manifest = dict(source=str(source.resolve()), source_manifest_sha256=sha(source/"manifest.json"),
        history=str(HISTORY.resolve()), history_sha256=sha(HISTORY), extra=extra, settings=settings,
        code_sha256=code, backend_code_sha256=code_fingerprint(),
        protocol_sha256=sha(PROTOCOL), environment=environment_manifest(Path(old["settings"]["cache"])),
        source_cases=[c["case"] for c in old["cases"]],
        reference_limit=256, post_policy="ordinary BO16, frozen within each PRE comparison",
        repeat_policy="three source master-seed repeats; same initials, hyperparameter/RNG continuation",
        metric_scope="complete task FK velocity and clearance; only selected subtask releases")
    immutable_json(output/"manifest.json", manifest)
    return manifest


def validate_prefix(state, prefix, initial):
    if state["observations"][:len(prefix["observations"])] != prefix["observations"]:
        raise ValueError("16-query prefix changed")
    if state["objective_normalization"] != prefix["objective_normalization"]:
        raise ValueError("Normalization anchor changed")
    if [o["pre_caps_deg"] for o in state["observations"][:len(initial)]] != initial:
        raise ValueError("Initial point order changed")


def extend_one(job):
    output, source, name, arm, repeat, manifest = job
    output, source = Path(output), Path(source)
    summary = read(source/"cases"/name/"search_summary.json")
    design, config = summary["pre_design"], summary["pre_config"]
    budget = query_budget(design, **manifest["settings"])
    source_path = source/"cases"/name/"pre/search"/f"{arm}_{repeat:03d}.json"
    old = read(source_path)
    if old["config_sha256"] != digest(old["config"]):
        raise ValueError("Invalid source checkpoint")
    prefix = unpack(old["state"])
    if len(prefix["observations"]) != min(16, design["grid_point_count"]):
        raise ValueError("Source prefix incomplete")
    for o in prefix["observations"]:
        if o["post_caps_deg"] != summary["selected_post_caps_deg"] or sha(o["raw_trial_path"]) != o["raw_trial_sha256"]:
            raise ValueError("Source POST or observed trajectory changed")
    fingerprint = dict(source_checkpoint_sha256=sha(source_path), budget=budget,
        protocol_sha256=manifest["protocol_sha256"], code_sha256=manifest["code_sha256"])
    target = output/"continuation"/name/f"{arm}_{repeat:03d}.json"
    state, elapsed = deepcopy(prefix), 0.
    if target.exists():
        saved = read(target)
        if saved["config_sha256"] != digest(fingerprint):
            raise ValueError("Changed continuation configuration")
        state, elapsed = unpack(saved["state"]), saved["additional_compute_seconds"]
    domain = candidates(design)
    settings = old["config"]["settings"]
    search = ClearanceOnlySearch(domain, old["config"]["search_seed"], retain=arm=="b", reburn=False,
        cache=Path(settings["cache"]), initial_caps=design["initial_caps_deg"],
        objective_normalization="initial_feasible", burnin=settings["burnin"],
        mcmc_iters=settings["mcmc_iters"], state=state)
    validate_prefix(search.state, prefix, design["initial_caps_deg"])
    while len(search.state["observations"]) < budget:
        start = time.monotonic()
        index = search.ask()
        # Read only the selected point's existing formal-backend outcome.
        # Do not pass a future grid or optimum to acquisition/termination.
        if not trial_file(config, domain[index]).exists():
            raise ValueError("Continuation must not launch new backend evaluations")
        row = observe(config, domain[index])
        search.tell_outcome(index, row)
        search.state["observations"][-1].update(row)
        elapsed += time.monotonic()-start
        write_json(target, dict(config=fingerprint, config_sha256=digest(fingerprint),
            state=pack(search.state), additional_compute_seconds=elapsed))
    validate_prefix(search.state, prefix, design["initial_caps_deg"])
    write_json(target, dict(config=fingerprint, config_sha256=digest(fingerprint),
        state=pack(search.state), additional_compute_seconds=elapsed))
    return dict(case=name, arm=arm, repeat=repeat, budget=budget)


def extra_case(job):
    output, record, manifest = job
    root = Path(output)/"extra"/record["case"]
    old = read(Path(manifest["source"])/"manifest.json")
    settings = dict(old["settings"], reference_limit=256)
    case = dict(task_config(record["task_id"]), robot="panda", seed=record["seed"])
    base = dict(old["cases"][0]["base"], case=case, case_id=record["case"], snapshot=None,
        snapshot_sha256=None, pre_mask=record["pre_mask"], post_mask=record["post_mask"],
        semantic_subtask_index=record["semantic_subtask_index"],
        semantic_subtask_count=record["semantic_subtask_count"],
        code_sha256=manifest["backend_code_sha256"])
    post = stage_config(base, "postgrasp", root/"post")
    post["config_sha256"] = digest(post)
    immutable_json(root/"post/base_config.json", post)
    post_design = probe_design(post)
    post_state = search_stage(post, post_design, settings, manifest["code_sha256"])
    best = best_observation(post_state["observations"])
    summary = dict(case=record["case"], historical_design=record["historical_design"],
        semantic_subtask_index=record["semantic_subtask_index"], post_design=post_design,
        selected_post_caps_deg=best["post_caps_deg"] if best else None,
        post_search_sha256=sha(root/"post/search/post_000.json"),
        status="no_feasible_post_within_budget" if best is None else "searches_complete")
    if best is not None:
        pre = stage_config(base, "pregrasp", root/"pre", fixed_post=best["post_caps_deg"])
        pre["config_sha256"] = digest(pre)
        immutable_json(root/"pre/base_config.json", pre)
        design = probe_design(pre)
        budget = query_budget(design, **manifest["settings"])
        for repeat in range(settings["replicates"]):
            for arm in ARMS:
                search_stage(pre, design, dict(settings, budget=budget), manifest["code_sha256"], arm=arm, repeat=repeat)
        summary.update(pre_config=pre, pre_design=design, new_budget=budget)
    write_json(root/"search_summary.json", summary)
    return dict(case=record["case"], status=summary["status"],
        dimensions=summary.get("pre_design", {}).get("effective_dimensions"), budget=summary.get("new_budget"))


def extra_reference(job):
    output, record, manifest = job
    root = Path(output)/"extra"/record["case"]
    summary = read(root/"search_summary.json")
    if summary["status"] != "searches_complete":
        return dict(case=record["case"], exhaustive=False, reason=summary["status"])
    design = summary["pre_design"]
    if design["grid_point_count"] > manifest["reference_limit"]:
        status = dict(case=record["case"], exhaustive=False, reason="prespecified_reference_limit",
            grid_point_count=design["grid_point_count"])
        write_json(root/"pre/reference_status.json", status)
        return status
    points = [observe(summary["pre_config"], caps) for caps in candidates(design)]
    immutable_json(root/"pre/grid_points.json", dict(points=points, exhaustive=True))
    return dict(case=record["case"], exhaustive=True, points=len(points))


def analyze(output, manifest, *, include_extra=False):
    items = []
    source = Path(manifest["source"])
    for name, extra in [(n, False) for n in manifest["source_cases"]] + (
        [(r["case"], True) for r in manifest["extra"]] if include_extra else []):
        root = output/"extra"/name if extra else source/"cases"/name
        summary = read(root/"search_summary.json")
        item = dict(case=name, extra=extra, status=summary["status"])
        if summary["status"] != "searches_complete":
            items.append(item)
            continue
        design = summary["pre_design"]
        n = design["grid_point_count"]
        b = query_budget(design, **manifest["settings"])
        reference = root/"pre/grid_points.json"
        rows = read(reference)["points"] if reference.exists() else None
        if rows is not None and [r["pre_caps_deg"] for r in rows] != candidates(design):
            raise ValueError("Incomplete reference grid")
        optimum = min((r["velocity_rad_s"] for r in rows if r["success"]), default=None) if rows else None
        item.update(k=design["effective_dimensions"], n0=len(design["initial_caps_deg"]), domain_size=n,
            new_budget=b, selected_post_caps_deg=summary["selected_post_caps_deg"],
            baseline_pre_complete=design["baseline_complete"], exhaustive=rows is not None,
            optimum=optimum, runs=[])
        for arm in ARMS:
            for repeat in range(3):
                path = root/"pre/search"/f"{arm}_{repeat:03d}.json" if extra else output/"continuation"/name/f"{arm}_{repeat:03d}.json"
                saved = read(path)
                if saved["config_sha256"] != digest(saved["config"]):
                    raise ValueError("Checkpoint fingerprint mismatch")
                state = unpack(saved["state"])
                obs = state["observations"]
                if len(obs) != b or len({o["index"] for o in obs}) != b:
                    raise ValueError("Incomplete or duplicated search")
                if not extra:
                    old = unpack(read(source/"cases"/name/"pre/search"/f"{arm}_{repeat:03d}.json")["state"])
                    validate_prefix(state, old, design["initial_caps_deg"])
                for o in obs:
                    if o["post_caps_deg"] != item["selected_post_caps_deg"] or sha(o["raw_trial_path"]) != o["raw_trial_sha256"]:
                        raise ValueError("POST changed or raw outcome tampered")
                    raw = read(o["raw_trial_path"])
                    if raw["rollout"]["execution_mode"] != "kinematic" or raw["rollout"]["physics_steps"] != 0:
                        raise ValueError("Mixed execution modes")
                    if rows is not None and any(o[key] != rows[o["index"]][key] for key in
                        OUTCOME_KEYS+("success", "velocity_rad_s", "pre_caps_deg", "post_caps_deg")):
                        raise ValueError("Search differs from reference")
                before, after = score_run(obs, optimum, 16, n), score_run(obs, optimum, b, n)
                v0, v1 = before["best_speed"], after["best_speed"]
                if v0 is not None and (v1 is None or v1 > v0+1e-9):
                    raise ValueError("Incumbent worsened on continuation")
                item["runs"].append(dict(arm=arm, repeat=repeat, old=before, new=after,
                    velocity_improvement_pct=(v0-v1)/v0*100 if v0 is not None and v1 is not None else None))
        items.append(item)
    groups = {"original75": [i for i in items if not i["extra"]],
        "original_k_ge3": [i for i in items if not i["extra"] and i.get("k",0)>=3],
        "extra": [i for i in items if i["extra"]]}
    totals = {}
    for group, selected in groups.items():
        totals[group] = dict(cases=len(selected), statuses=dict(Counter(i["status"] for i in selected)), methods={})
        for arm in ARMS:
            runs = [r for i in selected for r in i.get("runs",[]) if r["arm"]==arm]
            truth = [r for i in selected if i.get("exhaustive") and i["optimum"] is not None
                for r in i["runs"] if r["arm"]==arm]
            totals[group]["methods"][arm] = dict(runs=len(runs), globally_scored_runs=len(truth),
                old_queries=sum(r["old"]["queries"] for r in runs), new_queries=sum(r["new"]["queries"] for r in runs),
                improved=sum((r["velocity_improvement_pct"] or 0)>1e-7 for r in runs),
                gained_feasibility=sum(not r["old"]["found_feasible"] and r["new"]["found_feasible"] for r in runs),
                mean_velocity_improvement_pct=sum(r["velocity_improvement_pct"] or 0 for r in runs)/len(runs) if runs else None,
                scores={which:{key:sum(r[which][key] for r in truth) for key in ("exact","within_1pct","within_5pct")}
                    for which in ("old","new")})
    result = dict(complete=True, includes_extra=include_extra, cases=items, summaries=totals,
        audit=dict(prefix_preserved=True, fixed_post=True, only_fk=True, originals_new_backend_calls=0,
            existing_reference_only_after_ask=True, no_true_optimum_stopping=True))
    write_json(output/("analysis.json" if include_extra else "analysis_original75.json"), result)
    lines = ["# 维数预算对照实验", "", "B=min(N,40,max(16,n0+4k))；预算包含去重初始点，30°探测另计。",
        "同一轨迹第16次与延长终点配对；POST普通BO16选定后固定，A普通目标观测/B追加仅净空失败速度。",
        "原75例续接原模型/RNG/归一化状态，新增查询仅读取已有纯FK结果；12补充例调用正式FK后端。",
        "长任务只释放选定子任务，其他子任务严格0；速度和净空评价整个完整任务，不合并子任务释放峰值。",
        "补充例网格≤256才事后穷举；未穷举不能报告全局最优或全局命中率。", "",
        "| 组别/方法 | 搜索数/有全局参考 | 查询旧→新 | 精确旧→新 | ≤1%旧→新 | 速度改善条数 |",
        "|---|---:|---:|---:|---:|---:|"]
    for g, s in totals.items():
        for arm, r in s["methods"].items():
            o, v = r["scores"]["old"], r["scores"]["new"]
            lines.append(f"| {g}/{arm.upper()} | {r['runs']}/{r['globally_scored_runs']} | {r['old_queries']}→{r['new_queries']} | {o['exact']}→{v['exact']} | {o['within_1pct']}→{v['within_1pct']} | {r['improved']} |")
    lines += ["", "| 实例 | k/n0 | N | 预算 | 穷举参考 | A/B速度改善重复数 |", "|---|---|---|---|---|---|"]
    for i in items:
        if "runs" not in i:
            lines.append(f"| {i['case']} | — | — | — | {i['status']} | — |")
            continue
        gains = [sum((r["velocity_improvement_pct"] or 0)>1e-7 for r in i["runs"] if r["arm"]==a) for a in ARMS]
        lines.append(f"| {i['case']} | {i['k']}/{i['n0']} | {i['domain_size']} | {i['new_budget']} | {i['exhaustive']} | {gains} |")
    (output/("report_zh.md" if include_extra else "report_original75_zh.md")).write_text("\n".join(lines)+"\n")
    return totals


def parallel(jobs, function, output, phase, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(function, j) for j in jobs]
        for n, f in enumerate(as_completed(futures),1):
            progress = dict(phase=phase, completed=n, total=len(futures), **f.result())
            write_json(output/f"progress_{phase}.json", progress)
            print(progress, flush=True)
    write_json(output/f"completion_{phase}.json", dict(complete=True, jobs=len(jobs)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--phase", choices=("prepare","original","extra","reference","analyze","all"), default="all")
    p.add_argument("--minimum", type=int, default=16)
    p.add_argument("--per-dimension", type=int, default=4)
    p.add_argument("--maximum", type=int, default=40)
    args = p.parse_args()
    if args.workers < 1:
        p.error("Positive workers required")
    os.environ.update(_THREAD_ENV)
    settings = dict(minimum=args.minimum, per_dimension=args.per_dimension, maximum=args.maximum)
    query_budget(dict(grid_point_count=117649,effective_dimensions=6,initial_caps_deg=[None]*14), **settings)
    manifest = initialize(args.output, args.source, settings)
    if args.phase in ("original","all"):
        jobs = [(str(args.output),str(args.source),name,a,r,manifest) for name in manifest["source_cases"] for a in ARMS for r in range(3)]
        parallel(jobs, extend_one, args.output, "original", args.workers)
        print(analyze(args.output,manifest), flush=True)
    if args.phase in ("extra","all"):
        parallel([(str(args.output),r,manifest) for r in manifest["extra"]], extra_case,args.output,"extra",args.workers)
    if args.phase in ("reference","all"):
        if not read(args.output/"completion_extra.json")["complete"]:
            raise ValueError("Finish searches before reading supplementary truth")
        parallel([(str(args.output),r,manifest) for r in manifest["extra"]],extra_reference,args.output,"reference",args.workers)
    if args.phase in ("analyze","all"):
        print(analyze(args.output,manifest,include_extra=True), flush=True)
        write_json(args.output/"completion.json",dict(complete=True,cases=87))


if __name__ == "__main__":
    main()
