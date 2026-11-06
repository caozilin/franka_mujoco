"""Paired ordinary-CBO stage order pilot; all evaluations use the shared FK backend.

Common domains isolate order from conditional peak-domain reconstruction. No
oracle is loaded; historical best-found POST reductions only select instances.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import SpearmintGridSearch, environment_manifest, pack, stable_seed, unpack
from benchmark_post_then_pre_clearance import best_observation, immutable_json, observe, probe_design
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import candidates, digest, read, sha
from benchmark_stage_tolerance_corners import stage_config
from prepare_spearmint_reference import DEFAULT_CACHE

SOURCE = Path("analysis_results/post_then_pre_clearance_kinematic_20261009")
OUTPUT = Path("analysis_results/stage_order_small_kinematic_20261010")
PROTOCOL = Path("experiment_records/2026-10-10_stage_order_small/protocol_zh.md")
CASES = (
    "adjust_cylindrical_bottle/seed_031",
    "adjust_rectangular_bottle/seed_001",
    "cylinder_to_narrow_box/seed_013",
    "cylinder_to_narrow_box/seed_040",
    "geometry_region_cylinder_lying/seed_002",
    "geometry_region_cylinder_lying/seed_008",
)
ORDERS = {"post_pre": ("postgrasp", "pregrasp"), "pre_post": ("pregrasp", "postgrasp")}
ZERO = [0.0]*6


def make_config(base, stage, root, pre=ZERO, post=ZERO):
    config = stage_config(base, stage, root, fixed_pre=pre, fixed_post=post,
                          allow_nonzero_fixed_pre=True)
    config["config_sha256"] = digest(config)
    immutable_json(Path(config["root"])/"base_config.json", config)
    return config


def prepare(source, output, settings):
    if settings["budget"] < 14 or settings["replicates"] < 1:
        raise ValueError("Budget must cover all possible initial corners; positive repeats required")
    old = read(source/"manifest.json")
    indexed = {c["case"]: c for c in old["cases"]}
    fingerprint = code_fingerprint()
    cases = []
    for name in CASES:
        previous = indexed[name]
        path = source/"cases"/name/"post_selection.json"
        selection = read(path)
        chosen = selection["selected_post_caps_deg"]
        maximum = selection["post_design"]["aligned_maximum_deg"]
        if chosen is None or not any(a < b for a,b in zip(chosen, maximum)):
            raise ValueError("Selection must reduce a historically effective POST direction")
        baseline = source/"cases"/name/"post/trials/baseline_30.json"
        full = read(baseline)
        if full["success"] and not selection["selected_post_velocity_rad_s"] < full["velocity_rad_s"]:
            raise ValueError("Historical reduction must improve qualified speed or restore feasibility")
        base = dict(previous["base"])
        if base["snapshot"] and sha(base["snapshot"]) != base["snapshot_sha256"]:
            raise ValueError("Changed original layout")
        base.update(code_sha256=fingerprint, kinematic_continue_after_table_contact=True)
        cases.append(dict(case=name, base=base, root=str((output/"cases"/name).resolve()),
            historical_selection_path=str(path.resolve()), historical_selection_sha256=sha(path),
            historical_post_best_found=chosen, historical_post_velocity_rad_s=selection["selected_post_velocity_rad_s"],
            historical_post_maximum_deg=maximum, historical_post_30_success=full["success"],
            historical_post_30_velocity_rad_s=full["velocity_rad_s"],
            historical_baseline_sha256=sha(baseline)))
    files = [__file__, "benchmark_post_then_pre_clearance.py", "benchmark_stage_tolerance_corners.py",
             "benchmark_paper_cbo.py", "benchmark_custom_layout_pre_grid.py",
             "benchmark_stage_joint_search.py", "benchmark_stage_clearance_compare.py"]
    manifest = dict(cases=cases, settings=settings, orders={k:list(v) for k,v in ORDERS.items()},
        code_sha256={p:sha(p) for p in files}, backend_code_sha256=fingerprint,
        environment=environment_manifest(Path(settings["cache"])), protocol_sha256=sha(PROTOCOL),
        source_manifest_sha256=sha(source/"manifest.json"),
        selection_scope="historical POST best-found reduction, not global-optimality claim",
        domain_policy="common PRE30/POST0 and PRE0/POST30 probes; ceil5 capped30; never reconstructed per order",
        shared_probe_calls_per_case=2, per_pipeline_query_ceiling=2*settings["budget"])
    immutable_json(output/"manifest.json", manifest)
    return manifest


def ordinary_search(config, design, settings, code, repeat):
    domain = candidates(design)
    seed = stable_seed(settings["master_seed"], config["case_id"], config["search_stage"], repeat)
    identity = dict(config_sha256=config["config_sha256"], design_sha256=digest(design),
                    settings=settings, code=code, seed=seed, repeat=repeat, method="ordinary_cbo")
    target = Path(config["root"])/"search.json"
    state, elapsed = None, 0.0
    if target.exists():
        saved = read(target)
        if saved["identity_sha256"] != digest(identity):
            raise ValueError("Changed search checkpoint")
        state, elapsed = unpack(saved["state"]), saved["compute_seconds"]
        for row in state["observations"]:
            if sha(row["raw_trial_path"]) != row["raw_trial_sha256"]:
                raise ValueError("Changed previously observed trial")
    search = SpearmintGridSearch(domain, seed, cache=Path(settings["cache"]),
        initial_caps=design["initial_caps_deg"], objective_normalization="initial_feasible",
        burnin=settings["burnin"], mcmc_iters=settings["mcmc_iters"], state=state)
    while len(search.state["observations"]) < min(settings["budget"], len(domain)):
        start = time.monotonic()
        index = search.ask()
        row = observe(config, domain[index])
        # Ordinary CBO: failed velocities/continuous distances are NOT training data.
        search.tell(index, row["success"], row["velocity_rad_s"])
        search.state["observations"][-1].update(row)
        elapsed += time.monotonic()-start
        write_json(target, dict(identity=identity, identity_sha256=digest(identity),
                               state=pack(search.state), compute_seconds=elapsed))
    return search.state


def run_pipeline(case, designs, settings, code, order, repeat):
    root = Path(case["root"])/order/f"repeat_{repeat:03d}"
    pre, post, stages, best = list(ZERO), list(ZERO), [], None
    for stage in ORDERS[order]:
        config = make_config(case["base"], stage, root/stage, pre, post)
        state = ordinary_search(config, designs[stage], settings, code, repeat)
        selected = best_observation(state["observations"])
        if stages:
            zero = next(o for o in state["observations"]
                        if o["pre_caps_deg" if stage == "pregrasp" else "post_caps_deg"] == ZERO)
            if not zero["success"] or abs(zero["velocity_rad_s"]-best["velocity_rad_s"]) > 1e-9:
                raise ValueError("Second-stage zero box failed to reproduce the incoming incumbent")
        stages.append(dict(stage=stage, queries=len(state["observations"]),
            successful_queries=sum(o["success"] for o in state["observations"]),
            grid_size=designs[stage]["grid_point_count"], best=selected,
            search_path=str((Path(config["root"])/"search.json").resolve()),
            failure_reasons={r:sum(o["reason"]==r for o in state["observations"] if not o["success"])
                             for r in sorted({o["reason"] for o in state["observations"] if not o["success"]})}))
        if selected is None:
            break  # Same stopping policy in both orders; not an infeasibility proof.
        best = selected
        pre, post = list(selected["pre_caps_deg"]), list(selected["post_caps_deg"])
    result = dict(case=case["case"], order=order, repeat=repeat, stages=stages,
        success=len(stages)==2 and best is not None and stages[-1]["best"] is not None,
        status="complete" if len(stages)==2 and stages[-1]["best"] is not None else "no_feasible_first_block_with_other_zero",
        queries=sum(s["queries"] for s in stages), query_ceiling=2*settings["budget"],
        final_pre_caps_deg=pre if best else None, final_post_caps_deg=post if best else None,
        final_velocity_rad_s=best["velocity_rad_s"] if best and len(stages)==2 and stages[-1]["best"] else None)
    write_json(root/"result.json", result)
    return result


def run_case(job):
    case, settings, code = job
    designs = {}
    for stage in ("postgrasp", "pregrasp"):
        config = make_config(case["base"], stage, Path(case["root"])/"common"/stage)
        designs[stage] = probe_design(config)
        if not designs[stage]["baseline_stage_samples"]:
            raise ValueError("A zero-sample stage cannot define its search domain")
    immutable_json(Path(case["root"])/"common_domains.json", designs)
    results = [run_pipeline(case, designs, settings, code, order, repeat)
               for repeat in range(settings["replicates"]) for order in ORDERS]
    payload = dict(case=case["case"], designs=designs, results=results)
    write_json(Path(case["root"])/"summary.json", payload)
    return payload


def summarize(output, manifest, completed):
    results = [r for c in completed for r in c["results"]]
    pairs = []
    for case in sorted(completed, key=lambda c:c["case"]):
        for repeat in range(manifest["settings"]["replicates"]):
            a,b = [next(r for r in case["results"] if r["order"]==o and r["repeat"]==repeat) for o in ORDERS]
            delta = (b["final_velocity_rad_s"]-a["final_velocity_rad_s"])/a["final_velocity_rad_s"] if a["success"] and b["success"] else None
            pairs.append(dict(case=case["case"], repeat=repeat, post_pre_success=a["success"], pre_post_success=b["success"],
                post_pre_velocity_rad_s=a["final_velocity_rad_s"], pre_post_velocity_rad_s=b["final_velocity_rad_s"],
                relative_pre_post_minus_post_pre=delta))
    paired = [p for p in pairs if p["relative_pre_post_minus_post_pre"] is not None]
    threshold = manifest["settings"]["comparison_relative_threshold"]
    payload = dict(complete=len(completed)==len(manifest["cases"]), completed_cases=len(completed),
        total_cases=len(manifest["cases"]), results=results, pairs=pairs,
        success_counts={o:sum(r["success"] for r in results if r["order"]==o) for o in ORDERS},
        paired_successes=len(paired), post_pre_better=sum(p["relative_pre_post_minus_post_pre"]>threshold for p in paired),
        pre_post_better=sum(p["relative_pre_post_minus_post_pre"] < -threshold for p in paired),
        within_threshold=sum(abs(p["relative_pre_post_minus_post_pre"])<=threshold for p in paired),
        comparison_relative_threshold=threshold, logical_queries=sum(r["queries"] for r in results),
        shared_probes=2*len(completed))
    write_json(output/"summary.json", payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Positive worker count required")
    os.environ.update(_THREAD_ENV)
    settings = dict(budget=args.budget, replicates=args.replicates, master_seed=20261010,
        burnin=100, mcmc_iters=10, cache=str(DEFAULT_CACHE.resolve()), comparison_relative_threshold=.001)
    manifest = prepare(args.source, args.output, settings)
    if args.prepare_only:
        return
    completed = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_case, (c, settings, manifest["code_sha256"])) for c in manifest["cases"]]
        for future in as_completed(futures):
            completed.append(future.result())
            payload = summarize(args.output, manifest, completed)
            print(json.dumps({k:payload[k] for k in ("completed_cases", "total_cases", "success_counts", "logical_queries")}), flush=True)
    write_json(args.output/"completion.json", {k:payload[k] for k in ("complete", "total_cases", "logical_queries", "shared_probes")})


if __name__ == "__main__":
    main()
