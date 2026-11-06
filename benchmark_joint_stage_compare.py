"""Budget-matched ordinary CBO: joint PRE/POST versus two one-pass orders.

Only candidate coordinates, not trajectory truth, are enumerated. All queried
trajectories use the existing run_trial -> run_counterfactual_trial FK backend.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import math
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import SpearmintGridSearch, environment_manifest, pack, stable_seed, unpack
from benchmark_post_then_pre_clearance import best_observation, immutable_json, observe
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_clearance_compare import rich_row
from benchmark_stage_joint_search import candidates, digest, read, sha
from benchmark_stage_order_small import ORDERS, ZERO, make_config
from prepare_spearmint_reference import DEFAULT_CACHE
from tasktol.tolerance.grid import box_corner_initial_caps

SOURCE = Path("analysis_results/stage_order_small_kinematic_20261010")
OUTPUT = Path("analysis_results/joint_stage_compare_kinematic_20261010")
PROTOCOL = Path("experiment_records/2026-10-10_joint_stage_compare/protocol_zh.md")
ARMS = ("joint", "post_pre", "pre_post")
RAW_KEYS = ("point_key", "pre_caps_deg", "post_caps_deg", "success", "task_success",
            "reason", "velocity_rad_s", "trajectory_complete")


def joint_domain(designs, maximum_candidates=200_000):
    count = math.prod(designs[s]["grid_point_count"] for s in ("pregrasp", "postgrasp"))
    if count > maximum_candidates:
        raise ValueError("Joint candidate geometry exceeds memory guard; no trajectories were run")
    pre, post = candidates(designs["pregrasp"]), candidates(designs["postgrasp"])
    domain = [a+b for a in pre for b in post]
    assert len(domain) == count
    maximum = designs["pregrasp"]["aligned_maximum_deg"]+designs["postgrasp"]["aligned_maximum_deg"]
    return domain, [list(p) for p in box_corner_initial_caps(maximum)]


def validate_raw(raw, pre, post):
    if raw["runtime_error"] or (raw["pre_caps_deg"], raw["post_caps_deg"]) != (pre, post):
        raise ValueError("Invalid cached trial or wrong actual PRE/POST pair")
    rollout = raw["rollout"]
    spec = rollout["counterfactual_result"]["spec"]
    if (rollout["execution_mode"] != "kinematic" or rollout["physics_steps"] != 0 or
        spec["sqp_subtask_stage_negative_limits_deg"] != [[pre[::2], post[::2]]] or
        spec["sqp_subtask_stage_positive_limits_deg"] != [[pre[1::2], post[1::2]]] or
        spec["sqp_loss_weights"] != [1.0, 0.0, 0.0]):
        raise ValueError("Cached trial uses different backend conditions")
    if not raw["success"] and raw["velocity_rad_s"] is not None:
        raise ValueError("Ordinary CBO cannot train on failed objectives")


def point_root(case, pre, post):
    return Path(case["root"])/"evaluations"/digest([pre, post])


def import_cached(case, raw_path, expected_sha, config):
    """Import already queried labels for lazy evaluation reuse, never model fitting."""
    if sha(raw_path) != expected_sha:
        raise ValueError("Changed historical raw trajectory")
    raw = read(raw_path)
    if raw["config_sha256"] != config["config_sha256"]:
        raise ValueError("Historical raw config mismatch")
    pre, post = raw["pre_caps_deg"], raw["post_caps_deg"]
    validate_raw(raw, pre, post)
    row = rich_row({k:raw[k] for k in RAW_KEYS}, raw)
    row.update(raw_trial_path=str(Path(raw_path).resolve()), raw_trial_sha256=expected_sha)
    path = point_root(case, pre, post)/"observation.json"
    record = dict(base_sha256=digest(case["base"]), observation=row, origin="previous_queried_trial")
    if path.exists():
        old = read(path)
        if old["base_sha256"] != record["base_sha256"]:
            raise ValueError("Changed cached execution configuration")
        for key in ("success", "velocity_rad_s", "reason", "trajectory_complete", "minimum_clearance_m"):
            if old["observation"][key] != row[key]:
                raise ValueError("Identical full pair produced inconsistent historical data")
    else:
        write_json(path, record)


def prepare(source, output, settings):
    old = read(source/"manifest.json")
    verification = read(source/"verification.json")
    if not verification["complete"] or verification["manifest_sha256"] != sha(source/"manifest.json"):
        raise ValueError("Historical pilot must pass independent verification")
    if old["backend_code_sha256"] != code_fingerprint():
        raise ValueError("Backend changed since the historical trajectories")
    for path, checksum in old["code_sha256"].items():
        if sha(path) != checksum:
            raise ValueError("Changed historical pilot implementation")
    if environment_manifest(Path(settings["cache"])) != old["environment"]:
        raise ValueError("Changed pinned Spearmint environment")
    cases, inputs = [], {}
    for previous in old["cases"]:
        case = dict(case=previous["case"], base=previous["base"],
                    root=str((output/"cases"/previous["case"]).resolve()))
        old_root = Path(previous["root"])
        designs = read(old_root/"common_domains.json")
        joint_domain(designs, settings["maximum_candidates"])
        if any(not d["baseline_stage_samples"] for d in designs.values()):
            raise ValueError("Cannot infer a domain from an unobserved stage")
        case["designs"] = designs
        immutable_json(Path(case["root"])/"common_domains.json", designs)
        inputs[str(old_root/"common_domains.json")] = sha(old_root/"common_domains.json")
        for search_path in sorted(old_root.glob("*/repeat_*/*/search.json")):
            saved = read(search_path)
            config_path = search_path.parent/"base_config.json"
            config = read(config_path)
            if digest({k:v for k,v in config.items() if k!="config_sha256"}) != config["config_sha256"]:
                raise ValueError("Historical config checksum mismatch")
            if any(config[k] != value for k,value in case["base"].items()):
                raise ValueError("Historical execution base changed")
            if (digest(saved["identity"]) != saved["identity_sha256"] or
                saved["identity"]["config_sha256"] != config["config_sha256"]):
                raise ValueError("Historical search identity mismatch")
            inputs[str(search_path)] = sha(search_path)
            inputs[str(config_path)] = sha(config_path)
            for row in saved["state"]["observations"]:
                import_cached(case, row["raw_trial_path"], row["raw_trial_sha256"], config)
        cases.append(case)
    files = [__file__, "benchmark_stage_order_small.py", "benchmark_post_then_pre_clearance.py",
        "benchmark_paper_cbo.py", "benchmark_custom_layout_pre_grid.py", "benchmark_stage_clearance_compare.py",
        "benchmark_stage_joint_search.py", "benchmark_stage_tolerance_corners.py"]
    manifest = dict(cases=cases, settings=settings, arms=list(ARMS),
        code_sha256={p:sha(p) for p in files}, backend_code_sha256=code_fingerprint(),
        environment=old["environment"], protocol_sha256=sha(PROTOCOL), inputs=inputs,
        source_manifest_sha256=sha(source/"manifest.json"), source_verification_sha256=sha(source/"verification.json"),
        source=str(source.resolve()), common_domain="frozen prior pilot conditional peak domains; not a global 12D bound",
        historical_probe_calls=12, new_probe_calls=0, exhaustive_truth_requested=False,
        trajectory_cache_policy="full PRE/POST pair+unchanged execution base; hidden until asked; every hit counts as query")
    immutable_json(output/"manifest.json", manifest)
    return manifest


def paired_observe(case, pre, post):
    """Lock only trajectory IO. Models and their RNGs are never shared."""
    root = point_root(case, pre, post)
    root.mkdir(parents=True, exist_ok=True)
    with (root/"evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = root/"observation.json"
        if target.exists():
            record = read(target)
            if record["base_sha256"] != digest(case["base"]):
                raise ValueError("Changed cached execution base")
            row = record["observation"]
            if sha(row["raw_trial_path"]) != row["raw_trial_sha256"]:
                raise ValueError("Changed cached raw trajectory")
            validate_raw(read(row["raw_trial_path"]), pre, post)
            return dict(row)
        config = make_config(case["base"], "pregrasp", root/"execution", post=post)
        row = observe(config, pre)
        validate_raw(read(row["raw_trial_path"]), pre, post)
        write_json(target, dict(base_sha256=digest(case["base"]), observation=row, origin="new_backend_trial"))
        return row


def search_block(case, domain, initial, settings, code, arm, repeat, stage=None, pre=ZERO, post=ZERO):
    label = stage or "joint"
    budget = settings["sequential_stage_budget"] if stage else settings["joint_budget"]
    if len(initial) > budget:
        raise ValueError("Budget cannot cover prescribed initial points")
    seed = stable_seed(settings["master_seed"], case["case"], label, repeat)
    root = Path(case["root"])/arm/f"repeat_{repeat:03d}"/label
    target = root/"search.json"
    identity = dict(case=case["case"], base_sha256=digest(case["base"]), domain_sha256=digest(domain),
        initial=initial, pre=pre, post=post, stage=stage, arm=arm, repeat=repeat, seed=seed,
        settings=settings, code=code, method="ordinary_cbo")
    state, elapsed = None, 0.0
    if target.exists():
        saved = read(target)
        if saved["identity_sha256"] != digest(identity):
            raise ValueError("Changed experiment checkpoint")
        state, elapsed = unpack(saved["state"]), saved["compute_seconds"]
        for row in state["observations"]:
            if sha(row["raw_trial_path"]) != row["raw_trial_sha256"]:
                raise ValueError("Changed previously queried trajectory")
    model = SpearmintGridSearch(domain, seed, cache=Path(settings["cache"]), initial_caps=initial,
        objective_normalization="initial_feasible", burnin=settings["burnin"],
        mcmc_iters=settings["mcmc_iters"], state=state)
    while len(model.state["observations"]) < min(budget, len(domain)):
        start = time.monotonic()
        index = model.ask()
        caps = domain[index]
        a,b = ((caps[:6], caps[6:]) if stage is None else
               (caps, post) if stage=="pregrasp" else (pre, caps))
        row = paired_observe(case, a, b)
        model.tell(index, row["success"], row["velocity_rad_s"])
        model.state["observations"][-1].update(row, search_caps_deg=caps)
        elapsed += time.monotonic()-start
        write_json(target, dict(identity=identity, identity_sha256=digest(identity),
            state=pack(model.state), compute_seconds=elapsed))
    observations = model.state["observations"]
    return dict(stage=label, queries=len(observations), query_ceiling=budget, grid_size=len(domain),
        best=best_observation(observations), search_path=str(target.resolve()), compute_seconds=elapsed)


def run_one(job):
    case, settings, code, arm, repeat = job
    pre, post, blocks, best = list(ZERO), list(ZERO), [], None
    for stage in ([None] if arm=="joint" else ORDERS[arm]):
        if stage is None:
            domain, initial = joint_domain(case["designs"], settings["maximum_candidates"])
        else:
            design = case["designs"][stage]
            domain, initial = candidates(design), design["initial_caps_deg"]
        block = search_block(case, domain, initial, settings, code, arm, repeat, stage, pre, post)
        if blocks:
            incoming = unpack(read(block["search_path"])["state"])["observations"][0]
            if not incoming["success"] or abs(incoming["velocity_rad_s"]-best["velocity_rad_s"]) > 1e-9:
                raise ValueError("Second block did not reproduce incoming zero-box incumbent")
        blocks.append(block)
        best = block["best"]
        if best is None:
            break
        pre, post = best["pre_caps_deg"], best["post_caps_deg"]
    success = best is not None and len(blocks)==(1 if arm=="joint" else 2)
    result = dict(case=case["case"], arm=arm, repeat=repeat, blocks=blocks, success=success,
        queries=sum(b["queries"] for b in blocks), query_ceiling=settings["joint_budget"],
        final_pre_caps_deg=pre if success else None, final_post_caps_deg=post if success else None,
        final_velocity_rad_s=best["velocity_rad_s"] if success else None)
    write_json(Path(case["root"])/arm/f"repeat_{repeat:03d}"/"result.json", result)
    return result


def summarize(output, manifest, results):
    results = sorted(results, key=lambda r:(r["case"], r["repeat"], r["arm"]))
    comparisons = {}
    threshold = manifest["settings"]["comparison_relative_threshold"]
    for other in ("post_pre", "pre_post", "best_sequential"):
        pairs = []
        for case in manifest["cases"]:
            for repeat in range(manifest["settings"]["replicates"]):
                rows = {r["arm"]:r for r in results if r["case"]==case["case"] and r["repeat"]==repeat}
                needed = ("joint", "post_pre", "pre_post") if other=="best_sequential" else ("joint",other)
                if not all(a in rows for a in needed):
                    continue
                j = rows["joint"]
                s = min((rows[a] for a in ("post_pre", "pre_post")),
                    key=lambda r:(not r["success"], r["final_velocity_rad_s"] or float("inf"))) if other=="best_sequential" else rows[other]
                delta = ((j["final_velocity_rad_s"]-s["final_velocity_rad_s"])/s["final_velocity_rad_s"]
                         if j["success"] and s["success"] else None)
                pairs.append(dict(case=case["case"], repeat=repeat, joint_success=j["success"],
                    comparator_success=s["success"], comparator_arm=s["arm"], relative_joint_minus_comparator=delta))
        comparable = [p for p in pairs if p["relative_joint_minus_comparator"] is not None]
        comparisons[other] = dict(pairs=pairs, paired_successes=len(comparable),
            joint_better=sum(p["relative_joint_minus_comparator"] < -threshold for p in comparable),
            joint_worse=sum(p["relative_joint_minus_comparator"] > threshold for p in comparable),
            within_threshold=sum(abs(p["relative_joint_minus_comparator"])<=threshold for p in comparable))
    payload = dict(complete=len(results)==len(manifest["cases"])*len(ARMS)*manifest["settings"]["replicates"],
        completed_runs=len(results), expected_runs=len(manifest["cases"])*len(ARMS)*manifest["settings"]["replicates"],
        results=results, comparisons=comparisons, comparison_relative_threshold=threshold,
        logical_queries=sum(r["queries"] for r in results),
        success_counts={a:sum(r["success"] for r in results if r["arm"]==a) for a in ARMS},
        new_backend_trials=sum(read(p)["origin"]=="new_backend_trial"
                              for c in manifest["cases"] for p in (Path(c["root"])/"evaluations").glob("*/observation.json")))
    write_json(output/"summary.json", payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--budget", type=int, default=64)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.budget < 28 or args.budget%2 or args.workers<1 or args.replicates<1:
        parser.error("Even budget >=28 and positive workers/repeats required")
    os.environ.update(_THREAD_ENV)
    settings = dict(joint_budget=args.budget, sequential_stage_budget=args.budget//2,
        replicates=args.replicates, master_seed=20261010, burnin=100, mcmc_iters=10,
        cache=str(DEFAULT_CACHE.resolve()), maximum_candidates=200_000, comparison_relative_threshold=.001)
    manifest = prepare(args.source, args.output, settings)
    if args.prepare_only:
        return
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(c, settings, manifest["code_sha256"], arm, repeat) for c in manifest["cases"]
                for arm in ARMS for repeat in range(args.replicates)]
        futures = [pool.submit(run_one, job) for job in jobs]
        for future in as_completed(futures):
            results.append(future.result())
            summary = summarize(args.output, manifest, results)
            print(json.dumps({k:summary[k] for k in ("completed_runs", "expected_runs", "success_counts", "logical_queries", "new_backend_trials")}), flush=True)
    write_json(args.output/"completion.json", {k:summary[k] for k in ("complete", "completed_runs", "logical_queries", "new_backend_trials")})


if __name__ == "__main__":
    main()
