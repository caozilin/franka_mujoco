"""Find five successful full30-but-improvable seeds per task using ordinary CBO.

Consume the current sequential difficult screen and keep 25+5 as separate
cohorts. Every real evaluation uses the existing run_pair/run_trial backend.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import write_json
from benchmark_difficult_seed_screen import TASKS, read, digest, immutable, run_pair
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_post_then_pre_clearance import (
    observe, probe_design, search_stage, best_observation, trial_file,
)
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_tolerance_corners import stage_config
from prepare_spearmint_reference import DEFAULT_CACHE

SOURCE = Path("analysis_results/difficult_seed_screen_current_plan_20261012")
OUTPUT = Path("analysis_results/tolerance_cohort_25hard_5improvable_20261012")
SEARCH_FILES = ("benchmark_post_then_pre_clearance.py", "benchmark_stage_tolerance_corners.py",
    "benchmark_stage_joint_search.py", "benchmark_paper_cbo.py",
    "benchmark_paper_cbo_clearance_only.py", "benchmark_stage_clearance_compare.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def full30_better_than_zero(pair):
    return (pair["full30"]["success"] and pair["nominal"]["success"]
        and pair["full30"]["velocity_rad_s"] < pair["nominal"]["velocity_rad_s"] - 1e-12)


def make_stage(base, stage, root, fixed_post=None):
    config = stage_config(base, stage, root, fixed_post=fixed_post)
    config.update(step_deg=5, kinematic_continue_after_table_contact=True)
    config.pop("config_sha256", None)
    config["config_sha256"] = digest(config)
    immutable(Path(config["root"]) / "base_config.json", config)
    return config


def stage_search(config, settings, code, threshold):
    design = probe_design(config)
    # Zero is always observed, even if the probe fails before this stage.
    zero = observe(config, [0.] * 6)
    if design["baseline_stage_samples"] == 0 and any(config["stage_mask"]):
        return dict(status="unobserved_stage", design=design, queries=1, adaptive_queries=0,
            best=zero if zero["success"] else None)
    local = dict(settings, budget=len(design["initial_caps_deg"]) + settings["additional_budget"])
    state = search_stage(config, design, local, code,
        arm="post" if config["search_stage"] == "postgrasp" else "a",
        stop_velocity_below=threshold)
    observations = state["observations"]
    if ([o[config["search_stage"].replace("grasp", "") + "_caps_deg"] for o in
            observations[:len(design["initial_caps_deg"])]] != design["initial_caps_deg"]
            or len({o["index"] for o in observations}) != len(observations)):
        raise ValueError("Initial order/unique query audit failed")
    return dict(status="searched", design=design, queries=len(observations),
        adaptive_queries=max(0, len(observations) - len(design["initial_caps_deg"])),
        best=best_observation(observations),
        checkpoint=str((Path(config["root"]) / "search" /
            ("post_000.json" if config["search_stage"] == "postgrasp" else "a_000.json")).resolve()))


def verify(pair_path, output, manifest):
    if (code_fingerprint() != manifest["backend_code_sha256"]
            or sha(__file__) != manifest["script_sha256"]
            or any(sha(p) != h for p, h in manifest["search_code_sha256"].items())):
        raise ValueError("Frozen code changed")
    pair_path = Path(pair_path)
    pair, base = read(pair_path), read(pair_path.parent / "base_config.json")
    if (not full30_better_than_zero(pair) or pair["config_sha256"] != base["config_sha256"]
            or base["code_sha256"] != manifest["backend_code_sha256"]):
        raise ValueError("Candidate must be current qualified full30 and better than zero")
    for p, h in zip(pair["raw_trial_paths"], pair["raw_trial_sha256"]):
        if sha(p) != h:
            raise ValueError("Screening raw trial changed")
    root = output / "candidates" / pair["task_id"] / f"seed_{pair['seed']:05d}"
    identity = dict(pair_path=str(pair_path.resolve()), pair_sha256=sha(pair_path),
        manifest_sha256=digest(manifest))
    path = root / "result.json"
    if path.exists():
        saved = read(path)
        if saved["identity"] != identity:
            raise ValueError("Changed saved witness conditions")
        for trial in saved.get("search_trial_files", []):
            if sha(trial["path"]) != trial["sha256"]:
                raise ValueError("Changed prior queried trial")
        return saved
    threshold = pair["full30"]["velocity_rad_s"]
    settings, code = manifest["settings"], manifest["search_code_sha256"]
    post = make_stage(base, "postgrasp", root / "post")
    post_result = stage_search(post, settings, code, threshold)
    best_post = post_result["best"]
    pre_result, selected = None, None
    if best_post is not None and post_result["status"] == "searched":
        pre = make_stage(base, "pregrasp", root / "pre", fixed_post=best_post["post_caps_deg"])
        pre_result = stage_search(pre, settings, code, threshold)
        selected = pre_result["best"]
    witness = (selected is not None and selected["velocity_rad_s"] < threshold - 1e-12)
    old_env = read(pair["raw_trial_paths"][1])["rollout"]["counterfactual_result"]["domain_randomization"]
    trials = []
    for raw_path in sorted(root.glob("*/trials/*.json")):
        raw = read(raw_path)
        if raw["runtime_error"]:
            raise RuntimeError(raw.get("error"))
        rollout = raw["rollout"]
        if rollout["execution_mode"] != "kinematic" or rollout["physics_steps"] != 0:
            raise ValueError("Wrong execution mode")
        if rollout["counterfactual_result"]["domain_randomization"] != old_env:
            raise ValueError("BO candidate initialized a different scene/nominal branch")
        trials.append(dict(path=str(raw_path.resolve()), sha256=sha(raw_path)))
    result = dict(identity=identity, task_id=pair["task_id"], seed=pair["seed"],
        verified_improvable=bool(witness), pair_path=str(pair_path.resolve()),
        baseline_full30_velocity_rad_s=threshold, zero_velocity_rad_s=pair["nominal"]["velocity_rad_s"],
        baseline_improvement_vs_zero=1-threshold/pair["nominal"]["velocity_rad_s"],
        selected_pre_caps_deg=selected["pre_caps_deg"] if selected else None,
        selected_post_caps_deg=selected["post_caps_deg"] if selected else None,
        selected_velocity_rad_s=selected["velocity_rad_s"] if selected else None,
        improvement_vs_full30=(1-selected["velocity_rad_s"]/threshold) if witness else None,
        witness_raw_trial_path=selected["raw_trial_path"] if witness else None,
        post=post_result, pre=pre_result, search_trial_files=trials,
        conclusion="full30 is not optimal: a better qualified full trajectory was queried" if witness
            else "no better witness within this budget; not an optimality claim")
    immutable(path, result)
    return result


def prepare(source, output, additional_budget=16):
    src = read(source / "manifest.json")
    if (not src["environment_randomization"] or src["backend_code_sha256"] != code_fingerprint()
            or len(src["tasks"]) != 10 or src["target"] != 25):
        raise ValueError("Require the current ten-task 25-event screen")
    manifest = dict(source=str(source.resolve()), source_manifest_sha256=sha(source / "manifest.json"),
        tasks=src["tasks"], backend_code_sha256=code_fingerprint(), script_sha256=sha(__file__),
        search_code_sha256={p: sha(p) for p in SEARCH_FILES}, uv_lock_sha256=sha("uv.lock"),
        author_provenance_sha256=sha(DEFAULT_CACHE / "provenance.json"),
        settings=dict(additional_budget=additional_budget, master_seed=20261012,
            burnin=100, mcmc_iters=10, cache=str(DEFAULT_CACHE.resolve())),
        difficult_target_per_task=25, improvable_target_per_task=5, maximum_candidate_seed=4999,
        ordinary_cbo=True, stage_order=["postgrasp", "pregrasp"], pre_during_post=[0.] * 6,
        clearance_m=.005, epsilon_rad_s=1e-12,
        stop_policy="complete initial design, then stop once queried feasible velocity beats full30",
        selection_policy="ascending seeds; only full30 qualified and better than zero; first five proven witnesses",
        screen_calls_policy="reuse current screen; extend beyond hard stopping point only if necessary",
        max_concurrently_active_backend_or_search_jobs=10)
    immutable(output / "manifest.json", manifest)
    return manifest


def summarize(source, output, states, errors):
    hard = read(source / "summary.json")
    tasks = []
    for t in hard["tasks"]:
        uid = t["task_id"]
        st = states[uid]
        proven = [r for r in st["results"] if r["verified_improvable"]]
        tasks.append(dict(task_id=uid, task_name=TASKS[uid], difficult_selected=t["selected_count"],
            difficult_seeds=t["selected_seeds"], difficult_tested_seeds=t["tested_seeds"],
            improvable_selected=len(proven), improvable_seeds=[r["seed"] for r in proven],
            bo_candidates_tested=len(st["results"]), examined_through_seed=st["next_seed"]-1,
            extra_screen_pairs=st["extra_screen_pairs"], seed_limit_reached=st["next_seed"]>=5000,
            witnesses=proven, rejected_candidates=[r["seed"] for r in st["results"] if not r["verified_improvable"]]))
    complete = hard["all_targets_reached"] and all(t["improvable_selected"] == 5 for t in tasks) and not errors
    result = dict(complete=complete, difficult_selected=hard["selected_count"],
        improvable_selected=sum(t["improvable_selected"] for t in tasks),
        selected_total=hard["selected_count"]+sum(t["improvable_selected"] for t in tasks),
        errors=list(errors), tasks=tasks, hard_summary_path=str((source/"summary.json").resolve()))
    write_json(output / "summary.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--additional-budget", type=int, default=16)
    args = parser.parse_args(argv)
    if args.additional_budget < 0:
        parser.error("Nonnegative additional budget required")
    os.environ.update(_THREAD_ENV)
    manifest = prepare(args.source, args.output, args.additional_budget)
    states = {t["task_id"]: dict(next_seed=0, results=[], busy=False, extra_screen_pairs=0) for t in manifest["tasks"]}
    tasks = {t["task_id"]: t for t in manifest["tasks"]}
    errors, pending, started = [], {}, time.monotonic()
    with ProcessPoolExecutor(max_workers=10) as pool:
        while True:
            hard = read(args.source / "summary.json")
            hard_groups = {t["task_id"]: t for t in hard["tasks"]}
            active_hard = sum(t["status"] == "running" for t in hard["tasks"]) if not hard["complete"] else 0
            capacity = max(0, 10-active_hard-len(pending))
            for uid, st in states.items():
                if st["busy"] or sum(r["verified_improvable"] for r in st["results"]) >= 5:
                    continue
                group = hard_groups[uid]
                while st["next_seed"] < 5000 and capacity > 0:
                    seed = st["next_seed"]
                    p = args.source/uid/f"seed_{seed:05d}"/"pair.json"
                    if not p.exists():
                        if group["status"] == "running":
                            break  # Never race the sequential screen's writer.
                        p = args.output/"extended_screen"/uid/f"seed_{seed:05d}"/"pair.json"
                        future = pool.submit(run_pair, tasks[uid], seed,
                            str((args.output/"extended_screen").resolve()), manifest["backend_code_sha256"], True)
                        pending[future] = (uid, "pair", str(p))
                        st["busy"] = True
                        capacity -= 1
                        break
                    pair = read(p)
                    if pair["config_sha256"] != read(p.parent/"base_config.json")["config_sha256"]:
                        raise ValueError("Invalid screen pair")
                    if not full30_better_than_zero(pair):
                        st["next_seed"] += 1
                        continue
                    future = pool.submit(verify, str(p), args.output, manifest)
                    pending[future] = (uid, "verify", str(p))
                    st["busy"] = True
                    capacity -= 1
                    break
            snapshot = summarize(args.source, args.output, states, errors)
            if snapshot["complete"]:
                break
            if errors:
                raise RuntimeError(f"Runtime/audit error: {errors}; checkpoints retained")
            if not pending and hard["complete"] and all(
                    st["next_seed"] >= 5000 or sum(r["verified_improvable"] for r in st["results"]) >= 5
                    for st in states.values()):
                break
            if not pending:
                # Wait boundedly for the current screen to publish another pair.
                time.sleep(1)
                continue
            ready, _ = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
            for future in ready:
                uid, kind, path = pending.pop(future)
                st = states[uid]
                st["busy"] = False
                try:
                    result = future.result()
                    if kind == "pair":
                        st["extra_screen_pairs"] += result["new_backend_calls"] // 2
                        # The extension is only a paired condition; verify later.
                        if not full30_better_than_zero(result["row"]):
                            st["next_seed"] += 1
                        else:
                            future = pool.submit(verify, path, args.output, manifest)
                            pending[future] = (uid, "verify", path)
                            st["busy"] = True
                    else:
                        st["results"].append(result)
                        st["next_seed"] += 1
                        print(dict(task=uid, seed=result["seed"], improvable=result["verified_improvable"],
                            selected=sum(r["verified_improvable"] for r in st["results"]),
                            tested=len(st["results"]), seconds=round(time.monotonic()-started, 2)), flush=True)
                except Exception as error:
                    record = dict(task=uid, seed=st["next_seed"], error=f"{type(error).__name__}: {error}")
                    errors.append(record)
                    write_json(args.output / "errors" / uid / f"seed_{st['next_seed']:05d}.json", record)
        result = summarize(args.source, args.output, states, errors)
    write_json(args.output / "completion.json", dict(complete=result["complete"],
        selected_total=result["selected_total"], difficult_selected=result["difficult_selected"],
        improvable_selected=result["improvable_selected"], elapsed_seconds=time.monotonic()-started))
    if not result["complete"]:
        raise RuntimeError("Candidate seed cap reached before all 5 witnesses; no replacements fabricated")


if __name__ == "__main__":
    main()
