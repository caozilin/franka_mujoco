"""POST-only ordinary CBO for frozen domain-randomized cohorts.

Scheduling only: reuse the existing stage search and formal kinematic backend.
The adaptive budget excludes all deduplicated corner initial observations.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import write_json
from tasktol.tolerance.labeling import SEARCH_SOLUTION_LABEL_POLICY, label_from_observation
from benchmark_difficult_seed_screen import OUTPUT as SOURCE
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import environment_manifest
from benchmark_post_then_pre_clearance import (
    best_observation, immutable_json, observe, probe_design, search_stage, trial_file,
)
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import digest, read, sha
from benchmark_stage_tolerance_corners import stage_config
from prepare_spearmint_reference import DEFAULT_CACHE

OUTPUT = Path("analysis_results/difficult_post_cbo_extra16_domain_randomized_kinematic_20261010")
PROTOCOL = Path("experiment_records/2026-10-10_difficult_post_cbo/protocol_zh.md")
SEARCH_FILES = (__file__, "benchmark_post_then_pre_clearance.py", "benchmark_paper_cbo.py",
                "benchmark_stage_tolerance_corners.py", "benchmark_stage_joint_search.py",
                "benchmark_stage_clearance_compare.py", "benchmark_paper_cbo_ablation.py")


def query_counts(design, additional_budget):
    """Initial observations never consume the requested adaptive budget."""
    if type(additional_budget) is not int or additional_budget < 0:
        raise ValueError("Nonnegative integer additional budget required")
    initial = len(design["initial_caps_deg"])
    domain = design["grid_point_count"]
    if not 1 <= initial <= domain:
        raise ValueError("Invalid initial/domain counts")
    return dict(initial_queries=initial, additional_query_budget=additional_budget,
                total_query_cap=initial+additional_budget,
                expected_queries=min(domain, initial+additional_budget))


def prepare(source, output, additional_budget=16):
    old, summary = read(source/"manifest.json"), read(source/"summary.json")
    fingerprint = code_fingerprint()
    if (not summary["complete"] or not summary["all_targets_reached"]
            or summary["selected_count"] != 250 or len(summary["tasks"]) != 10
            or not old["environment_randomization"]
            or fingerprint != old["backend_code_sha256"]):
        raise ValueError("Require unchanged completed ten-task DR cohort of 250 cases")
    settings = dict(additional_budget=additional_budget, master_seed=20261010,
                    burnin=100, mcmc_iters=10, cache=str(DEFAULT_CACHE.resolve()))
    cases = []
    for task in summary["tasks"]:
        if task["selected_count"] != 25:
            raise ValueError("Require exactly25 seeds per task")
        for relative in task["selected_pair_paths"]:
            pair_path = source/relative
            pair = read(pair_path)
            original_path = pair_path.parent/"base_config.json"
            base = read(original_path)
            identity = base.pop("config_sha256")
            if digest(base) != identity or pair["config_sha256"] != identity or not pair["selected"]:
                raise ValueError("Invalid source configuration/selection")
            for path, expected in zip(pair["raw_trial_paths"], pair["raw_trial_sha256"]):
                if sha(path) != expected:
                    raise ValueError("Changed screening raw trial")
            if base["environment_seed"] != pair["seed"] or base["environment_randomization_probability"] != 1:
                raise ValueError("Domain randomization must remain fully enabled")
            base.update(step_deg=5, kinematic_continue_after_table_contact=True)
            config = stage_config(base, "postgrasp", output/"cases"/base["case_id"]/"post")
            config["config_sha256"] = digest(config)
            immutable_json(Path(config["root"])/"base_config.json", config)
            cases.append(dict(case=base["case_id"], task_name=task["task_name"], config=config,
                source_pair_path=str(pair_path.resolve()), source_pair_sha256=sha(pair_path),
                source_nominal_path=pair["raw_trial_paths"][1],
                source_nominal_sha256=pair["raw_trial_sha256"][1]))
    manifest = dict(source=str(source.resolve()), source_manifest_sha256=sha(source/"manifest.json"),
        source_summary_sha256=sha(source/"summary.json"), backend_code_sha256=fingerprint,
        cases=cases, settings=settings, code_sha256={p:sha(p) for p in SEARCH_FILES},
        environment=environment_manifest(DEFAULT_CACHE), protocol_sha256=sha(PROTOCOL),
        budget_semantics=f"deduplicated initial corners PLUS{additional_budget} adaptive queries; probe separate",
        execution_mode="kinematic", pre_fixed_caps_deg=[0]*6, clearance_m=.005,
        post_policy="ordinary Spearmint CEI; feasible full velocities only; frozen initial normalization",
        observation_policy="continue after table contact; still infeasible below5mm",
        partial_probe_policy="record partial peaks; zero POST samples do not define a zero domain",
        reference_collection=False, pre_search=False, repeats=1)
    immutable_json(output/"manifest.json", manifest)
    return manifest


def validate_cohort(cohort):
    """Require the frozen ten-task 25 difficult + five improvable input."""
    if (not cohort["complete"] or cohort["robot"] != "panda"
            or not cohort["domain_randomization_enabled"]
            or cohort["execution_mode"] != "kinematic" or cohort["clearance_m"] != .005
            or len(cohort["tasks"]) != 10 or len(cohort["cases"]) != 300):
        raise ValueError("Require completed DR kinematic 300-case cohort")
    ids = [(c["task_id"], c["seed"]) for c in cohort["cases"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate cohort task/seed")
    counts = Counter((c["task_id"], c["group"]) for c in cohort["cases"])
    hard = "full30_failed_or_velocity_worse"
    soft = "full30_success_better_than_zero_but_not_optimal"
    task_ids = {t["task_id"] for t in cohort["tasks"]}
    if (len(task_ids) != 10 or {c["task_id"] for c in cohort["cases"]} != task_ids
            or any(counts[(uid, hard)] != 25 or counts[(uid, soft)] != 5 for uid in task_ids)):
        raise ValueError("Require 25 difficult and five improvable cases per task")


def prepare_cohort(cohort_path, output, additional_budget=8):
    # No task runner or rollout is added: reuse the existing POST scheduler.
    cohort_path, output = Path(cohort_path), Path(output)
    cohort = read(cohort_path)
    validate_cohort(cohort)
    query_counts(dict(initial_caps_deg=[[0]*6], grid_point_count=1), additional_budget)
    fingerprint = code_fingerprint()
    if fingerprint != cohort["backend_code_sha256"]:
        raise ValueError("Cohort backend changed; do not silently relabel a different planner")
    names = {t["task_id"]: t["task_name"] for t in cohort["tasks"]}
    cases = []
    for entry in cohort["cases"]:
        for key in ("pair", "base_config"):
            if sha(entry[f"{key}_path"]) != entry[f"{key}_sha256"]:
                raise ValueError("Changed cohort source file")
        pair, base = read(entry["pair_path"]), read(entry["base_config_path"])
        identity = base.pop("config_sha256")
        if (digest(base) != identity or pair["config_sha256"] != identity
                or base["code_sha256"] != fingerprint
                or (pair["task_id"], pair["seed"]) != (entry["task_id"], entry["seed"])
                or base["environment_seed"] != entry["seed"]
                or base["environment_randomization_probability"] != 1
                or base["execution_mode"] != "kinematic" or base["clearance_m"] != .005):
            raise ValueError("Cohort scene, planner or feasibility conditions changed")
        for path, expected in zip(pair["raw_trial_paths"], pair["raw_trial_sha256"]):
            if sha(path) != expected:
                raise ValueError("Changed screening raw trial")
        base.update(step_deg=5, kinematic_continue_after_table_contact=True)
        config = stage_config(base, "postgrasp", output/"cases"/base["case_id"]/"post")
        config["config_sha256"] = digest(config)
        immutable_json(Path(config["root"])/"base_config.json", config)
        cases.append(dict(case=base["case_id"], task_name=names[entry["task_id"]],
            group=entry["group"], config=config,
            source_pair_path=entry["pair_path"], source_pair_sha256=entry["pair_sha256"],
            source_nominal_path=pair["raw_trial_paths"][1],
            source_nominal_sha256=pair["raw_trial_sha256"][1]))
    manifest = dict(source=str(cohort_path.resolve()), source_cohort_sha256=sha(cohort_path),
        backend_code_sha256=fingerprint, cases=cases,
        settings=dict(additional_budget=additional_budget, master_seed=20261012,
            burnin=100, mcmc_iters=10, cache=str(DEFAULT_CACHE.resolve())),
        code_sha256={p:sha(p) for p in SEARCH_FILES}, environment=environment_manifest(DEFAULT_CACHE),
        budget_semantics=f"deduplicated initial corners PLUS{additional_budget} adaptive queries; probe separate",
        execution_mode="kinematic", pre_fixed_caps_deg=[0]*6, clearance_m=.005,
        post_policy="ordinary Spearmint CEI; feasible full velocities only; frozen initial normalization",
        observation_policy="continue after table contact; still infeasible below5mm",
        partial_probe_policy="record partial peaks; zero POST samples do not define a zero domain",
        stop_policy="grid exhaustion or fixed budget only; no witness/CEI early stop",
        reference_collection=False, pre_search=False, repeats=1)
    immutable_json(output/"manifest.json", manifest)
    return manifest


def audit_trial(raw, config, expected_randomization):
    if raw["runtime_error"] or raw["config_sha256"] != config["config_sha256"]:
        raise ValueError("Runtime failure or wrong trial identity")
    payload = raw["rollout"]
    result = payload["counterfactual_result"]
    spec = result["spec"]
    if (any(raw["pre_caps_deg"]) or payload["execution_mode"] != "kinematic"
            or payload["physics_steps"] != 0 or spec["environment_seed"] != config["environment_seed"]
            or spec["environment_randomization_probability"] != 1
            or not spec["kinematic_continue_after_table_contact"]
            or result["domain_randomization"] != expected_randomization):
        raise ValueError("PRE release, wrong backend/DR, or layout differs from screening")
    minimum = payload["robot_table_clearance"]["distribution"]["minimum_m"]
    if raw["success"]:
        velocity = raw["velocity_rad_s"]
        if (not raw["trajectory_complete"] or minimum is None or minimum < .005
                or velocity is None or not math.isfinite(velocity)):
            raise ValueError("Invalid qualified objective")
    elif raw["velocity_rad_s"] is not None:
        raise ValueError("Failed velocity leaked into ordinary CBO")


def run_case(job):
    case, settings, code, fingerprint = job
    started = time.monotonic()
    if code_fingerprint() != fingerprint or any(sha(p) != h for p,h in code.items()):
        raise ValueError("Backend/search code changed during experiment")
    config = case["config"]
    root = Path(config["root"])
    if sha(case["source_nominal_path"]) != case["source_nominal_sha256"]:
        raise ValueError("Source nominal changed")
    randomized = read(case["source_nominal_path"])["rollout"]["counterfactual_result"]["domain_randomization"]
    design = probe_design(config)
    audit_trial(read(root/"trials/baseline_30.json"), config, randomized)
    # Always evaluate zero, even when the probe failed before reaching POST.
    zero = observe(config, [0.0]*6)
    audit_trial(read(trial_file(config, [0.0]*6)), config, randomized)
    if design["baseline_stage_samples"] == 0 and any(config["stage_mask"]):
        result = dict(case=case["case"], task_name=case["task_name"],
            status="post_unobserved; no inferred search domain", selected_post_caps_deg=None,
            selected_post_velocity_rad_s=None, initial_queries=1, adaptive_queries=0,
            post_queries=1, probe_calls=1, post_design=design, zero_success=zero["success"],
            zero_reason=zero["reason"], additional_query_budget=settings["additional_budget"],
            selection_scope="no valid POST peak domain; zero observation saved")
    else:
        counts = query_counts(design, settings["additional_budget"])
        local_settings = dict(settings, budget=counts["total_query_cap"])
        state = search_stage(config, design, local_settings, code)
        observations = state["observations"]
        if (len(observations) != counts["expected_queries"]
                or [o["post_caps_deg"] for o in observations[:counts["initial_queries"]]] != design["initial_caps_deg"]
                or len({o["index"] for o in observations}) != len(observations)):
            raise ValueError("Initial order, extra budget, or duplicate query audit failed")
        for o in observations:
            audit_trial(read(o["raw_trial_path"]), config, randomized)
        selected = best_observation(observations)
        result = dict(case=case["case"], task_name=case["task_name"],
            status="selected" if selected else "no_feasible_post_within_budget",
            selected_post_caps_deg=selected["post_caps_deg"] if selected else None,
            selected_post_velocity_rad_s=selected["velocity_rad_s"] if selected else None,
            selected_query=observations.index(selected)+1 if selected else None,
            selected_from_initial=(observations.index(selected)<counts["initial_queries"]) if selected else None,
            **counts, adaptive_queries=len(observations)-counts["initial_queries"],
            post_queries=len(observations), probe_calls=1, post_design=design,
            successful_queries=sum(o["success"] for o in observations),
            zero_success=zero["success"], zero_reason=zero["reason"],
            domain_exhausted=len(observations)==design["grid_point_count"],
            post_search_sha256=sha(root/"search/post_000.json"),
            selection_scope="best observed qualified full velocity, not a global-optimum claim")
    result["elapsed_seconds_this_invocation"] = time.monotonic()-started
    if "group" in case:
        result["group"] = case["group"]
    write_json(root.parent/"post_selection.json", result)
    return result


def summarize(output, manifest, errors=()):
    results = []
    for case in manifest["cases"]:
        path = Path(case["config"]["root"]).parent/"post_selection.json"
        if path.exists():
            results.append(read(path))
    tasks = []
    for task_id in dict.fromkeys(c["config"]["case"]["task_id"] for c in manifest["cases"]):
        rows = [r for r in results if r["case"].startswith(task_id+"/")]
        total = sum(c["config"]["case"]["task_id"] == task_id for c in manifest["cases"])
        tasks.append(dict(task_id=task_id, completed=len(rows), total=total,
            selected=sum(r["status"]=="selected" for r in rows),
            queries=sum(r["post_queries"] for r in rows),
            adaptive_queries=sum(r["adaptive_queries"] for r in rows)))
    result = dict(complete=len(results)==len(manifest["cases"]) and not errors,
        completed_cases=len(results), total_cases=len(manifest["cases"]), errors=list(errors),
        selected=sum(r["status"]=="selected" for r in results), tasks=tasks, results=results,
        initial_queries=sum(r["initial_queries"] for r in results),
        adaptive_queries=sum(r["adaptive_queries"] for r in results),
        post_queries=sum(r["post_queries"] for r in results), probe_calls=len(results))
    write_json(output/"summary.json", result)
    if result["complete"]:
        by_case = {r["case"]:r for r in results}
        labels = []
        for case in manifest["cases"]:
            row = by_case[case["case"]]
            root = Path(case["config"]["root"])
            checkpoint = read(root/"search/post_000.json") if (root/"search/post_000.json").exists() else None
            best = best_observation(checkpoint["state"]["observations"]) if checkpoint else None
            labels.append(dict(case=case["case"], task_id=case["config"]["case"]["task_id"],
                seed=case["config"]["case"]["seed"], group=case.get("group"), status=row["status"],
                pre_caps_deg=[0]*6, post_caps_deg=row["selected_post_caps_deg"],
                velocity_rad_s=row["selected_post_velocity_rad_s"],
                initial_queries=row["initial_queries"], adaptive_queries=row["adaptive_queries"],
                source_pair_path=case["source_pair_path"], source_pair_sha256=case["source_pair_sha256"],
                post_config_path=str((root/"base_config.json").resolve()),
                selection_path=str((root.parent/"post_selection.json").resolve()),
                raw_trial_path=best["raw_trial_path"] if best else None,
                raw_trial_sha256=best["raw_trial_sha256"] if best else None))
            if best is not None:
                labels[-1].update(label_from_observation(best))
        write_json(output/"post_labels.json", dict(complete=True, source_manifest_sha256=sha(output/"manifest.json"),
            label_policy=SEARCH_SOLUTION_LABEL_POLICY,
            additional_budget=manifest["settings"]["additional_budget"], cases=labels))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--cohort", type=Path, help="Frozen 300-case cohort.json; overrides --source")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--additional-budget", type=int, default=16)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.additional_budget < 0:
        parser.error("Positive workers and nonnegative additional budget required")
    os.environ.update(_THREAD_ENV)
    manifest = (prepare_cohort(args.cohort, args.output, args.additional_budget) if args.cohort else
                prepare(args.source, args.output, args.additional_budget))
    if args.prepare_only:
        return
    errors = []
    started = time.monotonic()
    summarize(args.output, manifest)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case, (case, manifest["settings"], manifest["code_sha256"],
                   manifest["backend_code_sha256"])):case for case in manifest["cases"]}
        for future in as_completed(futures):
            case = futures[future]
            try:
                future.result()
            except Exception as error:
                record = dict(case=case["case"], error=f"{type(error).__name__}: {error}")
                errors.append(record)
                write_json(Path(case["config"]["root"]).parent/"runtime_error.json", record)
            progress = summarize(args.output, manifest, errors)
            progress["elapsed_seconds"] = time.monotonic()-started
            write_json(args.output/"progress.json", progress)
            print({k:progress[k] for k in ("completed_cases", "total_cases", "selected",
                "adaptive_queries", "post_queries", "errors", "elapsed_seconds")}, flush=True)
    if progress["complete"]:
        write_json(args.output/"completion.json", dict(complete=True,
            cases=progress["completed_cases"], post_queries=progress["post_queries"],
            adaptive_queries=progress["adaptive_queries"], probe_calls=progress["probe_calls"],
            elapsed_seconds=time.monotonic()-started, physics_steps=0))
    else:
        raise RuntimeError(f"{len(errors)} runtime errors; checkpoints preserved, resume same command")


if __name__ == "__main__":
    main()
