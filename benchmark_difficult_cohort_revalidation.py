"""Revalidate the original difficult cohort; never replace rejected seeds.

Only scheduling, provenance and comparisons live here. The original run_pair
owns both conditions and delegates to the sole formal execution backend.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import write_json
from benchmark_difficult_seed_screen import (
    OUTPUT as SOURCE, TASKS, digest, immutable, read, run_pair,
)
from benchmark_full_tolerance_success import task_config
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_seed_pre_grid_prior import code_fingerprint
from tasktol.tolerance.annotations import static_stage_rotation_masks

OUTPUT = Path("analysis_results/difficult_cohort_revalidation_20261012")
PLANNING_KEYS = {"nominal_plan_table", "nominal_plan_tables", "semantic_goal_perturbations"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(source, output):
    old_manifest, old_summary = read(source / "manifest.json"), read(source / "summary.json")
    if (not old_summary["complete"] or not old_summary["all_targets_reached"]
            or old_summary["selected_count"] != 250 or len(old_summary["tasks"]) != 10
            or not old_manifest["environment_randomization"] or old_manifest["clearance_m"] != .005):
        raise ValueError("Require the completed 10x25 DR-on, 5mm original cohort")
    source_tasks = {t["task_id"]: t for t in old_manifest["tasks"]}
    cases, seen = [], set()
    for group in old_summary["tasks"]:
        uid = group["task_id"]
        if uid not in TASKS or group["selected_count"] != 25 or len(group["selected_pair_paths"]) != 25:
            raise ValueError("Require the original 25 selected pairs for every task")
        current = task_config(uid)
        masks = [list(m) for m in static_stage_rotation_masks(current["runtime_scene"], current["runtime_task"])]
        if masks != source_tasks[uid]["declared_masks"]:
            raise ValueError("Task release masks changed; original condition no longer matches")
        for relative in group["selected_pair_paths"]:
            path = source / relative
            old = read(path)
            key = (uid, old["seed"])
            if not old["selected"] or old["task_id"] != uid or key in seen:
                raise ValueError("Unselected, mismatched or duplicated source seed")
            config = read(path.parent / "base_config.json")
            if (config["config_sha256"] != old["config_sha256"]
                    or config["config_sha256"] != digest({k: v for k, v in config.items() if k != "config_sha256"})
                    or config["case"]["seed"] != old["seed"]
                    or config["environment_seed"] != old["seed"]
                    or config["environment_randomization_probability"] != 1.):
                raise ValueError("Invalid original initialization/configuration")
            if any(config["case"][k] != v for k, v in current.items()):
                raise ValueError("Task registration changed")
            for raw, expected in zip(old["raw_trial_paths"], old["raw_trial_sha256"]):
                if sha(raw) != expected:
                    raise ValueError("Original raw trial changed")
            seen.add(key)
            cases.append(dict(task=dict(current, declared_masks=masks), seed=old["seed"],
                source_pair_path=str(path.resolve()), source_pair_sha256=sha(path),
                original_category=old["category"], source_nominal_path=old["raw_trial_paths"][1],
                source_nominal_sha256=old["raw_trial_sha256"][1]))
    if len(cases) != 250 or len(source_tasks) != 10:
        raise ValueError("Incomplete fixed cohort")
    manifest = dict(source=str(source.resolve()), source_manifest_sha256=sha(source / "manifest.json"),
        source_summary_sha256=sha(source / "summary.json"), cases=cases,
        backend_code_sha256=code_fingerprint(), script_sha256=sha(__file__),
        pair_script_sha256=sha("benchmark_difficult_seed_screen.py"), uv_lock_sha256=sha("uv.lock"),
        selection_rule=old_manifest["selection_rule"], metric=old_manifest["metric"],
        robot="panda", execution_mode="kinematic", physics_steps=0, clearance_m=.005,
        environment_randomization_probability=1., nominal_selection_enabled=True,
        cohort_policy="same 250 source seeds; no reselection, replacements, or POST search",
        layout_audit="all original non-planning DR metadata equal; new full/zero DR metadata equal",
        comparison_epsilon_rad_s=1e-12)
    immutable(output / "manifest.json", manifest)
    return manifest


def audit_pair(raws, original):
    """Compare initialization metadata, allowing changed plan/goal references."""
    environments = []
    for raw in raws:
        result = raw["rollout"]["counterfactual_result"]
        if (raw["runtime_error"] or result["spec"]["execution_mode"] != "kinematic"
                or not result["spec"]["nominal_plan_selection_enabled"]
                or raw["rollout"]["physics_steps"] != 0):
            raise ValueError("Wrong execution/selection mode or runtime error")
        environments.append(result["domain_randomization"])
    if environments[0] != environments[1]:
        raise ValueError("Full30 and zero do not use the same initialization/nominal choice")
    old = original["rollout"]["counterfactual_result"]["domain_randomization"]
    changed = [k for k, v in old.items() if k not in PLANNING_KEYS and environments[0].get(k) != v]
    if changed:
        raise ValueError(f"Original initialization changed: {changed}")
    return dict(initialization_metadata_equal=True, full_zero_randomization_equal=True,
        semantic_perturbations_equal=old.get("semantic_goal_perturbations") == environments[0].get("semantic_goal_perturbations"),
        nominal_plan_table=environments[0].get("nominal_plan_table"))


def job(case, output, manifest):
    if (code_fingerprint() != manifest["backend_code_sha256"]
            or sha(__file__) != manifest["script_sha256"]
            or sha("benchmark_difficult_seed_screen.py") != manifest["pair_script_sha256"]
            or sha(case["source_pair_path"]) != case["source_pair_sha256"]
            or sha(case["source_nominal_path"]) != case["source_nominal_sha256"]):
        raise ValueError("Changed frozen source/backend")
    result = run_pair(case["task"], case["seed"], str(output.resolve()), manifest["backend_code_sha256"], True)
    pair = result["row"]
    audit = audit_pair([read(p) for p in pair["raw_trial_paths"]], read(case["source_nominal_path"]))
    row = dict(task_id=pair["task_id"], seed=pair["seed"],
        original_category=case["original_category"], still_difficult=pair["selected"],
        current_category=pair["category"], full30=pair["full30"], nominal=pair["nominal"],
        both_failed=pair["both_failed"], comparable=pair["comparable"],
        velocity_difference_rad_s=pair["velocity_difference_rad_s"],
        relative_velocity_change=pair["relative_velocity_change"],
        pair_path=str((output / pair["task_id"] / f"seed_{pair['seed']:05d}" / "pair.json").resolve()),
        audit=audit)
    immutable(Path(row["pair_path"]).parent / "revalidation.json", row)
    return row


def summarize(output, manifest, rows, errors=()):
    ordered = sorted(rows, key=lambda r: (r["task_id"], r["seed"]))
    tasks = []
    for uid in TASKS:
        group = [r for r in ordered if r["task_id"] == uid]
        tasks.append(dict(task_id=uid, task_name=TASKS[uid], total=25, completed=len(group),
            still_difficult=sum(r["still_difficult"] for r in group),
            full30_failed=sum(r["current_category"] == "full30_failed" for r in group),
            velocity_worse=sum(r["current_category"] == "full30_velocity_worse" for r in group),
            both_failed=sum(r["both_failed"] for r in group),
            nominal_failed=sum(not r["nominal"]["success"] for r in group),
            no_longer_difficult_seeds=[r["seed"] for r in group if not r["still_difficult"]],
            retained_seeds=[r["seed"] for r in group if r["still_difficult"]]))
    summary = dict(complete=len(ordered) == len(manifest["cases"]) and not errors,
        total_cases=250, completed_cases=len(ordered), retained=sum(r["still_difficult"] for r in ordered),
        no_longer_difficult=sum(not r["still_difficult"] for r in ordered), errors=list(errors), tasks=tasks,
        category_transitions=dict(Counter(r["original_category"] + " -> " + r["current_category"] for r in ordered)),
        rows=ordered)
    write_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 10:
        parser.error("Require workers 1..10")
    os.environ.update(_THREAD_ENV)
    manifest = prepare(args.source, args.output)
    started, rows, errors = time.monotonic(), [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(job, c, args.output, manifest): c for c in manifest["cases"]}
        for future in as_completed(pending):
            case = pending[future]
            try:
                rows.append(future.result())
            except Exception as error:
                failure = dict(task_id=case["task"]["task_id"], seed=case["seed"], error=f"{type(error).__name__}: {error}")
                errors.append(failure)
                write_json(args.output / failure["task_id"] / f"seed_{failure['seed']:05d}" / "audit_error.json", failure)
            progress = summarize(args.output, manifest, rows, errors)
            print(dict(completed=len(rows), total=250, retained=progress["retained"], errors=len(errors),
                seconds=round(time.monotonic() - started, 2)), flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} runtime/audit errors; not classified as robot failures")
    write_json(args.output / "completion.json", dict(complete=True, cases=len(rows),
        paired_backend_conditions=2 * len(rows), elapsed_seconds=time.monotonic() - started,
        physics_steps=0, retained=progress["retained"], no_longer_difficult=progress["no_longer_difficult"]))


if __name__ == "__main__":
    main()
