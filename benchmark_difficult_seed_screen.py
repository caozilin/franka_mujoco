"""Sequential paired FK screening; stop at 25 difficult seeds per task.

Only experiment scheduling and summaries live here. Both conditions delegate
to run_trial and the same maintained execution backend as existing annotation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import math
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import write_json
from benchmark_custom_layout_pre_grid import DIRECTIONS, effective_caps, run_trial
from benchmark_full_tolerance_success import task_config
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_seed_pre_grid_prior import code_fingerprint
from tasktol.tolerance.annotations import static_stage_rotation_masks

TASKS = {
    "geometry_region_cylinder_lying": "躺下圆柱→白色区域",
    "geometry_region_cylinder_upright": "竖直圆柱→白色区域",
    "geometry_region_box_lying": "躺下长方体→白色区域",
    "geometry_region_box_upright": "竖直长方体→白色区域",
    "geometry_plate_cylinder_lying": "躺下圆柱→tray",
    "geometry_plate_cylinder_lying_stable": "躺下圆柱→tray（保持不倾倒）",
    "geometry_plate_ball": "球→tray",
    "cylinder_to_narrow_box": "圆柱→窄盒",
    "adjust_cylindrical_bottle": "扶圆柱瓶",
    "adjust_rectangular_bottle": "扶长方体瓶",
}
OUTPUT = Path("analysis_results/difficult_seed_screen_domain_randomized_kinematic_20261010_table_bounded_v59")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def immutable(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f"Changed experiment configuration: {path}")
    write_json(path, value)


def make_config(task, seed, output, fingerprint, environment_randomization=True):
    masks = task["declared_masks"]
    pre, post = [effective_caps([30.0]*6, mask) for mask in masks]
    root = output/task["task_id"]/f"seed_{seed:05d}"
    case = {k:v for k,v in task.items() if k != "declared_masks"}
    case.update(seed=seed, robot="panda")
    config = dict(case=case, case_id=f"{task['task_id']}/seed_{seed:05d}",
        root=str(root.resolve()), snapshot=None, search_stage="pregrasp",
        stage_mask=masks[0], pre_mask=masks[0], post_mask=masks[1],
        fixed_pre_caps_deg=[0.0]*6, fixed_post_caps_deg=post,
        full30_pre_caps_deg=pre, full30_post_caps_deg=post,
        clearance_m=.005, record_robot_table_clearance=True,
        constraint_only_clearance_recording=True,
        kinematic_continue_after_table_contact=False,
        execution_mode="kinematic", semantic_subtask_index=0, semantic_subtask_count=1,
        environment_seed=seed if environment_randomization else -1,
        environment_randomization_probability=1.0 if environment_randomization else 0.0,
        direction_order=list(DIRECTIONS), frame_mode="realtime_nominal",
        objective="squared_delta_q_only; EMA release=0", preset_horizon=1,
        ipopt_max_iterations=20, ipopt_max_cpu_time_s=1e6,
        code_sha256=fingerprint,
        clearance_domain="solved_joint_positions_10hz_fk; no physics/interpolation",
        task_success_semantics="complete kinematic feasibility and >=5mm; not physical placement")
    config["config_sha256"] = digest(config)
    return config


def classify_pair(full, nominal, epsilon=1e-12):
    """Runtime exceptions are not robot failures; speed needs two valid runs."""
    if full["runtime_error"] or nominal["runtime_error"]:
        raise RuntimeError("Runtime error must be resolved, not counted as difficulty")
    if not full["success"]:
        return True, "full30_failed"
    if not nominal["success"]:
        return False, "nominal_failed_full30_passed_uncomparable"
    a, b = full["velocity_rad_s"], nominal["velocity_rad_s"]
    if any(v is None or not math.isfinite(v) for v in (a,b)):
        raise ValueError("Qualified runs need finite paired velocities")
    if a-b > epsilon:
        return True, "full30_velocity_worse"
    return False, "full30_velocity_better_or_equal"


def compact_trial(row):
    payload = row["rollout"]
    return dict(success=row["success"], reason=row["reason"],
        task_success=row["task_success"], trajectory_complete=row["trajectory_complete"],
        velocity_rad_s=row["velocity_rad_s"],
        clearance_pass=row["annotation_clearance_pass"],
        minimum_table_clearance_m=payload["robot_table_clearance"]["distribution"]["minimum_m"],
        pre_caps_deg=row["pre_caps_deg"], post_caps_deg=row["post_caps_deg"],
        release_statistics=payload["release_statistics"],
        execution_mode=payload["execution_mode"], physics_steps=payload["physics_steps"],
        standard_metrics_diagnostic=payload["standard_metrics"])


def run_pair(task, seed, output, fingerprint, environment_randomization=True):
    os.environ.update(_THREAD_ENV)
    config = make_config(task, seed, Path(output), fingerprint, environment_randomization)
    root = Path(config["root"])
    immutable(root/"base_config.json", config)
    started = time.monotonic()
    paths = [root/"trials"/"baseline_30.json", root/"trials"/"nominal_strict.json"]
    new_calls = sum(not p.exists() or read(p)["runtime_error"] for p in paths)
    full = run_trial(config, None, retry_runtime_errors=True)
    nominal = run_trial(config, None, strict=True, retry_runtime_errors=True)
    for row in (full, nominal):
        if row["runtime_error"]:
            raise RuntimeError(f"{config['case_id']}: {row.get('error')}")
        payload = row["rollout"]
        if payload["execution_mode"] != "kinematic" or payload["physics_steps"] != 0:
            raise ValueError("Screening must not use physics")
        if payload["declared_stage_rotation_masks"] != task["declared_masks"]:
            raise ValueError("Configured masks differ from backend-authored masks")
    if full["pre_caps_deg"] != config["full30_pre_caps_deg"] or full["post_caps_deg"] != config["full30_post_caps_deg"]:
        raise ValueError("Incorrect full30 bounds")
    if any(nominal["pre_caps_deg"]+nominal["post_caps_deg"]):
        raise ValueError("Nominal condition released tolerance")
    selected, category = classify_pair(full, nominal)
    comparable = full["success"] and nominal["success"]
    a,b = full["velocity_rad_s"], nominal["velocity_rad_s"]
    row = dict(task_id=task["task_id"], seed=seed, config_sha256=config["config_sha256"],
        selected=selected, category=category, comparable=comparable,
        both_failed=not full["success"] and not nominal["success"],
        full30=compact_trial(full), nominal=compact_trial(nominal),
        velocity_difference_rad_s=a-b if comparable else None,
        relative_velocity_change=(a-b)/b if comparable and b else None,
        raw_trial_paths=[str(p.resolve()) for p in paths],
        raw_trial_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
        elapsed_seconds=time.monotonic()-started)
    path = root/"pair.json"
    if path.exists():
        previous = read(path)
        if {k:v for k,v in previous.items() if k != "elapsed_seconds"} != {k:v for k,v in row.items() if k != "elapsed_seconds"}:
            raise ValueError("Resumed pair changed")
        row = previous
    else:
        write_json(path, row)
    return dict(row=row, new_backend_calls=new_calls)


def excluded_seeds(manifest, task_id):
    return {e["seed"] for e in manifest.get("exclusions", []) if e["task_id"] == task_id}


def next_seed(rows, excluded, max_seeds):
    seed = rows[-1]["seed"]+1 if rows else 0
    while seed < max_seeds and seed in excluded:
        seed += 1
    return seed


def task_summary(task_id, rows, target, max_seeds, excluded=()):
    ordered = sorted(rows, key=lambda r:r["seed"])
    n = len(ordered)
    selected = [r for r in ordered if r["selected"]]
    r = len(selected)
    failed = sum(not x["full30"]["success"] for x in ordered)
    worse = sum(x["category"] == "full30_velocity_worse" for x in ordered)
    comparable = sum(x["comparable"] for x in ordered)
    reached = r >= target
    exhausted = next_seed(ordered, set(excluded), max_seeds) == max_seeds
    attempted = ordered[-1]["seed"]+1 if ordered else 0
    omitted = sorted(s for s in excluded if s < attempted)
    return dict(task_id=task_id, task_name=TASKS[task_id], tested_seeds=n,
        traversed_seed_indices=attempted, excluded_count=len(omitted), excluded_seeds=omitted,
        selected_count=r, selected_seeds=[x["seed"] for x in selected],
        target_reached=reached, seed_limit_reached=exhausted,
        status="target_reached" if reached else "seed_limit_reached" if exhausted else "running",
        full30_failed=failed, full30_failure_reasons=dict(Counter(
            x["full30"]["reason"] for x in ordered if not x["full30"]["success"])),
        full30_velocity_worse=worse, comparable_pairs=comparable,
        nominal_failed=sum(not x["nominal"]["success"] for x in ordered),
        both_failed=sum(x["both_failed"] for x in ordered),
        nominal_failed_full30_passed=sum(x["category"] == "nominal_failed_full30_passed_uncomparable" for x in ordered),
        observed_difficulty_fraction=r/n if n else None,
        # For inverse-binomial sampling stopped exactly at r>1 events.
        inverse_sampling_unbiased_probability=(r-1)/(n-1) if reached and r == target and r>1 else None,
        observed_full30_failure_fraction=failed/n if n else None,
        observed_degradation_fraction_among_comparable=worse/comparable if comparable else None,
        logical_backend_calls=2*n,
        selected_pair_paths=[f"{task_id}/seed_{x['seed']:05d}/pair.json" for x in selected])


def summarize(output, manifest, rows, new_calls, started):
    tasks = [task_summary(t["task_id"], rows[t["task_id"]], manifest["target"], manifest["max_seeds"],
                         excluded_seeds(manifest, t["task_id"]))
             for t in manifest["tasks"]]
    payload = dict(complete=all(t["status"] != "running" for t in tasks),
        all_targets_reached=all(t["target_reached"] for t in tasks), tasks=tasks,
        tested_seeds=sum(t["tested_seeds"] for t in tasks),
        traversed_seed_indices=sum(t["traversed_seed_indices"] for t in tasks),
        excluded_count=sum(t["excluded_count"] for t in tasks),
        selected_count=sum(t["selected_count"] for t in tasks),
        logical_backend_calls=sum(t["logical_backend_calls"] for t in tasks),
        new_backend_calls_this_invocation=new_calls, pid=os.getpid(),
        elapsed_seconds_this_invocation=time.monotonic()-started)
    write_json(output/"summary.json", payload)
    return payload


def prepare(output, task_ids, target, max_seeds, environment_randomization=True, exclusions=(), source=None):
    tasks = []
    for task_id in task_ids:
        task = task_config(task_id)
        masks = static_stage_rotation_masks(task["runtime_scene"], task["runtime_task"])
        if masks is None:
            raise ValueError("This screen requires a static single-subtask task mask")
        tasks.append(dict(task, declared_masks=[list(m) for m in masks]))
    if any(e["task_id"] not in task_ids or type(e["seed"]) is not int or not 0 <= e["seed"] < max_seeds for e in exclusions):
        raise ValueError("Exclusion outside selected tasks/seed range")
    if len({(e["task_id"],e["seed"]) for e in exclusions}) != len(exclusions):
        raise ValueError("Duplicate exclusion")
    manifest = dict(tasks=tasks, target=target, max_seeds=max_seeds, start_seed=0,
        exclusions=sorted(exclusions, key=lambda e:(e["task_id"],e["seed"])),
        exclusion_policy="explicit user exclusions; no automatic runtime-error skipping; not counted as failure or probability denominator",
        selection_rule="full30_failed OR (both_qualified AND full30_velocity > nominal_velocity + 1e-12)",
        nominal_failed_full30_passed_policy="uncomparable; not selected",
        both_failed_policy="selected by full30 failure; separately reported",
        selection_order="seed 0 upward independently per task; no historical enrichment",
        execution_mode="kinematic", robot="panda", clearance_m=.005,
        white_region_containment="actual finite-plane corners inside translated table, with 15mm edge margin",
        environment_randomization=environment_randomization,
        environment_randomization_probability=1.0 if environment_randomization else 0.0,
        environment_seed_policy="episode seed for every pair" if environment_randomization else "disabled (-1)",
        randomized_components=["object variant/size/color/layout", "semantic goals", "table translation", "front camera", "lighting"]
            if environment_randomization else ["object variant/size/color/layout", "semantic goals"],
        backend_code_sha256=code_fingerprint(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        uv_lock_sha256=hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest(),
        probability_scope="valid project seeded initializations after explicit exclusions; inverse-binomial stopping",
        metric="mean L2 joint velocity of complete optimized 10Hz FK trajectory, rad/s")
    if source is not None:
        old = read(source/"manifest.json")
        keys = ("tasks", "target", "max_seeds", "selection_rule", "execution_mode", "robot", "clearance_m",
                "environment_randomization", "environment_randomization_probability", "backend_code_sha256", "uv_lock_sha256")
        if any(old[k] != manifest[k] for k in keys):
            raise ValueError("Source backend or paired experiment semantics changed; cannot import")
        manifest["source"] = str(source.resolve())
        manifest["source_manifest_sha256"] = hashlib.sha256((source/"manifest.json").read_bytes()).hexdigest()
    immutable(output/"manifest.json", manifest)
    for e in manifest["exclusions"]:
        immutable(output/e["task_id"]/f"seed_{e['seed']:05d}"/"excluded.json", dict(e,
            selected=False, excluded_from_probability_denominator=True,
            prior_exception_directory=str((source/e["task_id"]/f"seed_{e['seed']:05d}").resolve()) if source else None))
    return manifest


def import_source_pairs(output, manifest):
    """Reuse verified raw records unchanged; record their source provenance."""
    if "source" not in manifest:
        return 0
    source = Path(manifest["source"])
    count = 0
    for task in manifest["tasks"]:
        excluded = excluded_seeds(manifest, task["task_id"])
        for path in sorted((source/task["task_id"]).glob("seed_*/pair.json")):
            old = read(path)
            seed = old["seed"]
            if seed in excluded:
                continue
            expected = make_config(task, seed, source, manifest["backend_code_sha256"], manifest["environment_randomization"])
            if old["config_sha256"] != expected["config_sha256"] or read(path.parent/"base_config.json") != expected:
                raise ValueError("Source pair configuration differs")
            for raw, sha in zip(old["raw_trial_paths"],old["raw_trial_sha256"]):
                if hashlib.sha256(Path(raw).read_bytes()).hexdigest() != sha:
                    raise ValueError("Source raw trial changed")
            config = make_config(task, seed, output, manifest["backend_code_sha256"], manifest["environment_randomization"])
            root = Path(config["root"])
            row = dict(old, config_sha256=config["config_sha256"],
                source_pair_path=str(path.resolve()), source_pair_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                source_config_sha256=old["config_sha256"])
            immutable(root/"base_config.json", config)
            immutable(root/"pair.json", row)
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--tasks", nargs="+", choices=tuple(TASKS), default=list(TASKS))
    parser.add_argument("--target", type=int, default=25)
    parser.add_argument("--max-seeds", type=int, default=5000,
                        help="Safety cap per task; an exhausted task is not treated as target reached")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--environment-randomization", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exclude", action="append", default=[], metavar="TASK_ID:SEED")
    parser.add_argument("--source", type=Path, help="Import completed pairs only after backend/config/hash equality checks")
    args = parser.parse_args()
    if args.target < 2 or args.max_seeds < args.target or args.workers < 1 or len(set(args.tasks)) != len(args.tasks):
        parser.error("Unique tasks, target>=2, max-seeds>=target and positive workers required")
    os.environ.update(_THREAD_ENV)
    started = time.monotonic()
    try:
        exclusions = [dict(task_id=text.rsplit(":",1)[0], seed=int(text.rsplit(":",1)[1]),
                           reason="user-directed exclusion of repeated runtime exception") for text in args.exclude]
    except (ValueError,IndexError):
        parser.error("Exclusion must be TASK_ID:nonnegative_seed")
    manifest = prepare(args.output, args.tasks, args.target, args.max_seeds, args.environment_randomization,
                       exclusions, args.source)
    if args.prepare_only:
        return
    imported = import_source_pairs(args.output, manifest)
    print(f"Verified imported pairs: {imported}; explicit exclusions: {len(exclusions)}", flush=True)
    rows = {t["task_id"]:[] for t in manifest["tasks"]}
    for task in manifest["tasks"]:
        task_id = task["task_id"]
        for seed in range(args.max_seeds):
            if seed in excluded_seeds(manifest, task_id):
                continue
            path = args.output/task_id/f"seed_{seed:05d}"/"pair.json"
            if not path.exists():
                break
            row = read(path)
            config = make_config(task, seed, args.output, manifest["backend_code_sha256"], args.environment_randomization)
            if row["config_sha256"] != config["config_sha256"] or row["seed"] != seed or row["task_id"] != task_id:
                raise ValueError("Incompatible cached seed pair")
            for raw, expected in zip(row["raw_trial_paths"], row["raw_trial_sha256"]):
                if hashlib.sha256(Path(raw).read_bytes()).hexdigest() != expected:
                    raise ValueError("Changed cached raw trial")
            rows[task_id].append(row)
            if sum(r["selected"] for r in rows[task_id]) == args.target:
                break
    new_calls = 0
    summarize(args.output, manifest, rows, new_calls, started)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {}
        def submit(task):
            task_id = task["task_id"]
            seed = next_seed(rows[task_id], excluded_seeds(manifest,task_id), args.max_seeds)
            if seed < args.max_seeds and sum(r["selected"] for r in rows[task_id]) < args.target:
                f = pool.submit(run_pair, task, seed, str(args.output.resolve()), manifest["backend_code_sha256"], args.environment_randomization)
                pending[f] = task
        for task in manifest["tasks"]:
            submit(task)
        while pending:
            ready, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for f in ready:
                task = pending.pop(f)
                result = f.result()
                row = result["row"]
                rows[task["task_id"]].append(row)
                new_calls += result["new_backend_calls"]
                payload = summarize(args.output, manifest, rows, new_calls, started)
                print(json.dumps(dict(task_id=row["task_id"], seed=row["seed"], category=row["category"],
                    task_selected=sum(r["selected"] for r in rows[row["task_id"]]),
                    total_tested=payload["tested_seeds"], total_selected=payload["selected_count"])), flush=True)
                submit(task)
    payload = summarize(args.output, manifest, rows, new_calls, started)
    write_json(args.output/"completion.json", dict(complete=payload["complete"],
        all_targets_reached=payload["all_targets_reached"], tested_seeds=payload["tested_seeds"],
        selected_count=payload["selected_count"], logical_backend_calls=payload["logical_backend_calls"]))


if __name__ == "__main__":
    main()
