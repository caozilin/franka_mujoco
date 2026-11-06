"""Live four-arm PRE CBO on frozen POST labels; optional audited shutdown.

Only experiment scheduling/ask-tell lives here. All trajectory evaluation uses
observe/probe_design -> run_trial -> the formal run_counterfactual_trial backend.
One worker owns one scene and its shared raw cache, avoiding cache write races.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import math
import os
from pathlib import Path
import subprocess
import time

from tasktol.data.annotation_io import write_json
from benchmark_difficult_post_cbo import query_counts
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import environment_manifest, pack, stable_seed, unpack
from benchmark_post_then_pre_clearance import best_observation, immutable_json, observe, probe_design
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import candidates, digest, read, sha
from benchmark_stage_tolerance_corners import stage_config
from benchmark_three_model_cbo import solver_outcome
from benchmark_three_model_uncensored import (
    FullTableSuccessSearch, FullTableThreeModelSearch, full_table_failure,
)
from prepare_spearmint_reference import DEFAULT_CACHE
from tasktol.tolerance.labeling import SEARCH_SOLUTION_LABEL_POLICY, label_from_observation

SOURCE = Path("analysis_results/tolerance_cohort_post_extra8_20261012/post_labels.json")
OUTPUT = Path("analysis_results/tolerance_cohort_pre_four_cbo_extra16_20261012")
ARMS = ("a", "b", "t0", "t1")
PROTOCOL = Path("experiment_records/2026-10-12_pre_four_cbo_extra16/protocol_zh.md")
SEARCH_FILES = ("benchmark_cohort_pre_cbo_ablation.py", "benchmark_difficult_post_cbo.py",
    "benchmark_post_then_pre_clearance.py", "benchmark_paper_cbo.py",
    "benchmark_paper_cbo_ablation.py", "benchmark_paper_cbo_clearance_only.py",
    "benchmark_three_model_cbo.py", "benchmark_three_model_uncensored.py",
    "benchmark_stage_joint_search.py", "benchmark_stage_tolerance_corners.py",
    "benchmark_stage_clearance_compare.py")
SELF_COLLISION_FIX_NOTE = Path("experiment_records/2026-10-12_pre_four_cbo_extra16/self_collision_resume_20261013.md")
LEGACY_SELF_COLLISION_CODE = {
    "benchmark_cohort_pre_cbo_ablation.py": "9be59eb3f528d92d2cfd4d97a05507529aee54658d3db6f7b3c8f79e2f0df4e0",
    "benchmark_three_model_cbo.py": "d6f3d794439dddfd085ba8136139ed35a51da550def817d1a12aa6f229bc7dc6",
}


def resume_self_collision_manifest(output, current):
    """Explicit, narrowly versioned extension; never rewrite the old manifest."""
    original = read(output/"manifest.json")
    if any(original["code_sha256"].get(p) != h for p, h in LEGACY_SELF_COLLISION_CODE.items()):
        raise ValueError("Not the supported pre-self-collision experiment version")
    expected = dict(current, code_sha256=dict(current["code_sha256"]))
    expected["code_sha256"].update(LEGACY_SELF_COLLISION_CODE)
    if expected != original:
        raise ValueError("Self-collision fix cannot change backend, inputs, budget or other code")
    path = output/"resume_self_collision_fix.json"
    identity = dict(original_manifest_sha256=sha(output/"manifest.json"),
        original_code_sha256=original["code_sha256"], runtime_code_sha256=current["code_sha256"],
        note_sha256=sha(SELF_COLLISION_FIX_NOTE),
        change="explicit incomplete robot_self_collision -> K=False; no prefix V/c",
        completed_results_policy="audit and reuse byte-for-byte; resume incomplete cases only")
    if path.exists():
        patch = read(path)
        if any(patch.get(k) != v for k, v in identity.items()):
            raise ValueError("Changed self-collision resume patch")
    else:
        preserved = {}
        for case in original["cases"]:
            root = Path(case["config"]["root"]).parent
            for checkpoint in (root/"pre"/"search").glob("*.json"):
                saved = read(checkpoint)
                if saved["config"]["code_sha256"] != original["code_sha256"]:
                    raise ValueError("Unexpected legacy checkpoint code")
                if any(o.get("reason") == "robot_self_collision" for o in saved["state"]["observations"]):
                    raise ValueError("Legacy checkpoint already labelled self-collision")
            if (root/"case_audit.json").exists():
                files = [root/"case_audit.json"]
                for arm in ARMS:
                    selection = root/f"selection_{arm}.json"
                    files.extend((selection, Path(read(selection)["search_path"])))
                preserved.update({str(p.relative_to(output)):sha(p) for p in files})
        patch = dict(identity, preserved_completed_files=preserved)
        immutable_json(path, patch)
    for relative, checksum in patch["preserved_completed_files"].items():
        if sha(output/relative) != checksum:
            raise ValueError("Changed previously completed search/result during resume")
    return dict(original, runtime_code_sha256=current["code_sha256"],
        resume_patch_path=str(path.resolve()), resume_patch_sha256=sha(path))


def patch_provenance(manifest):
    if "resume_patch_path" not in manifest:
        return {}
    if sha(manifest["resume_patch_path"]) != manifest["resume_patch_sha256"]:
        raise ValueError("Changed runtime patch provenance")
    return dict(resume_patch_path=manifest["resume_patch_path"],
        resume_patch_sha256=manifest["resume_patch_sha256"])


def prepare(source, output, additional_budget=16, *, resume_self_collision_fix=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    labels, post_manifest = read(source), read(source.parent/"manifest.json")
    if (not labels["complete"] or len(labels["cases"]) != 300
            or labels["source_manifest_sha256"] != sha(source.parent/"manifest.json")
            or code_fingerprint() != post_manifest["backend_code_sha256"]):
        raise ValueError("Require unchanged completed 300-case current POST labels")
    ids = [(r["task_id"], r["seed"]) for r in labels["cases"]]
    if len(set(ids)) != 300 or set(Counter(uid for uid, _ in ids).values()) != {30}:
        raise ValueError("Require ten tasks, 30 distinct seeds per task")
    query_counts(dict(initial_caps_deg=[[0]*6], grid_point_count=1), additional_budget)
    cases = []
    for label in labels["cases"]:
        if (label["status"] != "selected" or sha(label["raw_trial_path"]) != label["raw_trial_sha256"]
                or sha(label["source_pair_path"]) != label["source_pair_sha256"]):
            raise ValueError("Changed or infeasible source POST label")
        base = read(label["post_config_path"])
        identity = base.pop("config_sha256")
        if (digest(base) != identity or base["execution_mode"] != "kinematic"
                or base["case"]["robot"] != "panda" or base["clearance_m"] != .005
                or base["environment_seed"] != label["seed"]
                or base["environment_randomization_probability"] != 1
                or not base["kinematic_continue_after_table_contact"]):
            raise ValueError("Source configuration changed")
        config = stage_config(base, "pregrasp", output/"cases"/label["case"]/"pre",
            fixed_post=label.get("search_post_caps_deg", label["post_caps_deg"]))
        config["config_sha256"] = digest(config)
        immutable_json(Path(config["root"])/"base_config.json", config)
        cases.append(dict(case=label["case"], task_id=label["task_id"], seed=label["seed"],
            group=label["group"], config=config, source_label=label))
    manifest = dict(source_post_labels=str(source), source_post_labels_sha256=sha(source),
        source_post_manifest_sha256=sha(source.parent/"manifest.json"), cases=cases,
        backend_code_sha256=code_fingerprint(), code_sha256={p:sha(p) for p in SEARCH_FILES},
        protocol_sha256=sha(PROTOCOL), environment=environment_manifest(DEFAULT_CACHE),
        settings=dict(additional_budget=additional_budget, master_seed=20261012,
            burnin=100, mcmc_iters=10, cache=str(DEFAULT_CACHE.resolve())),
        arms=dict(a="aggregate qualification; qualified velocities only",
            b="aggregate qualification; also complete table-only failure velocities",
            t0="kinematic solvability + continuous clearance; qualified velocities only",
            t1="kinematic solvability + continuous clearance; also complete table-only failure velocities"),
        repeats=1, scope="PRE only; freeze each source selected POST",
        execution_mode="kinematic", clearance_m=.005, domain_randomization=True,
        stop_policy="initial corners plus additional budget; stop only on grid exhaustion",
        cache_policy="shared per-scene raw results; every ask counts, including cache hits",
        observation_policy="full table violations including penetration; never partial velocity",
        initial_and_model_rng_paired=True, workers_default=10)
    if resume_self_collision_fix:
        return resume_self_collision_manifest(output, manifest)
    immutable_json(output/"manifest.json", manifest)
    return manifest


def timed_observation(config, caps, expected_randomization):
    """Read only this requested point; prior cache contents are not model data."""
    started = time.monotonic()
    row = observe(config, caps)
    raw = read(row["raw_trial_path"])
    elapsed = time.monotonic()-started
    payload = raw["rollout"]
    if (payload["execution_mode"] != "kinematic" or payload["physics_steps"] != 0
            or payload["counterfactual_result"]["domain_randomization"] != expected_randomization):
        raise ValueError("Different backend, initialization or nominal branch")
    row = solver_outcome(row, raw)
    if row["solver_pass"] is None:
        raise ValueError("A table-truncated trajectory is not an uncensored observation")
    timing_path = Path(config["root"])/"trial_timings.json"
    timing = read(timing_path) if timing_path.exists() else {}
    key = row["point_key"]
    hit = key in timing
    if hit:
        if timing[key]["raw_trial_sha256"] != row["raw_trial_sha256"]:
            raise ValueError("Changed timed raw trial")
    else:
        timing[key] = dict(raw_trial_sha256=row["raw_trial_sha256"],
            first_feedback_seconds=elapsed)
        write_json(timing_path, timing)
    return row, hit, elapsed, timing[key]["first_feedback_seconds"]


def run_arm(case, design, manifest, arm):
    config, settings = case["config"], manifest["settings"]
    root = Path(config["root"])
    counts = query_counts(design, settings["additional_budget"])
    seed = stable_seed(settings["master_seed"], config["case_id"], "pregrasp", 0)
    frozen = dict(stage_config_sha256=config["config_sha256"], design_sha256=digest(design),
        arm=arm, repeat=0, search_seed=seed, settings=settings,
        code_sha256=manifest["code_sha256"], input_sha256=manifest["source_post_labels_sha256"])
    target = root/"search"/f"{arm}_000.json"
    state, compute, timings = None, 0., []
    if target.exists():
        saved = read(target)
        if saved["config_sha256"] != digest(frozen):
            raise ValueError("Changed model/checkpoint conditions")
        state, compute, timings = unpack(saved["state"]), saved["compute_seconds"], saved["query_timings"]
        for row in state["observations"]:
            if sha(row["raw_trial_path"]) != row["raw_trial_sha256"]:
                raise ValueError("Changed previously queried raw trial")
    cls = FullTableThreeModelSearch if arm in ("t0", "t1") else FullTableSuccessSearch
    search = cls(candidates(design), seed, retain=arm in ("b", "t1"), reburn=False,
        initial_caps=design["initial_caps_deg"], state=state, cache=Path(settings["cache"]),
        objective_normalization="initial_feasible", burnin=settings["burnin"],
        mcmc_iters=settings["mcmc_iters"])
    randomized = read(case["source_label"]["raw_trial_path"])["rollout"]["counterfactual_result"]["domain_randomization"]
    domain = candidates(design)
    while len(search.state["observations"]) < counts["expected_queries"]:
        started = time.monotonic()
        index = search.ask()
        ask_seconds = time.monotonic()-started
        row, hit, feedback_seconds, first_feedback_seconds = timed_observation(config, domain[index], randomized)
        started = time.monotonic()
        search.tell_outcome(index, row)
        search.state["observations"][-1].update(row)
        tell_seconds = time.monotonic()-started
        compute += ask_seconds+feedback_seconds+tell_seconds
        timings.append(dict(query=len(search.state["observations"]), index=index,
            ask_seconds=ask_seconds, tell_seconds=tell_seconds, feedback_seconds=feedback_seconds,
            cache_hit=hit, shared_first_feedback_seconds=first_feedback_seconds))
        write_json(target, dict(config=frozen, config_sha256=digest(frozen), state=pack(search.state),
            compute_seconds=compute, query_timings=timings, **patch_provenance(manifest)))
    obs = search.state["observations"]
    if (len({o["index"] for o in obs}) != len(obs)
            or [o["pre_caps_deg"] for o in obs[:counts["initial_queries"]]] != design["initial_caps_deg"]):
        raise ValueError("Invalid initial order or repeated query")
    best = best_observation(obs)
    if best is None:
        raise ValueError("No qualified PRE: source PRE0 must reproduce its qualified POST label")
    initial_best = best_observation(obs[:counts["initial_queries"]])
    result = dict(case=case["case"], task_id=case["task_id"], seed=case["seed"], group=case["group"],
        arm=arm, status="selected", **counts, post_caps_deg=config["fixed_post_caps_deg"],
        pre_caps_deg=best["pre_caps_deg"], velocity_rad_s=best["velocity_rad_s"],
        raw_trial_path=best["raw_trial_path"], raw_trial_sha256=best["raw_trial_sha256"],
        selected_query=obs.index(best)+1, selected_from_initial=obs.index(best)<counts["initial_queries"],
        adaptive_queries=len(obs)-counts["initial_queries"], queries=len(obs),
        domain_size=design["grid_point_count"], domain_exhausted=len(obs)==design["grid_point_count"],
        initial_best_velocity_rad_s=initial_best["velocity_rad_s"] if initial_best else None,
        qualified_queries=sum(o["success"] for o in obs),
        observed_table_only_failure_speeds=sum(full_table_failure(o) for o in obs),
        used_table_only_failure_speeds=len({i for d in search.state["diagnostics"] for i in d["added_clearance_indices"]}),
        model_seconds=sum(t["ask_seconds"]+t["tell_seconds"] for t in timings),
        feedback_seconds=sum(t["feedback_seconds"] for t in timings),
        cache_hits=sum(t["cache_hit"] for t in timings),
        cache_accounting="logical budget unchanged; actual feedback time amortized across arms",
        search_path=str(target.resolve()), search_sha256=sha(target), **patch_provenance(manifest))
    result['tolerance_annotation'] = label_from_observation(best)
    write_json(root.parent/f"selection_{arm}.json", result)
    return result


def audit_case(case, design, manifest, results):
    states = []
    randomized = read(case["source_label"]["raw_trial_path"])["rollout"]["counterfactual_result"]["domain_randomization"]
    for result in results:
        saved = read(result["search_path"])
        if sha(result["search_path"]) != result["search_sha256"]:
            raise ValueError("Changed completed search")
        state = saved["state"]
        obs = state["observations"]
        if len(obs) != query_counts(design, manifest["settings"]["additional_budget"])["expected_queries"]:
            raise ValueError("Incomplete budget")
        if (not obs[0]["success"] or abs(obs[0]["velocity_rad_s"]-case["source_label"]["velocity_rad_s"]) > 1e-10):
            raise ValueError("PRE0 did not reproduce source POST")
        allowed = {o["index"] for o in obs if o["success"] or
            (result["arm"] in ("b", "t1") and full_table_failure(o))}
        seen = []
        for o in obs:
            if sha(o["raw_trial_path"]) != o["raw_trial_sha256"]:
                raise ValueError("Changed queried trajectory")
            raw = read(o["raw_trial_path"])
            if raw["rollout"]["counterfactual_result"]["domain_randomization"] != randomized:
                raise ValueError("Changed scene/nominal branch")
            if (o["post_caps_deg"] != case["config"]["fixed_post_caps_deg"]
                    or raw["pre_caps_deg"] != o["pre_caps_deg"]
                    or raw["success"] != o["success"] or raw["velocity_rad_s"] != o["velocity_rad_s"]):
                raise ValueError("Raw outcome/bounds disagree")
            if o["success"] and (not o["trajectory_complete"] or o["minimum_clearance_m"] < .005):
                raise ValueError("Unsafe selected data")
            if any(not 0<=v<=mx<=30 or abs(v/5-round(v/5))>1e-10 for v,mx in
                   zip(o["pre_caps_deg"], design["aligned_maximum_deg"])):
                raise ValueError("Wrong PRE grid coordinate")
            seen.append(o["index"])
        for diagnostic in state["diagnostics"]:
            prefix = set(seen[:diagnostic["after_queries"]])
            if not set(diagnostic["objective_indices"]).issubset(prefix & allowed):
                raise ValueError("Future/invalid velocity leaked into GP")
            if result["arm"] in ("t0", "t1"):
                completed = {o["index"] for o in obs[:diagnostic["after_queries"]] if o["trajectory_complete"]}
                if set(diagnostic["clearance_indices"]) != completed:
                    raise ValueError("Partial or future distance leaked into GP")
        states.append(state)
    if any(s["objective_normalization"] != states[0]["objective_normalization"] for s in states[1:]):
        raise ValueError("Unpaired objective normalization")
    if states[2]["clearance_normalization"] != states[3]["clearance_normalization"]:
        raise ValueError("Unpaired distance normalization")
    return dict(complete=True, case=case["case"], runs=len(results),
        logical_queries=sum(r["queries"] for r in results), checks="raw hashes, PRE0 reproduction, common initials/normalization, no future/partial data")


def run_case(job):
    case, manifest = job
    if (code_fingerprint() != manifest["backend_code_sha256"]
            or any(sha(p) != h for p,h in manifest.get("runtime_code_sha256", manifest["code_sha256"]).items())):
        raise ValueError("Frozen execution/search code changed")
    patch_provenance(manifest)
    root = Path(case["config"]["root"])
    if (root.parent/"case_audit.json").exists():
        # Recheck old data without rewriting selections, timing or checkpoints.
        results = [read(root.parent/f"selection_{arm}.json") for arm in ARMS]
        audit = audit_case(case, read(root/"initial_design.json"), manifest, results)
        if audit != read(root.parent/"case_audit.json"):
            raise ValueError("Changed completed case audit")
        return audit
    design = probe_design(case["config"])
    if design["baseline_stage_samples"] == 0 and any(case["config"]["stage_mask"]):
        raise ValueError("No observed PRE stage; refusing to infer a zero search domain")
    results = [run_arm(case, design, manifest, arm) for arm in ARMS]
    audit = audit_case(case, design, manifest, results)
    write_json(root.parent/"case_audit.json", audit)
    error = root.parent/"runtime_error.json"
    if error.exists():
        write_json(root.parent/"runtime_error_resolution.json",dict(resolved=True,
            original_error=read(error), original_error_sha256=sha(error),
            **patch_provenance(manifest)))
    return audit


def summarize(output, manifest, errors=()):
    provenance = patch_provenance(manifest)
    results, audits = [], []
    for case in manifest["cases"]:
        root = Path(case["config"]["root"]).parent
        for arm in ARMS:
            path = root/f"selection_{arm}.json"
            if path.exists(): results.append(read(path))
        if (root/"case_audit.json").exists(): audits.append(read(root/"case_audit.json"))
    summaries = {}
    for arm in ARMS:
        rr = [r for r in results if r["arm"] == arm]
        summaries[arm] = dict(completed=len(rr), selected=sum(r["status"] == "selected" for r in rr),
            queries=sum(r["queries"] for r in rr), initial_queries=sum(r["initial_queries"] for r in rr),
            adaptive_queries=sum(r["adaptive_queries"] for r in rr),
            initial_best=sum(r["selected_from_initial"] for r in rr),
            observed_table_only_failure_speeds=sum(r["observed_table_only_failure_speeds"] for r in rr),
            used_table_only_failure_speeds=sum(r["used_table_only_failure_speeds"] for r in rr),
            model_seconds=sum(r["model_seconds"] for r in rr))
    result = dict(complete=len(audits)==300 and len(results)==1200 and not errors,
        completed_cases=len(audits), total_cases=300, completed_runs=len(results), total_runs=1200,
        errors=list(errors), arms=summaries, results=results, **provenance)
    write_json(output/"summary.json", result)
    if result["complete"]:
        if provenance:
            patch = read(manifest["resume_patch_path"])
            if any(sha(output/p) != h for p,h in patch["preserved_completed_files"].items()):
                raise ValueError("Changed previously completed search/result during resume")
        # Independently verify the per-case audits correspond to the same input.
        if any(not a["complete"] or a["runs"] != 4 for a in audits):
            raise ValueError("Incomplete audit")
        labels = []
        for row in results:
            annotation = label_from_observation(row)
            labels.append(dict(row, **annotation))
        write_json(output/"pre_labels.json",dict(complete=True, fixed_post_source=manifest["source_post_labels"],
            label_policy=SEARCH_SOLUTION_LABEL_POLICY,
            source_manifest_sha256=sha(output/"manifest.json"), cases=labels, **provenance))
        write_json(output/"audit.json",dict(complete=True,cases=300,runs=1200,
            summary_sha256=sha(output/"summary.json"), labels_sha256=sha(output/"pre_labels.json"),
            manifest_sha256=sha(output/"manifest.json"), case_audits=audits, **provenance))
    return result


def request_shutdown(output):
    """One-shot, explicit flag only, and never before complete audited results."""
    output = Path(output)
    if (output/"NO_SHUTDOWN").exists():
        write_json(output/"shutdown.json",dict(status="cancelled",reason="NO_SHUTDOWN marker"))
        return
    status = output/"shutdown.json"
    if status.exists() and read(status).get("status") == "scheduled":
        return  # A subsequent inspection/resume must not power off again.
    completed, audit = read(output/"completion.json"), read(output/"audit.json")
    if "resume_patch_path" in audit:
        if (sha(audit["resume_patch_path"]) != audit["resume_patch_sha256"]
                or completed.get("resume_patch_sha256") != audit["resume_patch_sha256"]):
            raise ValueError("Shutdown blocked: changed resume patch")
    if (not completed["complete"] or completed["cases"] != 300 or completed["runs"] != 1200
            or not audit["complete"] or audit["cases"] != 300 or audit["runs"] != 1200
            or audit["summary_sha256"] != sha(output/"summary.json")
            or audit["labels_sha256"] != sha(output/"pre_labels.json")
            or audit["manifest_sha256"] != sha(output/"manifest.json")
            or completed["audit_sha256"] != sha(output/"audit.json")):
        raise ValueError("Shutdown blocked: completion/audit/hash gate failed")
    command = ["/usr/sbin/shutdown", "-h", "+1"]
    write_json(status,dict(status="requesting",command=command,completion_sha256=sha(output/"completion.json")))
    os.sync()
    response = subprocess.run(command,capture_output=True,text=True,check=False)
    write_json(status,dict(status="scheduled" if response.returncode==0 else "failed",
        command=command,returncode=response.returncode,stdout=response.stdout,stderr=response.stderr,
        completion_sha256=sha(output/"completion.json")))
    os.sync()
    if response.returncode:
        raise RuntimeError(f"Results complete, but shutdown scheduling failed: {response.stderr}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--workers",type=int,default=10)
    parser.add_argument("--additional-budget",type=int,default=16)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--resume-self-collision-fix",action="store_true",
        help="Explicitly resume the original batch with the audited self-collision-only fix")
    parser.add_argument("--shutdown-on-success",action="store_true")
    args = parser.parse_args(argv)
    if args.workers<1 or args.additional_budget<0: parser.error("Invalid workers/budget")
    os.environ.update(_THREAD_ENV)
    output = args.output.resolve()
    manifest = prepare(args.source,output,args.additional_budget,
        resume_self_collision_fix=args.resume_self_collision_fix)
    if args.prepare_only: return
    started, errors = time.monotonic(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(run_case,(case,manifest)):case for case in manifest["cases"]}
        while pending:
            done,_ = wait(pending,timeout=30,return_when=FIRST_COMPLETED)
            for future in done:
                case = pending.pop(future)
                try: future.result()
                except Exception as error:
                    record = dict(case=case["case"],error=f"{type(error).__name__}: {error}")
                    errors.append(record)
                    write_json(Path(case["config"]["root"]).parent/"runtime_error.json",record)
            result = summarize(output,manifest,errors)
            write_json(output/"progress.json",dict(completed_cases=result["completed_cases"],
                completed_runs=result["completed_runs"],total_cases=300,total_runs=1200,
                arms=result["arms"],errors=errors,elapsed_seconds=time.monotonic()-started))
            print(dict(completed_cases=result["completed_cases"],completed_runs=result["completed_runs"],
                errors=errors,elapsed_seconds=time.monotonic()-started),flush=True)
    result = summarize(output,manifest,errors)
    if not result["complete"]:
        raise RuntimeError("Incomplete experiment; checkpoints saved; NO shutdown")
    write_json(output/"completion.json",dict(complete=True,cases=300,runs=1200,
        elapsed_seconds=time.monotonic()-started,physics_steps=0,
        audit_sha256=sha(output/"audit.json"),source_post_labels_sha256=manifest["source_post_labels_sha256"],
        **patch_provenance(manifest)))
    if args.shutdown_on_success: request_shutdown(output)


if __name__ == "__main__":
    main()
