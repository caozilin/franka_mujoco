"""Paired incremental observation ablations of the pinned UAI-2014 CBO.

This is an ask/tell experiment adapter, not another simulation backend.
The original M0 implementation and all pinned author sources remain unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from scipy.stats import norm

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import (
    DEFAULT_OUTPUT as BASELINE, SpearmintGridSearch, environment_manifest,
    load_author, normalization_kwargs, pack, stable_seed, unpack,
)
from prepare_spearmint_reference import DEFAULT_CACHE

DEFAULT_OUTPUT = Path("analysis_results/paper_cbo_ablation_fulltrace_20261008")
VARIANTS = ("m0", "m1", "m2", "m3")


def read_json(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def outcome_from_trial(row):
    """Preserve observed values; distinguish missing constraints from false ones."""
    if row.get("runtime_error") or not row.get("rollout"):
        raise ValueError("Runtime-error/absent rollout cannot be an oracle observation")
    payload = row["rollout"]
    coverage = payload["trajectory_metric_domains"]["optimized_10hz"]["samples"]
    inferred = payload["optimizer_rejected_frames"] == 0 and payload["frames"] > 0 and coverage == payload["frames"]
    finished = payload.get("executor_finished")
    complete = inferred and (finished is None or bool(finished))
    raw = payload["standard_metrics"]["velocity_rad_s"] if complete else None
    if complete and (raw is None or not np.isfinite(raw) or raw < 0):
        raise ValueError("Complete trajectories must have valid common-definition velocity")
    success = bool(row["success"])
    clearance, other = None, None
    if row.get("constraint_only_clearance_recording") and complete:
        clearance = bool(row["annotation_clearance_pass"])
        other = bool(payload["task_success"])
        if success != (clearance and other):
            raise ValueError("Constraint-only acceptance does not match complete R/C/O")
    elif success:
        if not complete:
            raise ValueError("Successful trajectory is incomplete")
        clearance, other = True, True
    elif complete:
        collision = payload.get("task_evaluation", {}).get("collision") or {}
        if row["reason"] == "robot_table_collision":
            distance = collision.get("clearance_m")
            if distance is None or not np.isfinite(distance) or distance >= 0.005:
                raise ValueError("Table failure lacks a valid below-threshold observation")
            clearance = False
        elif row["reason"] == "placement_failed":
            clearance, other = True, False
        elif row["reason"] == "robot_self_collision":
            # The latched self-contact may mask later table checks. C is unknown.
            other = False
        else:
            raise ValueError(f"Unclassified complete failure: {row['reason']}")
    record = payload.get("robot_table_clearance")
    minimum = None
    if complete and record is not None:
        minimum = record["distribution"]["minimum_m"]
        if minimum is None or not np.isfinite(minimum):
            raise ValueError("Missing/nonfinite full-trajectory clearance")
        if clearance is not None and clearance != (minimum >= 0.005):
            raise ValueError("Continuous clearance disagrees with observed binary constraint")
    return {
        "trajectory_complete": bool(complete),
        "completion_provenance": "explicit_executor_state" if finished is not None else
            "inferred_from_nonempty_zero_rejection_full_optimized_metric_coverage",
        "observed_velocity_rad_s": float(raw) if raw is not None else None,
        "clearance_pass": clearance, "other_pass": other,
        "minimum_clearance_m": float(minimum) if minimum is not None else None,
    }


def validate_outcome(success, outcome, *, continuous=False):
    complete = outcome["trajectory_complete"]
    velocity = outcome["observed_velocity_rad_s"]
    if complete != (velocity is not None):
        raise ValueError("Partial trajectories cannot supply objective observations")
    if velocity is not None and (not np.isfinite(velocity) or velocity < 0):
        raise ValueError("Invalid observed velocity")
    if not complete and any(outcome[k] is not None for k in ("clearance_pass", "other_pass", "minimum_clearance_m")):
        raise ValueError("Incomplete trajectories have missing conditional observations")
    if success and not (complete and outcome["clearance_pass"] is True and outcome["other_pass"] is True):
        raise ValueError("Successful outcomes must satisfy all constraints")
    if continuous and complete and (outcome["minimum_clearance_m"] is None or
                                    not np.isfinite(outcome["minimum_clearance_m"])):
        raise ValueError("M3 requires a full-trajectory continuous clearance observation")


def prepare_reference(output=DEFAULT_OUTPUT, baseline=BASELINE):
    """Export rich observations to a new directory without changing old data."""
    output, baseline = Path(output), Path(baseline)
    original = read_json(baseline / "manifest.json")
    files, counts, inputs = [], Counter(), {}
    for filename in original["data"]:
        source = Path(filename)
        config = read_json(source.parent / "grid_config.json")
        if config["clearance_m"] != 0.005:
            raise ValueError("Ablation domain requires the original 5mm annotation threshold")
        case = Path(source.parent.parent.name) / source.parent.name
        points = []
        inputs[str(source)] = sha(source)
        for point in read_json(source)["points"]:
            trial = source.parent / "trials" / f"{point['point_key']}.json"
            row = read_json(trial)
            if row["config_sha256"] != config["config_sha256"]:
                raise ValueError(f"Incompatible trial: {trial}")
            if any(row[k] != point[k] for k in ("success", "reason", "pre_caps_deg", "velocity_rad_s")):
                raise ValueError(f"Compact point differs from raw trial: {trial}")
            outcome = outcome_from_trial(row)
            validate_outcome(point["success"], outcome)
            points.append({**point, **outcome, "source_trial": str(trial.resolve()), "source_sha256": sha(trial)})
            counts["points"] += 1
            counts["successful"] += point["success"]
            counts["complete_objectives"] += outcome["trajectory_complete"]
            counts["missing_clearance_labels"] += outcome["clearance_pass"] is None
        target = output / "reference" / case / "grid_points.json"
        data = {"source_grid": str(source.resolve()), "source_grid_sha256": sha(source),
                "grid_config": config, "points": points}
        if target.exists() and read_json(target) != data:
            raise ValueError(f"Changed rich reference: {target}")
        write_json(target, data)
        files.append(str(target.resolve()))
    manifest = {"baseline": str(baseline.resolve()), "baseline_manifest_sha256": sha(baseline / "manifest.json"),
                "data": files, "input_hashes": inputs, "counts": dict(counts),
                "settings": original["settings"], "replicates": original["replicates"], "budget": original["budget"]}
    path = output / "reference_manifest.json"
    if path.exists() and read_json(path) != manifest:
        raise ValueError("Changed reference manifest")
    write_json(path, manifest)
    return manifest


def feasible_target_ei(model, pred, target, compute_ei):
    # The pinned author function ignores ei_target and reads model.values.min().
    # Only its EI view changes; prediction still uses the untouched trained GP.
    view = SimpleNamespace(values=np.array([target]), predict=model.predict)
    return compute_ei(view, pred, compute_grad=False)


class ObservationAblationSearch(SpearmintGridSearch):
    def __init__(self, caps, seed, *, variant, **kwargs):
        if variant not in VARIANTS[1:]:
            raise ValueError("M0 must use the unchanged baseline implementation")
        super().__init__(caps, seed, **kwargs)
        self.variant = variant
        self.state.setdefault("ablation_hypers", {})

    def tell_outcome(self, index, success, velocity, outcome):
        validate_outcome(success, outcome, continuous=self.variant == "m3")
        super().tell(index, success, velocity)
        self.state["observations"][-1].update(outcome)

    def _acquisition(self, candidates):
        GP, GPClassifier, average, compute_ei = load_author(self.cache)
        obs, pred = self.state["observations"], self.x[candidates]
        hypers, models, predictors = self.state["ablation_hypers"], [], []

        def classification(name, selected, field):
            if not selected:
                predictors.append(lambda: np.full(len(pred), 0.5))
                return
            model = GPClassifier(self.x.shape[1], likelihood="step", **self.options)
            hypers[name] = model.fit(self.x[[o["index"] for o in selected]],
                                    np.array([float(o[field]) for o in selected]), hypers=hypers.get(name))
            models.append(model)
            predictors.append(lambda m=model: m.pi(pred, compute_grad=False))

        if self.variant == "m1":
            classification("success", obs, "success")
        else:
            classification("complete", obs, "trajectory_complete")
            if self.variant == "m2":
                classification("clearance", [o for o in obs if o["clearance_pass"] is not None], "clearance_pass")
            else:
                selected = [o for o in obs if o["trajectory_complete"]]
                if selected:
                    values = np.array([o["minimum_clearance_m"] * 1000 for o in selected])
                    mean, scale = float(values.mean()), float(values.std())
                    scale = scale if scale > 1e-12 else 1.0
                    threshold = (5.0 - mean) / scale
                    model = GP(self.x.shape[1], likelihood="noiseless", **self.options)
                    hypers["clearance"] = model.fit(self.x[[o["index"] for o in selected]],
                                                    (values - mean) / scale, hypers=hypers.get("clearance"))
                    models.append(model)
                    def clearance_probability(m=model, t=threshold):
                        mu, var = m.predict(pred)
                        return norm.cdf((mu - t) / np.sqrt(np.maximum(var, 1e-18)))
                    predictors.append(clearance_probability)
                else:
                    predictors.append(lambda: np.full(len(pred), 0.5))
            classification("other", [o for o in obs if o["trajectory_complete"] and
                                      o["other_pass"] is not None], "other_pass")

        def joint_probability():
            return np.prod([p() for p in predictors], axis=0)

        probabilities = average(models, joint_probability)
        feasible = [o for o in obs if o["success"]]
        if not feasible:
            return probabilities, probabilities
        selected = [o for o in obs if o["trajectory_complete"]]
        values = np.array([o["observed_velocity_rad_s"] for o in selected])
        mean, scale = self.objective_standardization(values)
        target = (min(o["velocity_rad_s"] for o in feasible) - mean) / scale
        objective = GP(self.x.shape[1], likelihood="noiseless", **self.options)
        self.state["objective_hypers"] = objective.fit(self.x[[o["index"] for o in selected]],
            (values - mean) / scale, hypers=self.state["objective_hypers"])
        scores = average([objective, *models], lambda:
            feasible_target_ei(objective, pred, target, compute_ei) * joint_probability())
        return scores, probabilities


def replay_one(job):
    filename, output, variant, replicate, budget, settings = job
    path, output = Path(filename), Path(output)
    data = read_json(path)
    rows = sorted(data["points"], key=lambda r: tuple(r["pre_caps_deg"]))
    expected = set(product(*data["grid_config"]["levels_deg"]))
    if len(rows) != len(expected) or {tuple(r["pre_caps_deg"]) for r in rows} != expected:
        raise ValueError("Oracle is not the full declared Cartesian grid")
    case = f"{path.parent.parent.name}/{path.parent.name}"
    seed = stable_seed(settings["master_seed"], case, replicate)
    config = {"case": case, "variant": variant, "replicate": replicate,
              "data_sha256": sha(path), "settings": settings}
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    checkpoint = output / "search" / case / f"{variant}_{replicate:03d}.json"
    state, elapsed = None, 0.0
    if checkpoint.exists():
        record = read_json(checkpoint)
        if record["config_sha256"] != fingerprint:
            raise ValueError(f"Changed ablation config: {checkpoint}")
        state, elapsed = unpack(record["state"]), record["compute_seconds"]
    kwargs = dict(cache=Path(settings["cache"]), initial_points=4, burnin=settings["burnin"],
                  mcmc_iters=settings["mcmc_iters"], state=state, **normalization_kwargs(settings))
    caps = [r["pre_caps_deg"] for r in rows]
    search = SpearmintGridSearch(caps, seed, **kwargs) if variant == "m0" else \
        ObservationAblationSearch(caps, seed, variant=variant, **kwargs)
    while len(search.state["observations"]) < min(budget, len(rows)):
        start = time.monotonic()
        index = search.ask()
        row = rows[index]
        if variant == "m0":
            search.tell(index, row["success"], row["velocity_rad_s"])
        else:
            outcome = {k: row[k] for k in ("trajectory_complete", "completion_provenance",
                "observed_velocity_rad_s", "clearance_pass", "other_pass", "minimum_clearance_m")}
            search.tell_outcome(index, row["success"], row["velocity_rad_s"], outcome)
        elapsed += time.monotonic() - start
        write_json(checkpoint, {"config": config, "config_sha256": fingerprint,
                               "compute_seconds": elapsed, "state": pack(search.state)})
    return {"case": case, "variant": variant, "replicate": replicate,
            "queries": len(search.state["observations"]), "compute_seconds": elapsed}


def settings_for(manifest, cache=DEFAULT_CACHE):
    original = manifest["settings"]
    settings = {"master_seed": original["master_seed"], "burnin": original["burnin"],
            "mcmc_iters": original["mcmc_iters"], "initial_points": 4,
            "cache": str(Path(cache).resolve()), "author_environment": environment_manifest(cache),
            "ablation_code_sha256": sha(__file__)}
    # Existing manifests predate the fix and must keep their historical policy.
    if "objective_normalization" in original:
        settings.update({k:original.get(k) for k in (
            "objective_normalization", "objective_offset_rad_s", "objective_scale_rad_s")})
    return settings


def import_baseline(output):
    """Reuse the completed original M0; its pinned search implementation is unchanged."""
    output = Path(output)
    manifest = read_json(output / "reference_manifest.json")
    settings = settings_for(manifest)
    baseline = Path(manifest["baseline"])
    completion = read_json(baseline / "completion.json")
    if not completion["complete"] or completion["cases"] != len(manifest["data"]):
        raise ValueError("Original M0 is not a completed paired baseline")
    for filename in manifest["data"]:
        path = Path(filename)
        case = f"{path.parent.parent.name}/{path.parent.name}"
        rows = sorted(read_json(path)["points"], key=lambda r: tuple(r["pre_caps_deg"]))
        for replicate in range(10):
            source = baseline / case / f"cbo_{replicate:03d}.json"
            old = read_json(source)
            obs = unpack(old["state"])["observations"]
            if len(obs) != min(32,len(rows)):
                raise ValueError("Incomplete original baseline")
            for o in obs:
                if any(o[k] != rows[o["index"]][k] for k in ("success", "velocity_rad_s", "pre_caps_deg")):
                    raise ValueError("Original M0 outcomes disagree with fixed oracle")
            config = {"case": case, "variant": "m0", "replicate": replicate,
                      "data_sha256": sha(path), "settings": settings}
            fingerprint = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
            write_json(output / "search" / case / f"m0_{replicate:03d}.json", {
                "config": config, "config_sha256": fingerprint, "state": old["state"],
                "compute_seconds": old["compute_seconds"], "reused_baseline": str(source.resolve()),
                "reused_baseline_sha256": sha(source)})
    write_json(output / "manifest_m0.json", {"variant":"m0", "data":manifest["data"],
        "settings":settings, "replicates":10, "budget":32, "workers":10, "reused_original_baseline":True})
    write_json(output / "completion_m0.json", {"complete":True, "cases":len(manifest["data"]),
        "runs":len(manifest["data"])*10, "replicates":10, "budget":32, "reused_original_baseline":True})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--baseline", type=Path, default=BASELINE)
    p.add_argument("--variant", choices=VARIANTS)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--import-m0", action="store_true")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--replicates", type=int, default=10)
    p.add_argument("--budget", type=int, default=32)
    p.add_argument("--limit-cases", type=int)
    p.add_argument("--max-new-runs", type=int, help="Bound a resumable dispatch batch, not per-search queries")
    args = p.parse_args()
    if args.prepare:
        manifest = prepare_reference(args.output, args.baseline)
        print(json.dumps(manifest["counts"], ensure_ascii=False))
        return
    if args.import_m0:
        import_baseline(args.output)
        print(json.dumps({"imported_completed_original_m0": True}))
        return
    if not args.variant or min(args.workers, args.replicates, args.budget) <= 0:
        p.error("Select a variant and positive counts")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(key) != "1":
            p.error(f"Set {key}=1 before starting Python")
    manifest = read_json(args.output / "reference_manifest.json")
    files = manifest["data"]
    if args.variant != "m0":
        files = [str(args.output / "reference_clearance" / Path(f).parent.parent.name /
                     Path(f).parent.name / "grid_points.json") for f in files]
        if not all(Path(f).exists() for f in files):
            raise ValueError("M1-M3 require every paired reference to have completed full-trajectory collection")
    if args.limit_cases:
        files = files[:args.limit_cases]
    settings = settings_for(manifest)
    variant_manifest = {"variant": args.variant, "data": files, "settings": settings,
                        "replicates": args.replicates, "budget": args.budget, "workers": args.workers}
    target = args.output / f"manifest_{args.variant}.json"
    if target.exists() and read_json(target) != variant_manifest:
        raise ValueError("Changed experiment manifest; use a separate output")
    write_json(target, variant_manifest)
    all_jobs = [(f, str(args.output), args.variant, r, args.budget, settings)
                for r in range(args.replicates) for f in files]
    def done(job):
        f, _, v, r, budget, _ = job
        path = Path(f)
        case = f"{path.parent.parent.name}/{path.parent.name}"
        checkpoint = args.output / "search" / case / f"{v}_{r:03d}.json"
        return checkpoint.exists() and len(unpack(read_json(checkpoint)["state"])["observations"]) == \
            min(budget, len(read_json(f)["points"]))
    jobs = [j for j in all_jobs if not done(j)]
    if args.max_new_runs is not None:
        if args.max_new_runs < 1:
            p.error("Require positive batch size")
        jobs = jobs[:args.max_new_runs]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(replay_one, j) for j in jobs]
        for completed, future in enumerate(as_completed(futures), 1):
            result = future.result()
            progress = {"completed_this_batch": completed, "scheduled_this_batch": len(jobs), **result,
                        "stage_wall_seconds": time.monotonic() - start}
            write_json(args.output / f"progress_{args.variant}.json", progress)
            print(json.dumps(progress), flush=True)
    completed_total = sum(done(j) for j in all_jobs)
    print(json.dumps({"complete_runs":completed_total, "total_runs":len(all_jobs), "variant":args.variant}),flush=True)
    if completed_total == len(all_jobs):
        write_json(args.output / f"completion_{args.variant}.json", {"complete": True,
            "runs": len(all_jobs), "cases": len(files), "replicates": args.replicates,
            "budget": args.budget})


if __name__ == "__main__":
    main()
