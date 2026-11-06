"""Finite-grid replay of author Spearmint constrained EI and paired uniform search.

Gelbart, Snoek & Adams, UAI 2014, equations 7 and 9. GP inference,
classification, MCMC and EI come directly from a pinned author implementation.
The author implementation includes ICML 2014 Beta input warping. Only candidate
enumeration, observation IO and reproducible execution are implemented here.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.metadata
from itertools import product
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from tasktol.data.annotation_io import write_json
from prepare_spearmint_reference import COMMIT, DEFAULT_CACHE

DEFAULT_OUTPUT = Path("analysis_results/paper_cbo_20261008")
DEFAULT_DATA = Path("analysis_results/seed_pre_grid_prior_5deg_20261007")
OBJECTIVE_NORMALIZATIONS = ("initial_feasible", "fixed", "legacy_dynamic")


def normalization_kwargs(settings):
    """Missing policy identifies a historical experiment, not a new default."""
    return dict(objective_normalization=settings.get("objective_normalization", "legacy_dynamic"),
                objective_offset_rad_s=settings.get("objective_offset_rad_s"),
                objective_scale_rad_s=settings.get("objective_scale_rad_s"))


def stable_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).digest()[:4], "big")


def pack(value):
    if isinstance(value, np.ndarray):
        return {"__ndarray__": value.tolist(), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return {"__tuple__": [pack(v) for v in value]}
    if isinstance(value, list):
        return [pack(v) for v in value]
    if isinstance(value, dict):
        return {k: pack(v) for k, v in value.items()}
    return value


def unpack(value):
    if isinstance(value, dict):
        if "__ndarray__" in value:
            return np.array(value["__ndarray__"], dtype=value["dtype"])
        if "__tuple__" in value:
            return tuple(unpack(v) for v in value["__tuple__"])
        return {k: unpack(v) for k, v in value.items()}
    if isinstance(value, list):
        return [unpack(v) for v in value]
    return value


def load_author(cache: Path):
    path = str((cache / "python3").resolve())
    if not (Path(path) / "spearmint/models/gp.py").exists():
        raise RuntimeError("Run prepare_spearmint_reference.py first (research extra required)")
    if path not in sys.path:
        sys.path.insert(0, path)
    from spearmint.models.gp import GP
    from spearmint.models.gp_classifier import GPClassifier
    from spearmint.models.abstract_model import function_over_hypers
    from spearmint.choosers.acquisition_functions import compute_ei
    return GP, GPClassifier, function_over_hypers, compute_ei


class SpearmintGridSearch:
    """Ask/tell has access to domain geometry and observed outcomes only.

    Candidate order is numeric lexicographic in six signed PRE coordinates.
    Global RNG use inside the author's code is isolated and checkpointed.
    Equal scores choose the first unqueried lexicographic candidate.
    """

    def __init__(self, caps, seed, *, method="cbo", cache=DEFAULT_CACHE,
                 initial_points=4, burnin=100, mcmc_iters=10, state=None,
                 objective_normalization="legacy_dynamic", objective_offset_rad_s=None,
                 objective_scale_rad_s=None, initial_caps=None):
        self.caps = np.asarray(caps, dtype=float)
        if self.caps.ndim != 2 or not len(self.caps) or len(np.unique(self.caps, axis=0)) != len(self.caps):
            raise ValueError("Nonempty unique candidate matrix required")
        if list(map(tuple, self.caps)) != sorted(map(tuple, self.caps)):
            raise ValueError("Candidates must have canonical numeric ordering")
        if method not in ("cbo", "uniform") or min(initial_points, mcmc_iters) < 1 or burnin < 0:
            raise ValueError("Invalid search configuration")
        span = np.ptp(self.caps, axis=0)
        active = span > 0
        self.x = (self.caps[:, active] - self.caps[:, active].min(axis=0)) / span[active]
        self.method, self.cache = method, Path(cache)
        self.options = {"burnin": burnin, "mcmc_iters": mcmc_iters}
        self.initial_points = min(initial_points, len(caps))
        self.order = np.random.RandomState(stable_seed(seed, "initial_uniform")).permutation(len(caps)).tolist()
        if initial_caps is not None:
            chosen = tuple(tuple(float(v) for v in point) for point in initial_caps)
            lookup = {tuple(point): i for i, point in enumerate(self.caps)}
            if not chosen or len(set(chosen)) != len(chosen) or any(point not in lookup for point in chosen):
                raise ValueError("Initial caps must be nonempty, distinct grid candidates")
            indices = [lookup[point] for point in chosen]
            self.initial_points = len(indices)
            self.order = indices + [i for i in self.order if i not in indices]
        self.state = state if state is not None else {
            "observations": [], "rng": np.random.RandomState(stable_seed(seed, "author_mcmc")).get_state(),
            "objective_hypers": None, "constraint_hypers": None}
        self.pending = None
        self._initialize_objective_normalization(objective_normalization,
                                                objective_offset_rad_s, objective_scale_rad_s)
        if initial_caps is not None:
            record = {"caps": [list(point) for point in chosen], "indices": indices}
            saved = self.state.get("initial_design")
            if saved is not None and saved != record:
                raise ValueError("Changed checkpoint initial design")
            if saved is None and self.state["observations"]:
                raise ValueError("Cannot migrate an existing random-initial checkpoint")
            self.state["initial_design"] = record
        elif "initial_design" in self.state:
            raise ValueError("Checkpoint requires its explicit initial design")

    def _initialize_objective_normalization(self, policy, offset, scale):
        if policy not in OBJECTIVE_NORMALIZATIONS:
            raise ValueError("Unknown objective normalization policy")
        if policy == "fixed":
            if offset is None or scale is None or not np.isfinite(offset) or not np.isfinite(scale) or scale <= 0:
                raise ValueError("Fixed normalization needs finite offset and positive scale in rad/s")
            offset, scale = float(offset), float(scale)
        elif offset is not None or scale is not None:
            raise ValueError("Explicit objective offset/scale require the fixed policy")
        self.objective_normalization = policy
        saved = self.state.get("objective_normalization")
        if policy == "legacy_dynamic":
            if saved is not None:
                raise ValueError("Cannot resume fixed normalization with legacy_dynamic")
            return  # Preserve historical M0 state and sampling sequence exactly.
        configuration = dict(policy=policy, initial_points=self.initial_points,
                             configured_offset_rad_s=offset, configured_scale_rad_s=scale)
        if saved is None:
            if self.state["observations"] or self.state["objective_hypers"] is not None:
                raise ValueError("Legacy checkpoint has no fixed normalization; start a new experiment")
            saved = dict(configuration, offset_rad_s=offset, scale_rad_s=scale)
            self.state["objective_normalization"] = saved
        elif any(saved.get(k) != v for k,v in configuration.items()):
            raise ValueError("Changed objective normalization checkpoint configuration")
        if policy == "fixed":
            if saved["offset_rad_s"] != offset or saved["scale_rad_s"] != scale:
                raise ValueError("Changed fixed objective normalization")
        else:
            self._freeze_objective_normalization()

    def _freeze_objective_normalization(self):
        if self.objective_normalization != "initial_feasible":
            return
        saved = self.state["objective_normalization"]
        obs = self.state["observations"]
        if len(obs) < self.initial_points:
            if saved["offset_rad_s"] is not None or saved["scale_rad_s"] is not None:
                raise ValueError("Initial normalization frozen before initial design completed")
            return
        initial = obs[:self.initial_points]
        feasible = [o for o in initial if o["success"]]
        values = np.array([o["velocity_rad_s"] for o in feasible])
        offset = float(values.mean()) if feasible else 0.0
        std = float(values.std()) if feasible else 0.0
        scale = std if std > 1e-12 else 1.0
        if not np.isfinite(offset) or not np.isfinite(scale):
            raise ValueError("Nonfinite initial objective normalization")
        anchor = dict(offset_rad_s=offset, scale_rad_s=scale,
                      anchor_indices=[o["index"] for o in initial],
                      feasible_anchor_indices=[o["index"] for o in feasible],
                      scale_source="initial_population_std" if std > 1e-12 else "fixed_1_rad_s_fallback")
        if saved["offset_rad_s"] is None and saved["scale_rad_s"] is None:
            saved.update(anchor)
        elif any(saved.get(k) != v for k,v in anchor.items()):
            raise ValueError("Changed frozen objective normalization anchor")

    def objective_standardization(self, values):
        """One affine transform for training, incumbent, EI and predictions.

        initial_feasible uses ONLY common successful initial observations and
        stays fixed for the whole search. Failed objective data never set it.
        """
        if self.objective_normalization == "legacy_dynamic":
            mean, std = float(np.mean(values)), float(np.std(values))
            return mean, std if std > 1e-12 else 1.0
        self._freeze_objective_normalization()
        saved = self.state["objective_normalization"]
        if saved["offset_rad_s"] is None or saved["scale_rad_s"] is None:
            raise RuntimeError("Objective normalization requires the completed initial design")
        return saved["offset_rad_s"], saved["scale_rad_s"]

    def ask(self):
        if self.pending is not None:
            raise RuntimeError("tell() is required before the next ask()")
        obs = self.state["observations"]
        seen = {o["index"] for o in obs}
        candidates = [i for i in range(len(self.caps)) if i not in seen]
        if not candidates:
            raise StopIteration("Finite grid exhausted")
        details = {"acquisition": None, "probability_feasible": None}
        if self.method == "uniform" or len(obs) < self.initial_points:
            index = next(i for i in self.order if i not in seen)
        elif len(candidates) == 1:
            index = candidates[0]
        else:
            outer_rng = np.random.get_state()
            np.random.set_state(self.state["rng"])
            try:
                scores, probabilities = self._acquisition(candidates)
                if not np.all(np.isfinite(scores)) or not np.all(np.isfinite(probabilities)):
                    raise FloatingPointError("Nonfinite acquisition; no silent fallback")
                k = int(np.argmax(scores))
                index = candidates[k]
                details = {"acquisition": float(scores[k]), "probability_feasible": float(probabilities[k])}
                self.state["rng"] = np.random.get_state()
            finally:
                np.random.set_state(outer_rng)
        self.pending = (index, details)
        return index

    def _acquisition(self, candidates):
        GP, GPClassifier, average, compute_ei = load_author(self.cache)
        obs = self.state["observations"]
        indices = [o["index"] for o in obs]
        labels = np.array([float(o["success"]) for o in obs])
        constraint = GPClassifier(self.x.shape[1], likelihood="step", **self.options)
        self.state["constraint_hypers"] = constraint.fit(self.x[indices], labels,
                                                       hypers=self.state["constraint_hypers"])
        pred = self.x[candidates]
        probabilities = constraint.function_over_hypers(constraint.pi, pred, compute_grad=False)
        feasible = [o for o in obs if o["success"]]
        if not feasible:
            return probabilities, probabilities  # UAI 2014 equation 9
        values = np.array([o["velocity_rad_s"] for o in feasible])
        mean, scale = self.objective_standardization(values)
        values = (values - mean) / scale
        objective = GP(self.x.shape[1], likelihood="noiseless", **self.options)
        self.state["objective_hypers"] = objective.fit(
            self.x[[o["index"] for o in feasible]], values, hypers=self.state["objective_hypers"])
        # Identical hyperparameter-state averaging to the author's chooser.
        scores = average([objective, constraint], lambda: (
            compute_ei(objective, pred, compute_grad=False) * constraint.pi(pred, compute_grad=False)))
        return scores, probabilities  # UAI 2014 equation 7

    def tell(self, index, success, velocity):
        if self.pending is None or index != self.pending[0]:
            raise ValueError("Outcome does not match the pending query")
        if success and (velocity is None or not np.isfinite(velocity) or velocity < 0):
            raise ValueError("Successful outcomes need a finite nonnegative velocity")
        self.state["observations"].append({"index": index, "pre_caps_deg": self.caps[index].tolist(),
            "success": bool(success), "velocity_rad_s": float(velocity) if success else None,
            **self.pending[1]})
        self.pending = None
        self._freeze_objective_normalization()


def environment_manifest(cache):
    provenance = json.loads((cache / "provenance.json").read_text())
    if provenance["commit"] != COMMIT:
        raise ValueError("Unexpected author source")
    for rel, hashes in provenance["files"].items():
        if hashlib.sha256((cache / "python3" / rel).read_bytes()).hexdigest() != hashes["python3"]:
            raise ValueError(f"Modified author implementation: {rel}")
    return {"python": platform.python_version(), "platform": platform.platform(),
        "dependencies": {k: importlib.metadata.version(k) for k in ("numpy", "scipy", "fissix")},
        "lock_sha256": hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "author_provenance_sha256": hashlib.sha256((cache / "provenance.json").read_bytes()).hexdigest(),
        "author_commit": COMMIT, "threads_per_worker": 1}


def replay_one(job):
    path, output, cache, method, replicate, budget, settings = job
    path, output, cache = Path(path), Path(output), Path(cache)
    rows = json.loads(path.read_text())["points"]
    rows.sort(key=lambda r: tuple(r["pre_caps_deg"]))
    if any(r.get("runtime_error") for r in rows):
        raise ValueError(f"Incomplete/runtime-error oracle: {path}")
    grid_config = json.loads((path.parent / "grid_config.json").read_text())
    expected = set(product(*grid_config["levels_deg"]))
    if len(rows) != len(expected) or {tuple(r["pre_caps_deg"]) for r in rows} != expected:
        raise ValueError(f"Oracle does not cover its declared Cartesian grid: {path}")
    for row in rows:
        value = row["velocity_rad_s"]
        if row["success"] and (value is None or not np.isfinite(value) or value < 0):
            raise ValueError(f"Invalid successful objective: {path}")
        if not row["success"] and value is not None:
            raise ValueError(f"Failed point must not have an objective: {path}")
    case_id = f"{path.parent.parent.name}/{path.parent.name}"
    seed = stable_seed(settings["master_seed"], case_id, replicate)
    config = {"case": case_id, "replicate": replicate, "search_seed": seed, "method": method,
        "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), **settings}
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    checkpoint = output / case_id / f"{method}_{replicate:03d}.json"
    state, elapsed = None, 0.0
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved["config_sha256"] != fingerprint:
            raise ValueError(f"Changed replay config: {checkpoint}")
        state, elapsed = unpack(saved["state"]), saved["compute_seconds"]
    search = SpearmintGridSearch([r["pre_caps_deg"] for r in rows], seed, method=method, cache=cache,
        initial_points=settings["initial_points"], burnin=settings["burnin"],
        mcmc_iters=settings["mcmc_iters"], state=state, **normalization_kwargs(settings))
    while len(search.state["observations"]) < min(budget, len(rows)):
        start = time.monotonic()
        i = search.ask()
        search.tell(i, rows[i]["success"], rows[i]["velocity_rad_s"])
        elapsed += time.monotonic() - start
        write_json(checkpoint, {"config": config, "config_sha256": fingerprint,
            "compute_seconds": elapsed, "state": pack(search.state)})
    return {"case": case_id, "replicate": replicate, "method": method,
            "queries": len(search.state["observations"]), "compute_seconds": elapsed}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, nargs="+", default=[DEFAULT_DATA])
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--replicates", type=int, default=10)
    p.add_argument("--budget", type=int, default=32)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--master-seed", type=int, default=20261008)
    p.add_argument("--burnin", type=int, default=100)
    p.add_argument("--mcmc-iters", type=int, default=10)
    p.add_argument("--objective-normalization", choices=OBJECTIVE_NORMALIZATIONS, default="initial_feasible")
    p.add_argument("--objective-offset-rad-s", type=float)
    p.add_argument("--objective-scale-rad-s", type=float)
    p.add_argument("--limit-cases", type=int)
    args = p.parse_args()
    if min(args.replicates, args.budget, args.workers, args.mcmc_iters) <= 0 or args.burnin < 0:
        p.error("Positive counts and nonnegative burn-in required")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(key) != "1":
            p.error(f"Set {key}=1 before starting Python for reproducible linear algebra")
    files = sorted(path for root in args.data for path in root.glob("*/*/grid_points.json"))
    if args.limit_cases:
        files = files[:args.limit_cases]
    if not files:
        p.error("No completed grids found")
    settings = {"master_seed": args.master_seed, "burnin": args.burnin, "mcmc_iters": args.mcmc_iters,
        "objective_normalization": args.objective_normalization,
        "objective_offset_rad_s": args.objective_offset_rad_s, "objective_scale_rad_s": args.objective_scale_rad_s,
        "initial_points": 4, "environment": environment_manifest(args.cache),
        "constraint_likelihood": "step", "objective_likelihood": "noiseless",
        "input_warping": "author BetaWarp defaults", "tie_break": "first numeric lexicographic maximum"}
    manifest = {"settings": settings, "data": [str(f.resolve()) for f in files],
        "replicates": args.replicates, "budget": args.budget, "workers": args.workers}
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text())["settings"] != settings:
        raise ValueError("Existing experiment has different settings; choose a new output directory")
    write_json(manifest_path, manifest)
    jobs = [(str(f), str(args.output), str(args.cache), method, r, args.budget, settings)
            for r in range(args.replicates) for f in files for method in ("cbo", "uniform")]
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(replay_one, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            completed += 1
            print(json.dumps({"completed": completed, "total": len(jobs), **result}), flush=True)
    write_json(args.output / "completion.json", {"complete": True, "runs": completed, "cases": len(files),
        "replicates": args.replicates, "budget": args.budget})


if __name__ == "__main__":
    main()
