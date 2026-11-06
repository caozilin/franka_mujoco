"""Repeat real-grid searches in fresh processes and across JSON checkpoints."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import replay_one, unpack


def digest(path):
    record = json.loads(path.read_text())
    state = record["state"]
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", type=Path, default=Path("analysis_results/paper_cbo_20261008"))
    p.add_argument("--output", type=Path, default=Path("analysis_results/paper_cbo_reproducibility_20261008"))
    args = p.parse_args()
    manifest = json.loads((args.experiment / "manifest.json").read_text())
    selected = [f for f in manifest["data"] if any(x in f for x in (
        "custom_layout_pre_grid_5deg_20261007/geometry_plate_ball/layout_01/",
        "custom_layout_pre_grid_5deg_20261007/geometry_region_cylinder_upright/layout_03/",
        "custom_layout_pre_grid_5deg_20261007/geometry_region_cylinder_lying/layout_01/"))]
    if len(selected) != 3:
        raise ValueError("Expected three real-grid audit cases")
    def job(filename, label, budget):
        return (filename, str(args.output / label), "analysis_results/spearmint_reference",
                "cbo", 0, budget, manifest["settings"])
    for filename in selected:
        replay_one(job(filename, "serial", 12))
        replay_one(job(filename, "resumed", 7))
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(replay_one, [job(f, "parallel", 12) for f in reversed(selected)]))
        list(pool.map(replay_one, [job(f, "resumed", 12) for f in selected]))
    checks = []
    for filename in selected:
        path = Path(filename)
        case = Path(path.parent.parent.name) / path.parent.name
        hashes = {label: digest(args.output / label / case / "cbo_000.json")
                  for label in ("serial", "parallel", "resumed")}
        obs = unpack(json.loads((args.output / "serial" / case / "cbo_000.json").read_text())["state"])["observations"]
        # Compare to the main experiment prefix when available.
        main_path = args.experiment / case / "cbo_000.json"
        main_prefix_matches = None
        if main_path.exists():
            main_obs = unpack(json.loads(main_path.read_text())["state"])["observations"]
            if len(main_obs) >= len(obs):
                main_prefix_matches = obs == main_obs[:len(obs)]
        checks.append({"case": str(case), "queries": len(obs), "state_hashes": hashes,
                       "equal": len(set(hashes.values())) == 1,
                       "main_experiment_prefix_matches": main_prefix_matches,
                       "sampling_order": [o["pre_caps_deg"] for o in obs]})
    result = {"checks": checks, "passed": all(c["equal"] and c["main_experiment_prefix_matches"] is not False
                                                   for c in checks),
              "settings": manifest["settings"], "parallel_workers": 2,
              "comparison": "Full state, RNG, hyperparameters, predictions and order; excludes wall-clock timing"}
    write_json(args.output / "audit.json", result)
    if not result["passed"]:
        raise AssertionError("Reproducibility audit failed")
    print(json.dumps({"passed": True, "cases": len(checks), "queries_per_case": 12}))


if __name__ == "__main__":
    main()
