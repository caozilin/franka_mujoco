"""Audit first100 frozen nominal tables and shared-executor cache reuse."""
import statistics
import time
from unittest.mock import patch

from tasktol.data.annotation_io import write_json
from benchmark_nominal_plan_table import OUTPUT, make_spec, read, seed_job
from tasktol.counterfactual.runner import _setup_trial


def main():
    manifest = read(OUTPUT / "manifest.json")
    summary = read(OUTPUT / "summary.json")
    assert summary["complete"] and summary["completed"] == 100
    checks = []
    for seed in manifest["seeds"]:
        # Re-audit saved backend results, candidates, selection and fingerprints.
        row = seed_job((str(OUTPUT), seed, manifest))
        started = time.monotonic()
        # _setup_trial uses the actual shared PresetTaskExecutor used by UI.
        # A cache miss or accidental physics step must fail this audit.
        with patch("tasktol.counterfactual.runner.run_counterfactual_trial",
                   side_effect=AssertionError("Unexpected nominal candidate re-evaluation")), \
             patch("tasktol.counterfactual.runner.mujoco.mj_step",
                   side_effect=AssertionError("Unexpected physics step")):
            _, _, _, _, _, environment = _setup_trial(make_spec(seed), kinematic_only=True)
        metadata = environment["nominal_plan_table"]
        assert metadata["path"] == row["table_path"]
        assert metadata["selected_candidate_id"] == row["selected_candidate_id"]
        checks.append(dict(seed=seed, cache_reused_without_replay=True,
                           initialization_seconds=time.monotonic() - started))
    write_json(OUTPUT / "verification.json", dict(
        verified_seeds=len(checks), all_passed=True,
        scope="saved-result audit and shared executor initialization; no live GUI/physics test",
        candidate_replays=0, physics_steps=0,
        mean_cached_initialization_seconds=statistics.mean(
            row["initialization_seconds"] for row in checks),
        checks=checks))
    print(f"Verified {len(checks)} seeds: shared table reused, no candidate replay or physics")


if __name__ == "__main__":
    main()
