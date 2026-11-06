"""Recalculate exactness and timing summaries from all saved paired rollouts."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from benchmark_ipopt_single_step_speed import compare_pair, summarize, write_json


def verify(folder):
    counts = dict(pairs=0, exact_pairs=0, control_frames_per_variant=0,
                  physics_digest_pairs=0, physics_steps_per_variant=0, success_regressions=0)
    reports = {}
    original_record = ROOT / "experiment_records/2026-10-24_ipopt_single_step_optimization"
    for name, expected in (("rollouts", 100), ("ui_realtime", 24), ("cumulative", 8)):
        summarize(folder / name)
        data = json.loads((folder / name / "summary.json").read_text())
        assert len(data["pairs"]) == expected, (name, len(data["pairs"]))
        reports[name] = data
        for p in data["pairs"]:
            assert not any(p["errors"]), p
            for field in ("same_initial_state", "same_success", "same_statuses", "same_phases",
                          "same_task_evaluation", "same_multirate_metrics"):
                assert p[field], (field, p)
            assert p["frames"][0] == p["frames"][1], p
            assert all(v == 0. for v in p["max_absolute_difference"].values()), p
            counts["pairs"] += 1
            counts["exact_pairs"] += 1
            counts["control_frames_per_variant"] += p["frames"][0]
            if p["budget"] == "production":
                assert p["same_physics_digest"], p
                counts["physics_digest_pairs"] += 1
                counts["physics_steps_per_variant"] += p["physics_steps"][0]
            for variant in ("baseline", "optimized"):
                row = json.loads((ROOT / p["folder"] / variant / "result.json").read_text())
                assert row["ema_weight"] == 10., row["task_id"]
                expected_record = original_record if name == "cumulative" else folder
                assert Path(row["baseline_record"]).resolve() == expected_record.resolve()
        for manifest in (folder / name).glob("*/manifest.json"):
            value = json.loads(manifest.read_text())
            assert value["ema_weight"] == 10. and value["horizon"] == 1
            for path, digest in value["source_sha256"].items():
                assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    for path, digest in json.loads((folder / "baseline_manifest.json").read_text()).items():
        assert hashlib.sha256((folder / "baseline" / Path(path).name).read_bytes()).hexdigest() == digest
    for path, digest in json.loads((folder / "optimized_manifest.json").read_text()).items():
        assert hashlib.sha256((folder / "optimized" / path).read_bytes()).hexdigest() == digest, path
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path

    # The time cap is the only difference between these two budget matrices.
    budget_matches = 0
    for p in reports["rollouts"]["pairs"]:
        if p["budget"] != "production":
            continue
        for variant in ("baseline", "optimized"):
            path = ROOT / p["folder"] / variant / "trace.npz"
            tail = path.relative_to(folder / "rollouts/production")
            other = folder / "rollouts/matched_iterations" / tail
            with np.load(path) as a, np.load(other) as b:
                assert a.files == b.files
                for field in a.files:
                    np.testing.assert_array_equal(a[field], b[field], err_msg=str(path) + ":" + field)
            budget_matches += 1
    counts["identical_production_vs_matched_trajectories"] = budget_matches
    rechecks = sorted((folder / "wall_rechecks").glob("*/*/production/*/seed_*/strict"))
    assert len(rechecks) == 4, len(rechecks)
    for path in rechecks:
        p = compare_pair(path)
        assert p is not None and not any(p["errors"])
        for field in ("same_initial_state", "same_success", "same_statuses", "same_phases",
                      "same_task_evaluation", "same_multirate_metrics", "same_physics_digest"):
            assert p[field], (field, p)
        assert all(v == 0. for v in p["max_absolute_difference"].values()), p
        for variant in ("baseline", "optimized"):
            row = json.loads((path / variant / "result.json").read_text())
            assert row["ema_weight"] == 10.
            assert Path(row["baseline_record"]).resolve() == folder.resolve()
        counts["pairs"] += 1
        counts["exact_pairs"] += 1
        counts["control_frames_per_variant"] += p["frames"][0]
        counts["physics_digest_pairs"] += 1
        counts["physics_steps_per_variant"] += p["physics_steps"][0]
    counts["supplemental_wall_recheck_pairs"] = len(rechecks)
    write_json(folder / "verification.json", counts)
    return counts


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).resolve().parent), indent=2))
