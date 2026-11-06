"""Recompute paired assertions and EMA ablation from saved observations.

Run from the repository root with uv run python <this-file>. No simulation.
"""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from benchmark_ipopt_single_step_speed import summarize, write_json
from tasktol.geometry import rotation_matrix, rotation_vector


def verify_pairs(folder):
    counts = dict(pair_count=0, exact_pair_count=0, physics_digest_pair_count=0,
                  control_frames_per_variant=0, physics_steps_per_variant=0,
                  success_regressions=0)
    for name, expected in (("rollouts", 100), ("ui_realtime", 24)):
        summarize(folder / name)
        data = json.loads((folder / name / "summary.json").read_text())
        assert len(data["pairs"]) == expected
        for pair in data["pairs"]:
            assert not any(pair["errors"]), pair
            assert pair["same_initial_state"] and pair["same_statuses"] and pair["same_phases"], pair
            assert pair["same_task_evaluation"] and pair["same_multirate_metrics"], pair
            assert all(v == 0. for v in pair["max_absolute_difference"].values()), pair
            assert pair["success"][0] == pair["success"][1], pair
            counts["pair_count"] += 1
            counts["exact_pair_count"] += 1
            counts["control_frames_per_variant"] += pair["frames"][0]
            if pair["budget"] == "production":
                assert pair["same_physics_digest"], pair
                counts["physics_digest_pair_count"] += 1
                counts["physics_steps_per_variant"] += pair["physics_steps"][0]
        for manifest in (folder / name).glob("*/manifest.json"):
            for file, expected_hash in json.loads(manifest.read_text())["source_sha256"].items():
                assert hashlib.sha256((ROOT / file).read_bytes()).hexdigest() == expected_hash, file
    for source, expected_hash in json.loads((folder / "baseline_manifest.json").read_text()).items():
        assert hashlib.sha256((folder / "baseline" / Path(source).name).read_bytes()).hexdigest() == expected_hash
    write_json(folder / "verification.json", counts)
    return counts


def ema_ablation(folder):
    rows = []
    for path in sorted((folder / "ema_zero/production").glob("*/seed_*/release_30deg/optimized/result.json")):
        tail = path.relative_to(folder / "ema_zero/production")
        other = folder / "ui_realtime/production" / tail
        a, b = [json.loads(p.read_text()) for p in (path, other)]
        stops = [v["result"]["task_evaluation"]["collision"]["frame_index"]
                 if v["result"]["task_evaluation"].get("collision") else v["result"]["frames"]
                 for v in (a, b)]
        with np.load(path.with_name("trace.npz")) as x, np.load(other.with_name("trace.npz")) as y:
            n = min(len(x["q_command"]), len(y["q_command"]))
            stop = min(stops)
            angles = np.asarray([float(np.degrees(np.linalg.norm(rotation_vector(
                rotation_matrix(u) @ rotation_matrix(v).T)))) for u, v in zip(
                x["ee_rotation_vector"][:n], y["ee_rotation_vector"][:n], strict=True)])
            row = dict(task_id=a["task_id"], seed=a["seed"], weights=[0, 10],
                frames=[a["result"]["frames"], b["result"]["frames"]],
                success=[a["result"]["task_success"], b["result"]["task_success"]],
                termination=[a["result"]["termination_reason"], b["result"]["termination_reason"]],
                max_common_prefix_q_difference_rad=float(np.max(abs(x["q_command"][:n] - y["q_command"][:n]))),
                max_common_prefix_release_difference_deg=float(np.degrees(np.max(abs(x["release"][:n] - y["release"][:n])))),
                max_actual_ee_so3_difference_deg=float(angles.max()),
                max_actual_ee_position_difference_m=float(np.max(np.linalg.norm(x["ee_position"][:n] - y["ee_position"][:n], axis=1))),
                ema_cost_sums=[a["result"]["ema_release_cost_sum"], b["result"]["ema_release_cost_sum"]],
                standard_metrics=[a["result"]["standard_metrics"], b["result"]["standard_metrics"]],
                before_first_collision=dict(compared_frames=stop, first_collision_frames=stops,
                    max_actual_ee_so3_difference_deg=float(angles[:stop].max()),
                    max_command_difference_rad=float(np.max(abs(x["q_command"][:stop] - y["q_command"][:stop])))))
        rows.append(row)
    assert len(rows) == 4
    write_json(folder / "ema_weight_ablation.json", rows)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    print(verify_pairs(folder))
    ema_ablation(folder)
