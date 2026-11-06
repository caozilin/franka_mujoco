"""Repeat two outside-controller wall-time outliers without discarding originals."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmark_ipopt_single_step_speed import main, write_json

RECORD = Path(__file__).resolve().parent
rows = []
for repeat in (1, 2):
    for task, seed in (("adjust_rectangular_bottle", 1), ("round_handle_pot_pear_sequence", 2)):
        output = RECORD / "wall_rechecks" / f"repeat_{repeat}" / task
        sys.argv = ["benchmark_ipopt_single_step_speed.py", "--baseline-record", str(RECORD),
            "--ema-weight", "10", "--budget", "production", "--frame-mode", "realtime_nominal",
            "--physics-digest", "--condition", "strict", "--task-id", task, "--seeds", str(seed),
            "--output", str(output)]
        main()
        pair = json.loads((output / "summary.json").read_text())["pairs"][0]
        assert not any(pair["errors"]) and pair["same_physics_digest"]
        assert pair["same_task_evaluation"] and pair["same_multirate_metrics"]
        assert all(v == 0. for v in pair["max_absolute_difference"].values())
        values = [json.loads((ROOT / pair["folder"] / v / "result.json").read_text())
                  for v in ("baseline", "optimized")]
        rows.append(dict(repeat=repeat, task_id=task, seed=seed, exact=True,
            physics_steps_per_variant=pair["physics_steps"][0], frames_per_variant=pair["frames"][0],
            episode_wall_s=[r["episode_wall_s"] for r in values],
            controller_total_s=[sum(r["controller_wall_samples_ms"]) / 1000. for r in values],
            controller_p50_ms=[r["controller_wall_ms"]["p50"] for r in values]))
        write_json(RECORD / "wall_recheck_verification.json", rows)
