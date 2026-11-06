"""Check restored production via the existing runner against retained baseline episodes."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from benchmark_ipopt_single_step_speed import run_one, write_json
from tasktol.data.task_sets import training_tasks

RECORD = Path(__file__).resolve().parents[1]
tasks = {t.task_id: (s, t) for s, t in training_tasks()}
rows = []
for task_id, seed, condition in (
    ("adjust_rectangular_bottle", 1, "strict"),
    ("round_handle_pot_pear_sequence", 2, "strict"),
    ("adjust_cylindrical_bottle", 0, "release_30deg"),
    ("adjust_rectangular_bottle", 0, "release_30deg"),
):
    scene, task = tasks[task_id]
    output = RECORD / "withdrawal/rollouts" / task_id / f"seed_{seed}" / condition / "restored"
    current = run_one(scene, task, seed, condition, "restored", "production", output,
        ema_weight=10., physics_digest=True, frame_mode="realtime_nominal", baseline_record=RECORD)
    assert not current.get("error"), current.get("error")
    reference = RECORD / "ui_realtime/production" / task_id / f"seed_{seed}" / condition / "baseline"
    old = json.loads((reference / "result.json").read_text())
    with np.load(reference / "trace.npz") as a, np.load(output / "trace.npz") as b:
        assert a.files == b.files
        for field in a.files:
            np.testing.assert_array_equal(a[field], b[field], err_msg=task_id + ":" + field)
    for field in ("initial_qpos", "initial_qvel", "statuses", "phases", "subtasks", "physics_state_digest"):
        assert old[field] == current[field], (task_id, field)
    for field in ("task_success", "task_evaluation", "trajectory_metric_domains"):
        assert old["result"][field] == current["result"][field], (task_id, field)
    row = dict(task_id=task_id, seed=seed, condition=condition, ema_weight=10,
        exact=True, frames=current["result"]["frames"], task_success=current["result"]["task_success"],
        physics_steps=current["physics_state_digest"]["steps"])
    rows.append(row)
    write_json(RECORD / "withdrawal/rollout_verification.json", rows)
    print(row, flush=True)
