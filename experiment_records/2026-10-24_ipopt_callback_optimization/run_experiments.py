"""Sequential orchestration of the maintained paired benchmark; no rollout code."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmark_ipopt_single_step_speed import main

RECORD = Path(__file__).resolve().parent
common = ["benchmark_ipopt_single_step_speed.py", "--baseline-record", str(RECORD), "--ema-weight", "10"]
for budget in ("production", "matched_iterations"):
    print("RUN", budget, "all 25 training tasks, seed 0, both tolerance conditions", flush=True)
    sys.argv = common + ["--budget", budget, "--output", str(RECORD / "rollouts")]
    if budget == "production":
        sys.argv += ["--physics-digest"]
    main()

print("RUN UI realtime_nominal, four tasks, seeds 0/1/2, production budget", flush=True)
sys.argv = common + ["--budget", "production", "--output", str(RECORD / "ui_realtime"),
    "--frame-mode", "realtime_nominal", "--physics-digest", "--seeds", "0", "1", "2"]
for task in ("adjust_cylindrical_bottle", "adjust_rectangular_bottle", "wipe_whiteboard",
             "round_handle_pot_pear_sequence"):
    sys.argv += ["--task-id", task]
main()

print("RUN cumulative comparison against the original first-round baseline", flush=True)
sys.argv = ["benchmark_ipopt_single_step_speed.py", "--baseline-record",
    str(RECORD.parent / "2026-10-24_ipopt_single_step_optimization"), "--ema-weight", "10",
    "--budget", "production", "--output", str(RECORD / "cumulative"),
    "--frame-mode", "realtime_nominal", "--physics-digest", "--seeds", "0"]
for task in ("adjust_cylindrical_bottle", "adjust_rectangular_bottle", "wipe_whiteboard",
             "round_handle_pot_pear_sequence"):
    sys.argv += ["--task-id", task]
main()
