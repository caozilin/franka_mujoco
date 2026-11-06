"""Coarse wall/CPU timers around the existing runner's stages, without a loop copy."""
from contextlib import ExitStack
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmark_geometry_metric_diagnostics import MuJoCoVLABenchmarkEnvironment, PresetTaskExecutor
from benchmark_ipopt_single_step_speed import compare_pair, run_one, write_json
from tasktol.data.task_sets import training_tasks

RECORD = Path(__file__).resolve().parent
scene, task = next((s, t) for s, t in training_tasks() if t.task_id == "round_handle_pot_pear_sequence")
rows = []
for variant in ("baseline", "optimized"):
    phases = {}
    def timed(cls, attribute, name):
        original = getattr(cls, attribute)
        def call(*args, **kwargs):
            wall, cpu = time.perf_counter(), time.process_time()
            try:
                return original(*args, **kwargs)
            finally:
                value = phases.setdefault(name, dict(calls=0, wall_s=0., cpu_s=0.))
                value["calls"] += 1
                value["wall_s"] += time.perf_counter() - wall
                value["cpu_s"] += time.process_time() - cpu
        return patch.object(cls, attribute, call)
    with ExitStack() as stack:
        for method in ("__init__", "reset", "step", "result", "close"):
            stack.enter_context(timed(MuJoCoVLABenchmarkEnvironment, method, "environment." + method))
        stack.enter_context(timed(PresetTaskExecutor, "start", "planner.start"))
        before = resource.getrusage(resource.RUSAGE_SELF)
        wall, cpu = time.perf_counter(), time.process_time()
        folder = RECORD / "wall_phases/production" / task.task_id / "seed_2/strict"
        result = run_one(scene, task, 2, "strict", variant, "production", folder / variant,
            ema_weight=10., physics_digest=True, frame_mode="realtime_nominal", baseline_record=RECORD)
        elapsed_wall, elapsed_cpu = time.perf_counter() - wall, time.process_time() - cpu
        after = resource.getrusage(resource.RUSAGE_SELF)
    rows.append(dict(variant=variant, total_wall_s=elapsed_wall, total_cpu_s=elapsed_cpu,
        episode_wall_s=result["episode_wall_s"], phases=phases,
        controller_total_s=sum(result["controller_wall_samples_ms"]) / 1000.,
        resource_delta={name: getattr(after, name) - getattr(before, name) for name in
            ("ru_minflt", "ru_majflt", "ru_inblock", "ru_oublock", "ru_nvcsw", "ru_nivcsw")}))
    print(variant, phases, flush=True)
    write_json(RECORD / "wall_phase_diagnostics.json", rows)
pair = compare_pair(folder)
assert pair["same_physics_digest"] and pair["same_task_evaluation"]
assert all(v == 0. for v in pair["max_absolute_difference"].values())
