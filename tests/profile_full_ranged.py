"""One-update cProfile probe for the all-weights RangedIK objective."""

from __future__ import annotations

import cProfile
import io
import pstats
import statistics
import sys

import mujoco
import numpy as np

from ranged_ik.kinematics import PandaKinematics
from ranged_ik.objective import MotionState, ObjectiveSettings, RangedObjective
from ranged_ik.solver import PANOCSolver
from ranged_ik.types import OptimizerSettings
from teleop.config import SCENE_PATH
from teleop.ik import TargetPose
from teleop.math3d import axis_angle_matrix
from teleop.model import find_handles, set_home


def _problem(iterations: int) -> tuple[PANOCSolver, RangedObjective, np.ndarray, np.ndarray, np.ndarray]:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    q = data.qpos[handles.qpos_ids].copy()
    kin = PandaKinematics(model, handles)
    state = kin.evaluate(q)
    target = TargetPose(
        state.position + np.array((0.015, -0.015, 0.010)),
        state.rotation @ axis_angle_matrix(np.ones(3), np.deg2rad(5.0)),
    )
    objective = RangedObjective(
        kin, target, np.ones(6, dtype=bool), MotionState(q, q, q), ObjectiveSettings.reference_defaults()
    )
    solver = PANOCSolver(OptimizerSettings(max_iterations=iterations, max_time_s=10.0))
    return solver, objective, q, handles.joint_lower, handles.joint_upper


def main() -> None:
    samples = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    solver, objective, q, lower, upper = _problem(iterations)
    results = [solver.solve(objective, q, lower, upper) for _ in range(samples)]
    timings = [result.elapsed_ms for result in results]
    ordered = sorted(timings)
    p95 = ordered[round(0.95 * (samples - 1))]
    print(f"full objective, max_iter={iterations}, n={samples}: mean={statistics.mean(timings):.2f} ms  p50={statistics.median(timings):.2f} ms  p95={p95:.2f} ms  actual_iter={results[-1].iterations}")

    solver, objective, q, lower, upper = _problem(iterations)
    profiler = cProfile.Profile()
    profiler.enable()
    result = solver.solve(objective, q, lower, upper)
    profiler.disable()
    print(f"one PANOC update (including initial Lipschitz estimate): {result.elapsed_ms:.2f} ms")
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(20)
    print(stream.getvalue())


if __name__ == "__main__":
    main()
