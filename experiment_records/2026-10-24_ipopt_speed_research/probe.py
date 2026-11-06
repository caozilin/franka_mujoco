"""Isolated FK and maintained-controller probes; no physics/rollout loop.

Run from the repository root with its existing environment. Experimental
patches are scoped to this process and never alter production source files.
"""
from __future__ import annotations

import contextlib
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cyipopt
import mujoco
import numpy as np

from tasktol.control.block_sqp import BlockSQPIK, BlockSQPSettings
from tasktol.control.ipopt import IpoptIK, IpoptSettings
from tasktol.control.ipopt.adapter import IpoptAdapter
from tasktol.control.ipopt import adapter as adapter_module
from tasktol.control.pose import TargetPose
from tasktol.control.task_space import kinematics as km
from tasktol.control.task_space.objective import ObjectiveSettings
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import find_handles, set_home
from tasktol.simulation.robots import get_robot_spec


def minimal_forward(model, data):
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)


@contextlib.contextmanager
def pipeline(mode):
    if mode == "full":
        yield
    else:
        # Only change the module reference used by optimizer FK queries.
        proxy = SimpleNamespace(
            MjData=mujoco.MjData, mj_forward=minimal_forward,
            mj_jacSite=mujoco.mj_jacSite,
        )
        with patch.object(km, "mujoco", proxy):
            if mode == "minimal_sparse":
                base = adapter_module._CyipoptCallbacks

                class SparseCallbacks(base):
                    """Strict pose-only, fixed-reference probe structure."""
                    def jacobianstructure(self):
                        n = self._variable_count
                        m = self._equality_count
                        assert n % 7 == 0 and m == 6 * (n // 7)
                        assert self._inequality_count == 0
                        rows, cols = np.indices((m, n))
                        return np.nonzero(rows // 6 == cols // 7)

                    def jacobian(self, q):
                        dense = super().jacobian(q).reshape(
                            self._equality_count, self._variable_count)
                        return dense[self.jacobianstructure()]

                with patch.object(adapter_module, "_CyipoptCallbacks", SparseCallbacks):
                    yield
            elif mode == "minimal_adaptive":
                def problem_factory(**kwargs):
                    problem = cyipopt.Problem(**kwargs)
                    problem.add_option("mu_strategy", "adaptive")
                    return problem
                with patch.object(IpoptAdapter, "_load_cyipopt",
                    staticmethod(lambda: SimpleNamespace(Problem=problem_factory))):
                    yield
            else:
                yield


def summary(values):
    return dict(zip(("p50", "p95", "max"),
                    map(float, np.percentile(values, (50, 95, 100))), strict=True))


def scene(name, robot):
    model = load_scene_model(name, robot)
    data = mujoco.MjData(model)
    handles = find_handles(model, get_robot_spec(robot))
    set_home(model, data, handles)
    return model, data, handles


def fk_probe(name, robot):
    model, data, handles = scene(name, robot)
    q0 = data.qpos[handles.qpos_ids].copy()
    rng = np.random.default_rng(20261024)
    queries = np.clip(q0 + rng.normal(0, 0.15, (256, q0.size)),
                      handles.joint_lower, handles.joint_upper)
    reference = []
    timings = {}
    errors = dict(position=0.0, rotation=0.0, jacobian=0.0,
                  link_points=0.0, manipulability=0.0)
    for mode in ("full", "minimal"):
        with pipeline(mode):
            kin = km.RobotKinematics(model, handles)
            for index, q in enumerate(queries):
                state = kin.evaluate(q)
                if mode == "full":
                    reference.append(state)
                else:
                    for key in errors:
                        errors[key] = max(errors[key], float(np.max(np.abs(
                            np.asarray(getattr(state, key))
                            - np.asarray(getattr(reference[index], key))))))
            samples = []
            for _ in range(5):
                started = time.perf_counter_ns()
                for q in queries:
                    kin.evaluate(q, include_manipulability=False,
                                 include_link_points=False)
                samples.append((time.perf_counter_ns() - started) / len(queries) / 1000)
            timings[mode] = summary(samples)
    assert max(errors.values()) < 1e-11, errors
    return dict(scene=name, robot=robot, nq=model.nq, nv=model.nv,
                nbody=model.nbody, ngeom=model.ngeom, batch_mean_us=timings,
                max_absolute_errors=errors,
                speedup=timings["full"]["p50"] / timings["minimal"]["p50"])


def instrument(kin, mode):
    original = kin.evaluate
    stats = dict(requests=0, misses=0, fk_ms=0.0)
    cache = {}

    def evaluate(q, *, include_manipulability=True, include_link_points=True):
        stats["requests"] += 1
        key = (np.ascontiguousarray(q).tobytes(), include_manipulability,
               include_link_points)
        if mode == "minimal_cache" and key in cache:
            return cache[key]
        stats["misses"] += 1
        started = time.perf_counter_ns()
        state = original(q, include_manipulability=include_manipulability,
                         include_link_points=include_link_points)
        stats["fk_ms"] += (time.perf_counter_ns() - started) / 1e6
        if mode == "minimal_cache":
            cache[key] = state
        return state

    kin.evaluate = evaluate
    return stats


def controller_probe(name, block=False, sigma=False, block_horizon=8):
    model, data, handles = scene(name, "panda")
    original_qpos = data.qpos.copy()
    q0 = data.qpos[handles.qpos_ids].copy()
    active = np.ones(6, dtype=bool)
    # Fixed independent IK instances: no plant stepping or rollout simulation.
    rng = np.random.default_rng(2442)
    displacements = rng.normal(0, 0.006, (12 if not block else 6, q0.size))
    kin = km.RobotKinematics(model, handles)
    targets = []
    horizon = block_horizon if block else 1
    for delta in displacements:
        states = [kin.evaluate(np.clip(q0 + delta * (k + 1) / horizon,
                                       handles.joint_lower, handles.joint_upper))
                  for k in range(horizon)]
        targets.append(tuple(TargetPose(s.position, s.rotation) for s in states))
    settings = IpoptSettings(max_iterations=30, max_cpu_time_s=10.0)
    objective = (ObjectiveSettings.delta_q_squared_sigma_min(sigma_min_weight=0.1)
                 if sigma else ObjectiveSettings.delta_q_squared_only())
    runs = []
    outputs = {}
    modes = ("full", "minimal", "minimal_cache", "minimal_adaptive")
    if block:
        modes += ("minimal_sparse",)
    outputs = {mode: [] for mode in modes}
    # Rotate mode order across trials to reduce timing drift; repeat each case.
    for trial in range(-1, 3 * len(targets)):
        goals = targets[max(trial, 0) % len(targets)]
        order = modes[trial % len(modes):] + modes[:trial % len(modes)]
        for mode in order:
            with pipeline(mode):
                if block:
                    controller = BlockSQPIK(model, handles,
                        BlockSQPSettings(horizon=horizon, ipopt=settings), objective)
                else:
                    controller = IpoptIK(model, handles, settings, objective)
                stats = instrument(controller.kinematics, mode)
                started = time.perf_counter_ns()
                if block:
                    command, diagnostics = controller.solve_epoch(
                        data, goals, (active,) * horizon, (None,) * horizon,
                        np.repeat(q0[None, :], horizon, axis=0))
                else:
                    command, diagnostics = controller.solve(data, goals[0], active)
                wall_ms = (time.perf_counter_ns() - started) / 1e6
                if trial == -1:
                    continue
                outputs[mode].append(command)
                runs.append(dict(mode=mode, trial=trial, wall_ms=wall_ms,
                    reported_solve_ms=diagnostics.elapsed_ms,
                    iterations=diagnostics.iterations, feasible=diagnostics.feasible,
                    cost=diagnostics.cost, status=diagnostics.status, **stats))
    np.testing.assert_array_equal(data.qpos, original_qpos)
    differences = {mode: float(np.max(np.abs(
        np.asarray(outputs[mode]) - np.asarray(outputs["full"]))))
        for mode in modes if mode != "full"}
    assert max(differences[m] for m in ("minimal", "minimal_cache")) < 1e-8, differences
    aggregates = {}
    for mode in outputs:
        rows = [r for r in runs if r["mode"] == mode]
        aggregates[mode] = dict(
            wall_ms=summary([r["wall_ms"] for r in rows]),
            reported_solve_ms=summary([r["reported_solve_ms"] for r in rows]),
            mean_requests=float(np.mean([r["requests"] for r in rows])),
            mean_misses=float(np.mean([r["misses"] for r in rows])),
            mean_fk_ms=float(np.mean([r["fk_ms"] for r in rows])),
            iterations=[r["iterations"] for r in rows],
            feasible=sum(r["feasible"] for r in rows), total=len(rows))
    return dict(scene=name, block=block, horizon=horizon, sigma=sigma,
                summary=aggregates, max_command_difference=differences, runs=runs)


def main():
    output = Path(__file__).with_name("measurements.json")
    result = dict(environment=dict(python=sys.version, mujoco=mujoco.__version__,
        numpy=np.__version__, cyipopt=cyipopt.__version__,
        ipopt=cyipopt.IPOPT_VERSION, platform=platform.platform()),
        fk=[], controllers=[])
    files = ("tasktol/control/task_space/kinematics.py",
             "tasktol/control/task_space/objective.py",
             "tasktol/control/ipopt/controller.py", "tasktol/control/ipopt/adapter.py",
             "tasktol/control/block_sqp/controller.py",
             "tasktol/control/block_sqp/objective.py")
    result["source_sha256"] = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                               for p in files}
    for name in ("Blocks", "Geometry Plate - Upright Box"):
        for robot in ("panda", "xarm7", "ur5e"):
            row = fk_probe(name, robot)
            result["fk"].append(row)
            print("FK", name, robot, round(row["speedup"], 2), flush=True)
        for block, sigma in ((False, False), (False, True), (True, False)):
            row = controller_probe(name, block, sigma)
            result["controllers"].append(row)
            print("controller", name, block, sigma,
                  {m: round(s["wall_ms"]["p50"], 3)
                   for m, s in row["summary"].items()}, flush=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block32", action="store_true",
                        help="Run the additional fixed-reference H=32 comparison")
    args = parser.parse_args()
    if args.block32:
        result = controller_probe("Geometry Plate - Upright Box", block=True,
                                  block_horizon=32)
        output = Path(__file__).with_name("block32.json")
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(output)
    else:
        main()
