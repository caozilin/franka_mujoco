"""Contact-only stress tests through the unchanged standard dataset backend.

Process-local task/model overrides and read-only observers; no rollout loop,
controller changes, relaxed success criteria, or writes to the formal dataset.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time
import traceback
from unittest.mock import patch

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["TASKTOL_NOMINAL_CANDIDATE_WORKERS"] = "1"
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import mujoco
import numpy as np

from tasktol.data import collector
from tasktol.simulation.nominal_plan_table import close_screening_workers
from tasktol.simulation.preset_runtime import PresetSimulationBackend
from tasktol.simulation.robot import ee_pose
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.evaluation.wipe_whiteboard import WipeWhiteboardEvaluator
from tasktol.tasks.planning import wipe_whiteboard
from tasktol.tasks.planning.perturbations import EpisodePerturbations
from tasktol.tasks.planning.presets import PresetTaskExecutor

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "analysis_results/whiteboard_contact_limits_20261025"
CLOTH = ("board_eraser_cloth_center", "board_eraser_cloth_left", "board_eraser_cloth_right")


@dataclass(frozen=True)
class ContactCase:
    group: str
    seed: int
    depth_mm: float = 4.
    randomized_depth: bool = False
    thickness_mm: float = 7.
    friction: float = .1
    wipe_speed_m_s: float = .045
    grasp_z_mm: float | None = None

    @property
    def key(self):
        digest = hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]
        return f"{self.group}_seed_{self.seed}_{digest}"


def planned_cases():
    cases = [ContactCase("routine", seed, randomized_depth=True) for seed in range(-1, 64)]
    for seed in (1, 2, 13, 32, 47):
        for depth in (-1., 0., .5, 1., 2., 3., 4., 5., 6., 7., 8.):
            cases.append(ContactCase("depth", seed, depth_mm=depth))
    for seed in (1, 2, 13):
        cases.extend(ContactCase("friction", seed, friction=mu) for mu in (.05, .3, .6))
        cases.extend(ContactCase("thickness", seed, thickness_mm=t) for t in (5., 9.))
        cases.extend(ContactCase("speed", seed, wipe_speed_m_s=v) for v in (.025, .08))
        cases.extend(ContactCase("grasp", seed, grasp_z_mm=z) for z in (-1.5, 1.5))
    return cases


def configure_cloth(model, case):
    """Keep mass/plastic fixed; vary only cloth geometry and sliding friction."""
    for index, name in enumerate(CLOTH):
        gid = model.geom(name).id
        thickness = (case.thickness_mm - (0 if index == 0 else .5)) / 1000
        model.geom_pos[gid, 2] = -thickness / 2
        model.geom_size[gid, 2] = thickness / 2
        model.geom_rbound[gid] = np.linalg.norm(model.geom_size[gid])
        model.geom_friction[gid, 0] = case.friction


def stats(values):
    if not values:
        return dict(n=0, minimum=None, mean=None, p95=None, maximum=None)
    values = np.asarray(values, dtype=float)
    return dict(n=len(values), minimum=float(values.min()), mean=float(values.mean()),
        p95=float(np.quantile(values, .95)), maximum=float(values.max()))


class ContactTrace:
    def __init__(self):
        self.phase = ""
        self.target = None
        self.evaluator = None
        self.rows = []
        self.physics_calls = 0
        self.initial_relative = None
        self.max_tracking_error_rad = 0.
        self.max_correction_rad = 0.
        self.saturated_steps = 0
        self.tracking_steps = 0

    def tracking(self, diagnostic):
        if self.phase != "Wipe whiteboard":
            return
        self.max_tracking_error_rad = max(self.max_tracking_error_rad, diagnostic.maximum_error_rad)
        self.max_correction_rad = max(self.max_correction_rad, diagnostic.maximum_correction_rad)
        self.saturated_steps += bool(diagnostic.saturated)
        self.tracking_steps += 1

    def observe(self, backend):
        self.physics_calls += 1
        if self.phase not in ("Press cloth onto whiteboard", "Wipe whiteboard"):
            return
        # Sample at 100 Hz; evaluator itself remains at the full physics rate.
        stride = max(1, round(.01 / backend.model.opt.timestep))
        if self.physics_calls % stride:
            return
        model, data, handles = backend.model, backend.data, backend.handles
        if self.evaluator is None:
            return
        evaluator = self.evaluator
        force, tangent, contacts = 0., 0., 0
        for i, contact in enumerate(data.contact):
            pair = {int(contact.geom1), int(contact.geom2)}
            if evaluator.board_geom in pair and pair.intersection(evaluator.cloth_geoms):
                values = np.zeros(6)
                mujoco.mj_contactForce(model, data, i, values)
                force += values[0]
                # Sum magnitudes, avoiding cancellation between geom-pair
                # normal conventions and opposing torsional contact forces.
                tangent += float(np.linalg.norm(values[1:3]))
                contacts += 1
        position, rotation = ee_pose(data, handles)
        eraser = data.xpos[evaluator.eraser_body]
        relative = rotation.T @ (eraser - position)
        if self.phase == "Wipe whiteboard" and self.initial_relative is None:
            self.initial_relative = relative.copy()
        slip = 0. if self.initial_relative is None else float(np.linalg.norm(relative - self.initial_relative))
        top = data.geom_xpos[evaluator.board_geom, 2] + model.geom_size[evaluator.board_geom, 2]
        def bottom(g):
            return float(data.geom_xpos[g, 2] - np.abs(data.geom_xmat[g].reshape(3, 3)[2]) @ model.geom_size[g])
        cloth_bottom = min(bottom(g) for g in evaluator.cloth_geoms)
        plastic = model.geom("board_eraser_plastic").id
        self.rows.append(dict(time_s=float(data.time), phase=self.phase,
            normal_force_n=float(force), tangential_force_n=float(tangent),
            contacts=contacts, remaining=len(evaluator.remaining),
            penetration_mm=float(1000 * (top - cloth_bottom)),
            plastic_clearance_mm=float(1000 * (bottom(plastic) - top)),
            relative_slip_mm=1000 * slip,
            ee_error_mm=None if self.target is None else float(1000 * np.linalg.norm(position - self.target)),
            cloth_normal_z=float(data.xmat[evaluator.eraser_body].reshape(3, 3)[2, 2])))

    def summary(self):
        rows = [r for r in self.rows if r["phase"] == "Wipe whiteboard"]
        return dict(sample_rate_hz=100, wipe_samples=len(rows),
            contact_fraction=None if not rows else sum(r["contacts"] > 0 for r in rows) / len(rows),
            **{name: stats([r[name] for r in rows]) for name in (
                "normal_force_n", "tangential_force_n", "penetration_mm",
                "plastic_clearance_mm", "relative_slip_mm", "ee_error_mm", "cloth_normal_z")},
            max_joint_tracking_error_rad=self.max_tracking_error_rad,
            max_outer_correction_rad=self.max_correction_rad,
            correction_saturation_fraction=self.saturated_steps / max(1, self.tracking_steps))


def run_case(case, output):
    started = time.monotonic()
    destination = output / "cases" / case.key
    result_path = destination / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    destination.mkdir(parents=True, exist_ok=True)
    # Separate cache identities for every input recipe, including speed/grasp.
    recipe = asdict(case)
    recipe.pop("seed")
    recipe.pop("group")
    recipe_hash = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
    os.environ["TASKTOL_NOMINAL_PLAN_TABLE_ROOT"] = str(output / "nominal_cache" / recipe_hash)
    trace = ContactTrace()
    load = collector.load_scene_model
    activate = SceneManager.activate
    sample = EpisodePerturbations.sample
    action = PresetTaskExecutor.trajectory_action
    interval = PresetSimulationBackend.run_control_interval
    evaluator_factory = collector.create_task_evaluator

    def load_model(*args, **kwargs):
        model = load(*args, **kwargs)
        configure_cloth(model, case)
        return model

    def activate_scene(manager, data, *args, **kwargs):
        result = activate(manager, data, *args, **kwargs)
        model = manager.model
        body = model.body("board_eraser")
        qpos = model.jnt_qposadr[body.jntadr[0]]
        data.qpos[qpos + 2] += (case.thickness_mm - 7.) / 1000
        mujoco.mj_forward(model, data)
        return result

    def draw(noise, key, sigma, **bounds):
        if key.endswith("/contact/compression_delta") and not case.randomized_depth:
            noise.samples[key] = 0.
        if key.endswith("/grasp/z") and case.grasp_z_mm is not None:
            value = case.grasp_z_mm / 1000
            if not bounds.get("lower", -np.inf) <= value <= bounds.get("upper", np.inf):
                raise ValueError("Requested stress-test grasp height violates the existing hard floor")
            noise.samples[key] = value
        return sample(noise, key, sigma, **bounds)

    def take_action(executor):
        index = executor.index
        result = action(executor)
        if result is not None:
            trace.phase = result.phase
            trace.target = executor.frames[index].position.copy()
        return result

    def make_evaluator(*args, **kwargs):
        evaluator = evaluator_factory(*args, **kwargs)
        if isinstance(evaluator, WipeWhiteboardEvaluator):
            trace.evaluator = evaluator
        return evaluator

    def run_interval(backend, **kwargs):
        old_tracking = kwargs.get("tracking_observer")
        old_physics = kwargs.get("physics_observer")
        def tracking(diagnostic):
            trace.tracking(diagnostic)
            if old_tracking:
                old_tracking(diagnostic)
        def physics(step):
            trace.observe(backend)
            if old_physics:
                old_physics(step)
        return interval(backend, **{**kwargs, "tracking_observer": tracking, "physics_observer": physics})

    result = dict(case=asdict(case), key=case.key)
    try:
        with ExitStack() as stack:
            for target, name, value in (
                (collector, "load_scene_model", load_model),
                (collector, "create_task_evaluator", make_evaluator),
                (SceneManager, "activate", activate_scene),
                (EpisodePerturbations, "sample", draw),
                (wipe_whiteboard, "WIPE_COMPRESSION_DEPTH_M", case.depth_mm / 1000),
                (wipe_whiteboard, "WIPE_LINEAR_SPEED_M_S", case.wipe_speed_m_s),
                (PresetTaskExecutor, "trajectory_action", take_action),
                (PresetSimulationBackend, "run_control_interval", run_interval)):
                stack.enter_context(patch.object(target, name, value))
            data_dir = destination / "recording"
            # Keep any interrupted recording recoverable; never overwrite it.
            if data_dir.exists():
                data_dir.rename(destination / f"interrupted_recording_{time.time_ns()}")
            data_dir.mkdir()
            config = collector.CollectionConfig(scene="Whiteboard", task="Wipe the whiteboard",
                output_dir=data_dir, batch_size=1, workers=1, maximum_frames=10000,
                width=64, height=48, environment_randomization_probability=1.)
            episode = collector._collect_episode(config, 0, case.seed, 0, "Wipe the whiteboard")
            payload = json.loads((data_dir / episode["path"] / "trajectory.json").read_text())
            result.update(success=episode["success"], result=payload["episode"]["result"],
                planning=payload["episode"]["preset_planning"],
                perturbations=payload["episode"]["domain_randomization"]["semantic_goal_perturbations"],
                metrics=trace.summary())
            collector._atomic_write_json(destination / "contact_trace.json", {"samples": trace.rows})
    except Exception:
        result.update(success=False, error=traceback.format_exc(), metrics=trace.summary())
    finally:
        close_screening_workers()
    result["wall_seconds"] = time.monotonic() - started
    collector._atomic_write_json(result_path, result)
    return result


def run(output, workers=6, limit=None):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cases = planned_cases()[:limit]
    sources = [Path(__file__), *sorted((ROOT / "tasktol").rglob("*.py")),
               ROOT / "assets/objects/whiteboard/model.xml"]
    config = dict(cases=[asdict(c) for c in cases], source_sha256={
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        backend="standard collector + PresetSimulationBackend; no controller modification",
        domain_randomization_probability=1., tolerance=False, force_sample_hz=100)
    path = output / "experiment.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Experiment inputs/source changed; use a new output directory")
    collector._atomic_write_json(path, config)
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(run_case, case, output): case for case in cases}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"[{len(results)}/{len(cases)}] {result['key']} success={result['success']} "
                f"error={'error' in result} {result['wall_seconds']:.1f}s", flush=True)
            collector._atomic_write_json(output / "summary.json", dict(
                completed=len(results), total=len(cases), successes=sum(r["success"] for r in results),
                errors=sum("error" in r for r in results), results=sorted(results, key=lambda r: r["key"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args.output, args.workers, args.limit)
