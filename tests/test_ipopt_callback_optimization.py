"""Numerical checks of the archived candidate against the maintained implementation.

The rejected candidate is loaded explicitly; production code stays restored.
"""
from dataclasses import replace
import hashlib
import importlib.util
import json
import sys

import mujoco
import numpy as np
import pytest

from benchmark_ipopt_single_step_speed import ROOT, baseline_methods
from tasktol.control.ipopt import IpoptIK
from tasktol.control.pose import TargetPose
from tasktol.control.task_space.objective import MotionState, ObjectiveSettings, TaskObjective
from tasktol.control.task_space.types import AxisTask, TaskKind
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.robots import get_robot_spec
from tasktol.tolerance.release_state import RotationReleaseState


RECORD = ROOT / "experiment_records/2026-10-24_ipopt_callback_optimization"


def archived_objective_class():
    path = RECORD / "optimized/tasktol/control/task_space/objective.py"
    expected = json.loads((RECORD / "optimized_manifest.json").read_text())["tasktol/control/task_space/objective.py"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    name = "tasktol.control.task_space._withdrawn_callback_objective"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].TaskObjective


def setup_problem(robot="panda"):
    model = load_scene_model("Blocks", robot)
    handles = find_handles(model, get_robot_spec(robot))
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    controller = IpoptIK(model, handles)
    q = data.qpos[handles.qpos_ids].copy()
    target = TargetPose(*ee_pose(data, handles))
    release = RotationReleaseState()
    release.begin_stage("pre", optimized_rotation=target.rotation, nominal_rotation=target.rotation)
    step = release.prepare_cycle(target.rotation, np.eye(3), np.ones(3, bool),
                                 -np.full(3, .5), np.full(3, .5))
    return data, controller, q, target, step


@pytest.mark.parametrize("robot", ("panda", "xarm7", "ur5e"))
@pytest.mark.parametrize("profile", ("motion", "ema", "legacy_release", "legacy_pose", "sigma"))
def test_archived_candidate_matches_maintained_objective_at_revisited_iterates(robot, profile):
    _, controller, q0, target, step = setup_problem(robot)
    h = controller.handles
    settings = ObjectiveSettings.delta_q_squared_conditioning_safeguard(ema_release_loss_weight=10.)
    tasks = tuple(AxisTask(TaskKind.FREE) for _ in range(6))
    if profile in ("ema", "legacy_release"):
        tasks = tasks[:3] + tuple(AxisTask(TaskKind.FLAT_RANGE, lower=-.5, upper=.5,
            instantaneous_activity=.4, ema_nominal_action=e) for e in (.2, .5, .9))
        if profile == "legacy_release":
            settings = replace(settings, rotation_weight=3., release_loss_weight=.7)
    else:
        step = None
    if profile == "legacy_pose":
        settings = ObjectiveSettings.reference_defaults()
        tasks = tuple(AxisTask(TaskKind.SPECIFIC) for _ in range(6))
    if profile == "sigma":
        settings = ObjectiveSettings.delta_q_squared_sigma_min()
    old_cls, candidate_cls = TaskObjective, archived_objective_class()
    args = (controller.kinematics, target, np.ones(6, bool), MotionState(q0, q0, q0), settings, tasks)
    kwargs = dict(dynamic_tolerance_penalty=True, rotation_release_step=step)
    old, new = old_cls(*args, **kwargs), candidate_cls(*args, **kwargs)
    rng = np.random.default_rng(42)
    probes = np.clip(q0 + rng.uniform(-.08, .08, (12, len(q0))), h.joint_lower, h.joint_upper)
    for q in np.vstack((probes, probes[::-1])):
        assert old.evaluate(q, True) == new.evaluate(q, True)
        grad_args = (q, 1e-7, h.joint_lower, h.joint_upper)
        np.testing.assert_array_equal(old.gradient(*grad_args), new.gradient(*grad_args))
    if profile == "ema":
        q = probes[0]
        grad = new.gradient(q, 1e-7, h.joint_lower, h.joint_upper)
        numeric = []
        for j in range(len(q)):
            offset = np.zeros_like(q)
            offset[j] = 1e-6
            numeric.append((new.evaluate(q + offset) - new.evaluate(q - offset)) / 2e-6)
        np.testing.assert_allclose(grad, numeric, rtol=3e-6, atol=3e-8)


def test_baseline_context_restores_helper_methods_and_hashes():
    current = IpoptIK._prepare_single_step_nlp
    with baseline_methods(RECORD):
        assert IpoptIK._prepare_single_step_nlp is not current
        assert IpoptIK._prepare_single_step_nlp.__module__.endswith("controller")
    assert IpoptIK._prepare_single_step_nlp is current
