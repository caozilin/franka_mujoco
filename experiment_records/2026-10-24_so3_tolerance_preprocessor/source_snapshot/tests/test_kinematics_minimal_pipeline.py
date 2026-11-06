from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tasktol.control.ipopt import IpoptIK, IpoptSettings
from tasktol.control.pose import TargetPose
from tasktol.control.task_space import objective as objective_module
from tasktol.control.task_space.conditioning import (
    conditioning_activation, conditioning_penalty, conditioning_region,
)
from tasktol.control.task_space.kinematics import KinematicState, RobotKinematics
from tasktol.control.task_space.objective import MotionState, ObjectiveSettings, TaskObjective
from tasktol.control.task_space.types import AxisTask, TaskKind
from tasktol.geometry import rotation_matrix
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.robots import get_robot_spec
from tasktol.tolerance.release_state import RotationReleaseState


def full_forward_state(model, handles, q, manip, links):
    data = mujoco.MjData(model)
    data.qpos[handles.qpos_ids] = q
    mujoco.mj_forward(model, data)
    rotation = data.site_xmat[handles.ee_site_id].reshape(3, 3) @ handles.ee_rotation_offset
    jp = np.zeros((3, model.nv))
    jr = np.zeros_like(jp)
    mujoco.mj_jacSite(model, data, jp, jr, handles.ee_site_id)
    base = np.vstack((jp[:, handles.dof_ids], jr[:, handles.dof_ids]))
    return KinematicState(
        data.site_xpos[handles.ee_site_id].copy(), rotation,
        np.vstack((jp[:, handles.dof_ids], rotation.T @ jr[:, handles.dof_ids])),
        float(np.sqrt(np.clip(np.linalg.det(base @ base.T), 0., 1.))) if manip else None,
        data.xpos[handles.link_body_ids].copy() if links else None,
    )


@pytest.mark.parametrize("robot", ("panda", "xarm7", "ur5e"))
@pytest.mark.parametrize("scene", ("Blocks", "Geometry Plate - Upright Box"))
def test_minimal_pipeline_matches_full_forward_and_preserves_returned_states(robot, scene):
    model = load_scene_model(scene, robot)
    handles = find_handles(model, get_robot_spec(robot))
    kin = RobotKinematics(model, handles)
    rng = np.random.default_rng(20261024)
    probes = np.vstack((handles.joint_lower, handles.joint_upper,
        (handles.joint_lower + handles.joint_upper) / 2.,
        rng.uniform(handles.joint_lower, handles.joint_upper, (32, handles.spec.arm_dof))))
    for index, q in enumerate(probes):
        manip, links = bool(index % 2), bool((index // 2) % 2)
        expected = full_forward_state(model, handles, q, manip, links)
        with patch("mujoco.mj_forward", side_effect=AssertionError("Full dynamics in FK")):
            actual = kin.evaluate(q, include_manipulability=manip, include_link_points=links)
            saved = {name: value.copy() if isinstance(value, np.ndarray) else value
                     for name, value in vars(actual).items()}
            kin.evaluate(probes[(index + 1) % len(probes)])
        for name, value in vars(expected).items():
            if value is None:
                assert getattr(actual, name) is None
            else:
                np.testing.assert_array_equal(getattr(actual, name), value)
            np.testing.assert_equal(getattr(actual, name), saved[name])


def test_reused_work_buffers_are_private_to_each_kinematics_instance():
    model = load_scene_model("Blocks", "panda")
    handles = find_handles(model)
    first, second = RobotKinematics(model, handles), RobotKinematics(model, handles)
    assert not np.shares_memory(first._jac_pos, second._jac_pos)
    assert not np.shares_memory(first._jac_rot, second._jac_rot)


def test_tool_rotation_offset_and_controller_fork_keep_independent_scratch():
    model = load_scene_model("Blocks", "panda")
    handles = replace(find_handles(model), ee_rotation_offset=rotation_matrix(np.array((.1, -.2, .3))))
    q = (handles.joint_lower + handles.joint_upper) / 2.
    controller = IpoptIK(model, handles)
    fork = controller.fork()
    actual = controller.kinematics.evaluate(q)
    expected = full_forward_state(model, handles, q, True, True)
    np.testing.assert_array_equal(actual.rotation, expected.rotation)
    np.testing.assert_array_equal(actual.jacobian, expected.jacobian)
    assert not np.shares_memory(controller.kinematics._jac_pos, fork.kinematics._jac_pos)
    fork.kinematics.evaluate(q + .01)
    np.testing.assert_array_equal(actual.jacobian, expected.jacobian)


@pytest.mark.parametrize("ema_weight", (0., 1., 10., 100.))
def test_active_ema_cost_and_gradient_match_full_forward(ema_weight):
    model = load_scene_model("Blocks", "panda")
    handles = find_handles(model)
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    q0 = data.qpos[handles.qpos_ids].copy()
    position, rotation = ee_pose(data, handles)
    release = RotationReleaseState()
    release.begin_stage("pre", optimized_rotation=rotation, nominal_rotation=rotation)
    step = release.prepare_cycle(rotation, np.eye(3), np.ones(3, bool),
                                 -np.full(3, .5), np.full(3, .5))
    tasks = tuple([AxisTask(TaskKind.FREE)] * 3 + [
        AxisTask(TaskKind.FLAT_RANGE, lower=-.5, upper=.5, ema_nominal_action=e)
        for e in (.2, .5, .9)])
    settings = ObjectiveSettings.delta_q_squared_conditioning_safeguard(
        ema_release_loss_weight=ema_weight)

    class FullKinematics(RobotKinematics):
        def evaluate(self, q, *, include_manipulability=True, include_link_points=True):
            return full_forward_state(self.model, self.handles, q,
                                      include_manipulability, include_link_points)

    def objective(kin):
        return TaskObjective(kin, TargetPose(position, rotation), np.ones(6, bool),
            MotionState(q0, q0, q0), settings, tasks,
            dynamic_tolerance_penalty=True, rotation_release_step=step)

    old, new = objective(FullKinematics(model, handles)), objective(RobotKinematics(model, handles))
    q = q0 + np.array((.01, -.02, .01, .015, -.01, .005, .01))
    old_cost, old_parts = old.evaluate(q, include_breakdown=True)
    new_cost, new_parts = new.evaluate(q, include_breakdown=True)
    assert old_cost == new_cost
    assert old_parts == new_parts
    if ema_weight:
        assert sum(v for k, v in new_parts.items() if k.endswith("_ema_release")) > 0.
    args = (q, 1e-7, handles.joint_lower, handles.joint_upper)
    gradient = new.gradient(*args)
    np.testing.assert_array_equal(gradient, old.gradient(*args))
    numerical = np.empty_like(q)
    for joint in range(q.size):
        delta = np.zeros_like(q)
        delta[joint] = 1e-6
        numerical[joint] = (new.evaluate(q + delta) - new.evaluate(q - delta)) / 2e-6
    np.testing.assert_allclose(gradient, numerical, rtol=2e-6, atol=2e-8)


def test_published_conditioning_diagnostics_share_one_metric_evaluation(monkeypatch):
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    controller = IpoptIK(model, handles, IpoptSettings(max_cpu_time_s=1.))
    original = objective_module.conditioning_metrics
    calls = []

    def observe(*args, **kwargs):
        metrics = original(*args, **kwargs)
        calls.append(metrics)
        return metrics

    monkeypatch.setattr(objective_module, "conditioning_metrics", observe)
    _, diagnostics = controller.solve(data, TargetPose(*ee_pose(data, handles)), np.ones(6, bool))
    assert diagnostics.feasible
    assert len(calls) == 1
    config = controller.objective_settings.conditioning
    assert diagnostics.conditioning_penalty == conditioning_penalty(calls[0], config)
    assert diagnostics.conditioning_activation == conditioning_activation(calls[0], config)
    assert diagnostics.conditioning_region == conditioning_region(calls[0], config)
