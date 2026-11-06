from __future__ import annotations

import ast
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tasktol.control.joint_tracker import JointReferenceTracker
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.preset_runtime import PresetSimulationBackend
from tasktol.simulation.robot import configure_contact_solver, ee_pose, find_handles, set_home
from tasktol.simulation.robots import ROBOT_CHOICES, get_robot_spec


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_PATH = PROJECT_ROOT / "tasktol/simulation/preset_runtime.py"
PRODUCTION_PATHS = (
    PROJECT_ROOT / "tasktol/teleop/app.py",
    PROJECT_ROOT / "tasktol/counterfactual/runner.py",
    PROJECT_ROOT / "tasktol/data/collector.py",
    PROJECT_ROOT / "tasktol/benchmark/environment.py",
)


def _calls(path: Path) -> list[ast.Call]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call)]


def test_only_canonical_backend_steps_mujoco_and_updates_tracker() -> None:
    backend_calls = _calls(BACKEND_PATH)
    assert any(
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "mujoco"
        and call.func.attr == "mj_step"
        for call in backend_calls
    )
    for path in PRODUCTION_PATHS:
        for call in _calls(path):
            if not isinstance(call.func, ast.Attribute):
                continue
            assert call.func.attr != "mj_step", path
            assert not (
                call.func.attr == "update"
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id in {"joint_tracker", "tracker"}
            ), path


def test_every_production_entry_uses_the_single_backend_interface() -> None:
    for path in PRODUCTION_PATHS:
        source = path.read_text(encoding="utf-8")
        assert "PresetSimulationBackend" in source, path
        assert "teleop.runtime" not in source, path
        assert "observe_manipulation_phase(" in source, path
        assert "scripted_manipulation_phase" not in source, path
        assert "phase_override=" not in source, path

    assert not (PROJECT_ROOT / "tasktol/teleop/runtime.py").exists()


@pytest.mark.parametrize("adapter", ("offline_observation_runner", "preset_handoff_runner"))
def test_preset_and_model_actions_use_observed_phases_and_same_cycle_tolerance(
    monkeypatch, tmp_path, adapter,
) -> None:
    """Misleading plan labels cannot bypass closing/opening protection."""
    from importlib import import_module
    from types import SimpleNamespace

    from tasktol.benchmark.environment import BenchmarkEnvironmentConfig, MuJoCoVLABenchmarkEnvironment
    from tasktol.benchmark.runner import BenchmarkCase
    from tasktol.policies.base import PolicyStep
    from tasktol.tasks.catalog import BLOCK_TO_PLATE_TASK
    from tasktol.tasks.planning.types import TaskAction
    from tasktol.tolerance.oracle import TOLERANCE_MODE_POLICY_PREDICTED

    # Opening at the end becomes Pre-grasp after settling, with no knowledge
    # of whether the action stream will contain another grasp.
    samples = (
        (False, .040, "pregrasp"),
        (True, .040, "grasp"),
        (True, .030, "grasp"),
        (True, .030, "grasp"),
        (True, .030, "postgrasp"),
        (True, .025, "postgrasp"),  # Stable phases latch as in model rollout.
        (False, .025, "release"),
        (False, .040, "release"),
        (False, .040, "release"),
        (False, .040, "pregrasp"),
        (True, .040, "grasp"),     # A second cycle uses the same detector.
    )
    actions = tuple(TaskAction(
        np.array((0., 0., 0., 0., 0., 0., 1. if closed else -1.)),
        "Lift object" if closed else "Release object",
        "",
    ) for closed, _, _ in samples)
    module = import_module(f"tasktol.benchmark.{adapter}")
    monkeypatch.setattr(module, "PresetTaskExecutor", lambda *args: SimpleNamespace(
        start=lambda *args, **kwargs: None, actions=actions,
    ))
    environment = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=tmp_path / "episode", width=64, height=48,
        record_media=False, write_rollout=False, terminate_on_evaluation=False,
        tolerance_mode=TOLERANCE_MODE_POLICY_PREDICTED,
    ))
    monkeypatch.setattr(environment, "_prepare_task_tolerance_ground_truth", lambda **kwargs: None)
    try:
        environment.reset(BenchmarkCase(
            scene="Blocks", task=BLOCK_TO_PLATE_TASK, seed=-1,
            instruction="Hold the arm still", maximum_steps=len(samples), replan_steps=1,
        ))
        steps = module._preset_actions(environment, BLOCK_TO_PLATE_TASK, "Blocks")
        assert len(steps) == len(samples)
        handles, data = environment.handles, environment.data
        backend = environment.simulation_backend
        for step, (closed, finger, expected) in zip(steps, samples, strict=True):
            data.qpos[handles.finger_qpos_ids] = finger
            mujoco.mj_forward(environment.model, data)
            environment.step(PolicyStep(step.action, rotation_tolerance_rad=np.full(6, .1)))
            frame = environment._frames[-1]
            assert frame["phase"] == expected
            strict = expected in ("grasp", "release")
            assert int(environment._rotational_tolerance.active_stage) == (
                0 if expected == "pregrasp" else 1 if expected == "grasp"
                else 2 if expected == "postgrasp" else 3
            )
            np.testing.assert_array_equal(frame["tolerance"]["ranged_axes"], [not strict] * 3)
        assert backend.phase_classifier.subtask_index == 1
        backend.reset_manipulation_phase()
        data.qpos[handles.finger_qpos_ids] = .040
        observation = backend.observe_manipulation_phase(False)
        assert observation.phase.key == "pregrasp"
        assert observation.subtask_index == 0
    finally:
        environment.close()


@pytest.mark.parametrize("robot_uid", ROBOT_CHOICES)
def test_backend_holds_stationary_pose_without_gravity_sag(robot_uid: str) -> None:
    model = load_scene_model("Geometry Region - Lying Cylinder", robot_uid)
    configure_contact_solver(model, 0.001)
    handles = find_handles(model, get_robot_spec(robot_uid))
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    initial_position, _ = ee_pose(data, handles)
    reference = data.qpos[handles.qpos_ids].copy()
    backend = PresetSimulationBackend(model, data, handles)
    tracker = JointReferenceTracker(handles.spec.arm_dof)
    command = reference.copy()
    gripper_ctrl = handles.spec.gripper_open_ctrl
    for frame_index in range(20):
        interval = backend.run_control_interval(
            tracker=tracker,
            joint_command=command,
            joint_target=reference,
            gripper_ctrl=gripper_ctrl,
            gripper_closed=False,
            gripper_speed=255.0,
            speed_scale=1.0,
            physics_steps=100,
            frame_index=frame_index,
        )
        command, gripper_ctrl = interval.joint_command, interval.gripper_ctrl
        assert not interval.aborted
    actual_position, _ = ee_pose(data, handles)
    assert np.linalg.norm(actual_position - initial_position) < 0.0005
    assert np.max(np.abs(data.qpos[handles.qpos_ids] - reference)) < np.radians(0.1)


def test_bias_feedforward_preserves_non_arm_applied_forces(monkeypatch) -> None:
    model = load_scene_model("Geometry Region - Lying Cylinder", "panda")
    handles = find_handles(model)
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    reference = data.qpos[handles.qpos_ids].copy()
    data.qfrc_applied[:] = 0.123
    expected_bias = data.qfrc_bias[handles.dof_ids].copy()
    non_arm = np.ones(model.nv, dtype=bool)
    non_arm[handles.dof_ids] = False
    observed = []
    real_step = mujoco.mj_step

    def observe_step(model, data):
        observed.append(data.qfrc_applied.copy())
        real_step(model, data)

    monkeypatch.setattr(mujoco, "mj_step", observe_step)
    backend = PresetSimulationBackend(model, data, handles)
    backend.step_physics(
        tracker=JointReferenceTracker(handles.spec.arm_dof),
        joint_command=reference,
        interpolation_start=reference,
        joint_target=reference,
        interpolation_elapsed=0.0,
        gripper_ctrl=handles.spec.gripper_open_ctrl,
        gripper_closed=False,
        gripper_speed=255.0,
        speed_scale=1.0,
    )
    assert len(observed) == 1
    np.testing.assert_allclose(observed[0][handles.dof_ids], expected_bias)
    np.testing.assert_array_equal(observed[0][non_arm], 0.123)
