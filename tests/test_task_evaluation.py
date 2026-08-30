"""Task success, collision policy, and failed-attempt retry checks."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import mujoco
import numpy as np

from tasktol.data.collector import CollectionConfig, collect_batch
from tasktol.tasks.evaluation import (
    BallToPlateEvaluator,
    BlockToPlateEvaluator,
    CollisionEvent,
)
from tasktol.tasks.registry import create_task_evaluator, registered_tasks
from tasktol.simulation.loader import load_scene_model


def _body(model: mujoco.MjModel, name: str) -> int:
    return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))


def test_contact_policy_records_table_and_self_collision_categories() -> None:
    model = load_scene_model("Blocks")
    evaluator = BlockToPlateEvaluator(model)
    target = _body(model, "teleop_tall_block")
    assert evaluator.contacts.collision_category(_body(model, "left_finger"), target) is None
    assert evaluator.contacts.collision_category(_body(model, "right_finger"), target) is None
    assert evaluator.contacts.collision_category(_body(model, "hand"), target) is None
    assert evaluator.contacts.collision_category(
        _body(model, "left_finger"), _body(model, "teleop_plate"),
    ) is None
    assert evaluator.contacts.collision_category(
        target, _body(model, "teleop_ball"),
    ) is None
    assert evaluator.contacts.collision_category(
        _body(model, "hand"), _body(model, "work_surface"),
    ) == "robot_table_collision"
    assert evaluator.contacts.collision_category(
        _body(model, "link3"), _body(model, "link7"),
    ) == "robot_self_collision"
    assert np.isclose(evaluator.contacts.penetration_tolerance_m, 0.003)
    assert ("Blocks", "Blue block -> plate") in registered_tasks()
    assert isinstance(
        create_task_evaluator("Blocks", "Blue block -> plate", model),
        BlockToPlateEvaluator,
    )


def test_only_robot_self_collision_aborts_and_table_contact_does_not() -> None:
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    evaluator = BlockToPlateEvaluator(model, data)
    evaluator.contacts.collision = CollisionEvent(
        frame_index=0,
        time_s=0.01,
        body_a="hand",
        body_b="work_surface",
        geom_a="hand_collision",
        geom_b="work_surface_geom",
        category="robot_table_collision",
    )
    assert evaluator.should_abort is False

    evaluator = BlockToPlateEvaluator(model, data)
    evaluator.contacts.collision = CollisionEvent(
        frame_index=0,
        time_s=0.01,
        body_a="link3",
        body_b="link7",
        geom_a="link3_collision",
        geom_b="link7_collision",
        category="robot_self_collision",
    )
    assert evaluator.should_abort is True

    evaluator = BlockToPlateEvaluator(model, data)

    cylinder = _body(model, "teleop_cylinder")
    joint_id = int(model.body_jntadr[cylinder])
    qpos_address = int(model.jnt_qposadr[joint_id])
    half_angle = np.pi / 4.0
    data.qpos[qpos_address + 3:qpos_address + 7] = (
        np.cos(half_angle), np.sin(half_angle), 0.0, 0.0,
    )
    mujoco.mj_forward(model, data)
    evaluator.observe_frame(data, False, frame_index=1, time_s=0.1)
    assert evaluator.should_abort is False
    result = evaluator.result(executor_finished=True)
    assert result["success"] is False
    assert result["termination_reason"] == "placement_failed"
    assert result["collision"] is None


def test_target_orientation_is_not_an_independent_success_gate() -> None:
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    evaluator = BlockToPlateEvaluator(model, data)
    target = _body(model, "teleop_tall_block")
    joint_id = int(model.body_jntadr[target])
    qpos_address = int(model.jnt_qposadr[joint_id])
    half_angle = np.pi / 4.0
    data.qpos[qpos_address + 3:qpos_address + 7] = (
        np.cos(half_angle), np.sin(half_angle), 0.0, 0.0,
    )
    mujoco.mj_forward(model, data)

    evaluator.observe_frame(data, False, frame_index=1, time_s=0.1)
    result = evaluator.result(executor_finished=True)
    assert evaluator.should_abort is False
    assert result["success"] is False
    assert "target_upright" not in result["final_conditions"]


def test_ball_uses_high_friction_without_stability_requirement() -> None:
    model = load_scene_model("Blocks")
    evaluator = BallToPlateEvaluator(model)
    assert evaluator.require_target_upright is False
    assert evaluator.require_stability is False
    assert evaluator.allow_lift_inferred_grasp is True

    plate = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "teleop_plate_top",
    )
    ball = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "teleop_ball_geom",
    )
    np.testing.assert_allclose(model.geom_friction[plate], (1.6, 0.005, 0.0002))
    np.testing.assert_allclose(model.geom_friction[ball], (1.8, 0.005, 0.0005))
    assert int(model.geom_condim[plate]) == 6
    assert int(model.geom_condim[ball]) == 6


def test_failed_attempt_is_archived_and_replaced() -> None:
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        output = Path(temporary) / "dataset"
        calls = 0

        def fake_episode(
            config, episode_index, seed, instruction_index, instruction, progress=None,
        ):
            nonlocal calls
            calls += 1
            episode_dir = config.output_dir / f"episode_{episode_index:04d}_seed_{seed}"
            episode_dir.mkdir(parents=True)
            (episode_dir / "trajectory.json").write_text(
                json.dumps({"episode": {"result": {"success": calls > 1}}}),
                encoding="utf-8",
            )
            return {
                "episode_index": episode_index,
                "seed": seed,
                "path": episode_dir.name,
                "frames": 1,
                "instruction_index": instruction_index,
                "instruction": instruction,
                "success": calls > 1,
                "termination_reason": "success" if calls > 1 else "placement_failed",
            }

        with patch("tasktol.data.collector._collect_episode", side_effect=fake_episode):
            manifest_path = collect_batch(CollectionConfig(
                batch_size=1, output_dir=output, maximum_attempts=2,
            ))

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        failures = json.loads(
            (output / "failed_episodes" / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["episode_count"] == 1
        assert manifest["last_operation"]["total_attempts"] == 2
        assert manifest["episodes"][0]["seed"] != -1
        assert failures["failure_count"] == 1
        assert failures["failures"][0]["seed"] == -1
        assert (output / failures["failures"][0]["path"] / "trajectory.json").exists()


if __name__ == "__main__":
    test_contact_policy_only_prohibits_robot_table_and_self_collision()
    test_only_robot_safety_collision_aborts_and_toppling_does_not()
    test_target_orientation_is_not_an_independent_success_gate()
    test_ball_uses_high_friction_without_stability_requirement()
    test_failed_attempt_is_archived_and_replaced()
    print("Task evaluation and retry checks passed")
