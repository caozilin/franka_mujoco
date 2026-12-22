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
from tasktol.tasks.evaluation.predicates import (
    ROBOT_TABLE_CLEARANCE_M,
    RobotSafetyMonitor,
    RobotTableClearanceRecorder,
)
from tasktol.tasks.registry import create_task_evaluator, registered_tasks
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import find_handles, set_home
from tasktol.simulation.robots import get_robot_spec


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
    assert not hasattr(evaluator.contacts, "penetration_tolerance_m")
    assert ("Blocks", "Blue block -> plate") in registered_tasks()
    assert isinstance(
        create_task_evaluator("Blocks", "Blue block -> plate", model),
        BlockToPlateEvaluator,
    )


def test_table_and_robot_self_collisions_abort() -> None:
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
    assert evaluator.should_abort is True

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


def test_robot_table_clearance_uses_collision_geometry() -> None:
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    recorder = RobotTableClearanceRecorder(model)

    clearance = recorder.sample(data, phase="pregrasp", frame_index=3)
    summary = recorder.summary()

    assert clearance > 0.0
    assert summary["distribution"]["samples"] == 1
    assert summary["minimum"]["distance_m"] == clearance
    assert summary["minimum"]["phase"] == "pregrasp"
    assert summary["minimum"]["frame_index"] == 3
    assert summary["minimum"]["robot_body"].startswith("link")
    assert summary["minimum"]["table_body"] == "work_surface"


def test_robot_table_clearance_below_five_millimetres_only_aborts_when_enabled() -> None:
    for robot_uid in ("panda", "xarm7", "ur5e"):
        model = load_scene_model("Blocks", robot_uid)
        data = mujoco.MjData(model)
        set_home(model, data, find_handles(model, get_robot_spec(robot_uid)))
        mujoco.mj_forward(model, data)
        monitor = RobotSafetyMonitor(model)
        initial, robot_geom, table_geom = monitor.table_clearance.minimum(data)
        fromto = np.empty(6)
        measured = mujoco.mj_geomDistance(
            model, data, robot_geom, table_geom, 2.0, fromto,
        )
        assert np.isclose(measured, initial)
        table = _body(model, "work_surface")
        model.body_pos[table] += (
            fromto[:3] - fromto[3:]
        ) * ((initial - 0.004) / initial)
        mujoco.mj_forward(model, data)

        monitor.observe(data, frame_index=7, time_s=0.25)
        assert monitor.collision is None

        annotation_monitor = RobotSafetyMonitor(
            model, clearance_threshold_m=ROBOT_TABLE_CLEARANCE_M,
        )
        annotation_monitor.observe(data, frame_index=7, time_s=0.25)

        assert annotation_monitor.collision is not None
        assert annotation_monitor.collision.category == "robot_table_collision"
        assert annotation_monitor.collision.clearance_m is not None
        assert annotation_monitor.collision.clearance_m < ROBOT_TABLE_CLEARANCE_M
        assert (
            annotation_monitor.collision.clearance_threshold_m
            == ROBOT_TABLE_CLEARANCE_M
        )
        assert annotation_monitor.collision.penetration_m == 0.0


def test_default_robot_table_rule_still_aborts_on_contact() -> None:
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    set_home(model, data, find_handles(model, get_robot_spec("panda")))
    mujoco.mj_forward(model, data)
    monitor = RobotSafetyMonitor(model)
    # Move the table into a dynamic finger, not the world-fixed robot base.
    # MuJoCo does not generate native contacts between two world-fixed bodies.
    candidates = []
    for robot_geom in monitor.table_clearance.robot_geoms:
        if int(model.geom_bodyid[robot_geom]) not in monitor.finger_bodies:
            continue
        for table_geom in monitor.table_clearance.table_geoms:
            distance = mujoco.mj_geomDistance(model, data, robot_geom, table_geom, 2.0, None)
            if distance > 0.0:
                candidates.append((distance, robot_geom, table_geom))
    initial, robot_geom, table_geom = min(candidates)
    fromto = np.empty(6)
    mujoco.mj_geomDistance(
        model, data, robot_geom, table_geom, 2.0, fromto,
    )
    table = _body(model, "work_surface")
    model.body_pos[table] += (
        fromto[:3] - fromto[3:]
    ) * ((initial + 0.001) / initial)
    mujoco.mj_forward(model, data)
    mujoco.mj_collision(model, data)

    monitor.observe(data, frame_index=8, time_s=0.3)

    assert monitor.collision is not None
    assert monitor.collision.category == "robot_table_collision"
    assert monitor.collision.clearance_threshold_m == 0.0


def test_contact_only_monitor_never_uses_distance_queries() -> None:
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    set_home(model, data, find_handles(model, get_robot_spec("panda")))
    mujoco.mj_forward(model, data)
    monitor = RobotSafetyMonitor(model)
    with patch.object(monitor.table_clearance, "minimum", side_effect=AssertionError("not contact")):
        monitor.observe(data, frame_index=58, time_s=6.867)
    assert monitor.collision is None


def test_clearance_rejects_zero_distance_and_zero_witnesses_for_separated_geoms() -> None:
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    set_home(model, data, find_handles(model, get_robot_spec("panda")))
    mujoco.mj_forward(model, data)
    recorder = RobotTableClearanceRecorder(model)
    expected, _, _ = recorder.minimum(data)
    bad_geom = next(g for g in recorder.robot_geoms
                    if int(model.geom_bodyid[g]) == _body(model, "link5"))
    real_distance = mujoco.mj_geomDistance

    def query(model_arg, data_arg, g1, g2, limit, fromto):
        if g1 == bad_geom:
            fromto[:] = 0.0
            return 0.0
        return real_distance(model_arg, data_arg, g1, g2, limit, fromto)

    with patch("tasktol.tasks.evaluation.predicates.contact.mujoco.mj_geomDistance", side_effect=query):
        actual, robot_geom, _ = recorder.minimum(data)
    assert actual > 0.005
    assert np.isclose(actual, expected)
    assert robot_geom != bad_geom
    assert recorder._invalid_pair_queries > 0


def test_clearance_recovers_invalid_mesh_distance_from_top_face() -> None:
    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <asset><mesh name="finger" vertex="0 0 0 .02 0 0 0 .02 0 0 0 .02"/></asset>
          <worldbody>
            <body name="link0" pos="0 0 .054"><geom type="mesh" mesh="finger"/></body>
            <body name="work_surface"><geom type="box" pos="0 0 -.05" size="1 1 .05"/></body>
          </worldbody>
        </mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    recorder = RobotTableClearanceRecorder(model)

    def contradictory_distance(model, data, robot, table, limit, fromto):
        fromto[:] = [0.0, 0.0, 0.13, 0.0, 0.0, 0.0]
        return 0.0

    with patch.object(mujoco, "mj_geomDistance", side_effect=contradictory_distance):
        actual = recorder.sample(data, phase="postgrasp", frame_index=98)
    assert np.isclose(actual, 0.054)
    assert recorder.summary()["minimum"]["distance_kind"] == "tabletop_face"
    assert recorder.summary()["tabletop_face_fallbacks"] == 1


def test_clearance_outside_top_face_reports_a_conservative_bound() -> None:
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body name="link0" pos="1.03 0 .05"><geom type="box" size=".01 .01 .01"/></body>
          <body name="work_surface"><geom type="box" pos="0 0 -.05" size="1 1 .05"/></body>
        </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    recorder = RobotTableClearanceRecorder(model)
    with patch.object(mujoco, "mj_geomDistance", return_value=float("nan")):
        actual = recorder.sample(data, phase="postgrasp", frame_index=98)
    assert np.isclose(actual, np.hypot(.02, .04))
    assert recorder.summary()["minimum"]["distance_kind"] == "aabb_lower_bound"
    assert recorder.summary()["aabb_bound_fallbacks"] == 1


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
