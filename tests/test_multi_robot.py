"""Smoke checks for the shared Panda, xArm7 and UR5e simulation contract."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.control.dls import NullspaceIK, TargetPose
from tasktol.control.ranged_ik import RangedIK
from tasktol.geometry import continuous_rotation_vector, rotation_vector
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_gripper_fully_open, set_home
from tasktol.simulation.robots import (
    DATASET_JOINT_STATE_DIMENSION,
    ROBOT_CHOICES,
    dataset_joint_state,
    get_robot_spec,
)
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import BLOCK_TO_PLATE_TASK
from tasktol.tasks.phases import PhaseClassifier
from tasktol.tasks.planning.pick_place import GripperVerticalEnvelope
from tasktol.tasks.planning.presets import PresetTaskExecutor


def test_shared_grasp_solver_guarantees_all_robot_envelopes() -> None:
    """Closed poses retain table, palm and contact clearance for every tool."""
    for robot_uid in ROBOT_CHOICES:
        spec = get_robot_spec(robot_uid)
        envelope = GripperVerticalEnvelope(
            spec.gripper_base_above_ee_m,
            spec.gripper_contact_upper_above_ee_m,
            spec.gripper_open_finger_bottom_z_offset_m,
            spec.gripper_closed_finger_bottom_z_offset_m,
            spec.gripper_finger_contact_height_m,
        )
        for half_extent in (0.017, 0.023, 0.0335, 0.045):
            offset = envelope.safe_tabletop_center_offset(half_extent)
            lowest_finger = offset - max(
                envelope.open_finger_bottom_z_offset_m,
                envelope.closed_finger_bottom_z_offset_m,
            )
            palm_bottom = offset + envelope.base_above_ee_m
            contact_bottom = (
                offset - envelope.closed_finger_bottom_z_offset_m
            )
            contact_top = offset + envelope.contact_upper_above_ee_m

            assert lowest_finger >= -half_extent + 0.015 - 1e-12
            assert palm_bottom >= half_extent + 0.015 - 1e-12
            assert contact_bottom <= half_extent - 0.002 + 1e-12
            assert contact_top >= -half_extent + 0.002 - 1e-12


def test_grasp_depth_rules_follow_fingertip_morphology() -> None:
    envelopes = {
        robot_uid: GripperVerticalEnvelope(
            (spec := get_robot_spec(robot_uid)).gripper_base_above_ee_m,
            spec.gripper_contact_upper_above_ee_m,
            spec.gripper_open_finger_bottom_z_offset_m,
            spec.gripper_closed_finger_bottom_z_offset_m,
            spec.gripper_finger_contact_height_m,
        )
        for robot_uid in ROBOT_CHOICES
    }

    radius = 0.030
    assert envelopes["panda"].sphere_center_offset(radius) > 0.0
    assert np.isclose(envelopes["xarm7"].sphere_center_offset(radius), 0.0)
    assert 0.0 <= envelopes["ur5e"].sphere_center_offset(radius) <= 0.003

    tall_half_extent = 0.045
    for robot_uid in ("xarm7", "ur5e"):
        envelope = envelopes[robot_uid]
        offset = envelope.upper_box_center_offset(tall_half_extent)
        # At closure the tapered fingertip ends in the object's upper half.
        assert offset >= (
            envelope.closed_finger_bottom_z_offset_m
            + 0.5 * tall_half_extent
            - 1e-12
        )


def test_closure_drop_is_calibrated_per_gripper() -> None:
    drops = {}
    for robot_uid in ROBOT_CHOICES:
        spec = get_robot_spec(robot_uid)
        drops[robot_uid] = GripperVerticalEnvelope(
            spec.gripper_base_above_ee_m,
            spec.gripper_contact_upper_above_ee_m,
            spec.gripper_open_finger_bottom_z_offset_m,
            spec.gripper_closed_finger_bottom_z_offset_m,
            spec.gripper_finger_contact_height_m,
        ).closure_fingertip_drop_m()

    assert drops["panda"] == 0.0
    assert np.isclose(drops["xarm7"], 0.012361)
    assert np.isclose(drops["ur5e"], 0.013298)


def run_checks() -> None:
    for robot_uid in ROBOT_CHOICES:
        spec = get_robot_spec(robot_uid)
        model = load_scene_model("Blocks", robot_uid)
        handles = find_handles(model, spec)
        data = mujoco.MjData(model)
        set_home(model, data, handles)
        set_gripper_fully_open(model, data, handles)
        SceneManager(model, loaded_scene="Blocks").activate(data, "Blocks")
        mujoco.mj_forward(model, data)

        assert handles.qpos_ids.shape == (spec.arm_dof,)
        assert np.allclose(data.qpos[handles.qpos_ids], spec.home_q)
        pedestal_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "robot_raised_pedestal",
        )
        plate_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "robot_mounting_plate",
        )
        np.testing.assert_allclose(
            data.xpos[pedestal_id, :2], spec.base_position_m[:2], atol=1e-10,
        )
        plate_top = (
            data.geom_xpos[plate_id, 2] + model.geom_size[plate_id, 2]
        )
        np.testing.assert_allclose(
            plate_top, spec.base_position_m[2], atol=1e-10,
        )
        table_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "work_surface",
        )
        np.testing.assert_allclose(
            model.body_pos[table_id],
            np.array((0.49, 0.0, 0.65)) + spec.table_offset_m,
            atol=1e-10,
        )
        block_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "teleop_tall_block",
        )
        np.testing.assert_allclose(
            data.xpos[block_id, :2],
            np.array((0.555, 0.096)) + spec.table_offset_m[:2],
            atol=1e-10,
        )
        serialized_q = dataset_joint_state(data.qpos[handles.qpos_ids], spec)
        assert serialized_q.shape == (DATASET_JOINT_STATE_DIMENSION,)
        np.testing.assert_allclose(serialized_q[:spec.arm_dof], spec.home_q)
        np.testing.assert_allclose(serialized_q[spec.arm_dof:], 0.0)
        assert PhaseClassifier(model, handles).finger_positions(data).shape == (2,)
        position, rotation = ee_pose(data, handles)
        home_reference = rotation_vector(rotation)
        np.testing.assert_allclose(
            continuous_rotation_vector(rotation, home_reference),
            home_reference,
            atol=1e-10,
        )
        target = TargetPose(position, rotation)
        assert NullspaceIK(model, handles).solve(data, target, np.ones(6))[0].shape == (
            spec.arm_dof,
        )
        assert RangedIK(model, handles).solve(data, target, np.ones(6))[0].shape == (
            spec.arm_dof,
        )

        planner = PresetTaskExecutor(model, handles)
        planner.start(
            BLOCK_TO_PLATE_TASK, "Blocks", data, position, rotation,
        )
        assert planner.frames
        assert mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_camera",
        ) >= 0

    print("Three-robot simulation and planning checks passed")


if __name__ == "__main__":
    run_checks()
