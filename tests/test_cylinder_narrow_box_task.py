"""Matched lying-cylinder placement in narrow wooden boxes."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)
from tasktol.benchmark.environment import (
    BenchmarkEnvironmentConfig,
    MuJoCoVLABenchmarkEnvironment,
)
from tasktol.benchmark.runner import BenchmarkCase, BenchmarkRunner
from tasktol.data.task_sets import training_tasks
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.scenes import (
    CYLINDER_TO_NARROW_BOX_SCENE,
    SceneManager,
)
from tasktol.tasks.catalog import CYLINDER_TO_NARROW_BOX_TASK
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.registry import create_task_evaluator, registered_tasks
from tasktol.tolerance.annotations import static_stage_rotation_masks


SCENE = CYLINDER_TO_NARROW_BOX_SCENE
TASK = CYLINDER_TO_NARROW_BOX_TASK
SPECS = {
    "large": ((0.100, 0.060), (0.170, 0.090)),
    "medium": ((0.090, 0.050), (0.160, 0.080)),
    "small": ((0.080, 0.040), (0.150, 0.070)),
}


def _activated(variant_index: int = 0):
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.select_variant_index(variant_index)
    manager.activate(data, SCENE)
    return model, data, handles, manager


def test_three_cylinder_box_pairs_have_requested_dimensions_and_clearance() -> None:
    model = load_scene_model(SCENE, "panda")
    assert SceneManager._SEEDED_VARIANTS[SCENE] == (
        ("narrow_box_cylinder_small", "narrow_box_small"),
        ("narrow_box_cylinder_medium", "narrow_box_medium"),
        ("narrow_box_cylinder_large", "narrow_box_large"),
    )
    for size, (cylinder_size, box_size) in SPECS.items():
        cylinder = model.geom(f"narrow_box_cylinder_{size}_geom")
        collision = model.geom(f"narrow_box_cylinder_{size}_collision")
        bottom = model.geom(f"narrow_box_{size}_bottom")
        interior = model.site(f"narrow_box_{size}_interior_site")
        length = 2.0 * float(cylinder.size[1])
        diameter = 2.0 * float(cylinder.size[0])
        outer = 2.0 * bottom.size[:2]
        inner = 2.0 * interior.size[:2]
        np.testing.assert_allclose((length, diameter), cylinder_size)
        assert collision.type == mujoco.mjtGeom.mjGEOM_CAPSULE
        np.testing.assert_allclose(
            (
                2.0 * (collision.size[0] + collision.size[1]),
                2.0 * collision.size[0],
            ),
            cylinder_size,
        )
        assert collision.condim == 6
        assert collision.priority == 0
        np.testing.assert_allclose(
            collision.friction, (3.0, 0.05, 0.010),
        )
        np.testing.assert_allclose(outer, box_size)
        assert bottom.condim == 3
        assert bottom.priority == 1
        np.testing.assert_allclose(inner, np.asarray(box_size) - 0.020)
        np.testing.assert_allclose(
            inner - (length, diameter), (0.050, 0.010),
        )
        assert np.isclose(interior.pos[2], 0.007)
        for wall in ("left", "right", "front", "back"):
            geom = model.geom(f"narrow_box_{size}_wall_{wall}")
            assert np.isclose(2.0 * geom.size[2], 0.052)
            np.testing.assert_allclose(
                geom.friction, (0.05, 0.0001, 0.0001),
            )
        np.testing.assert_allclose(
            bottom.friction, (0.05, 0.0001, 0.0001),
        )


def test_scene_task_training_and_requested_masks_are_registered() -> None:
    assert PresetTaskExecutor.task_names(SCENE) == (TASK,)
    assert (SCENE, TASK) in registered_tasks()
    assert static_stage_rotation_masks(SCENE, TASK) == (
        (1, 1, 0), (1, 1, 0),
    )
    assert any(
        scene.scene_id == "cylinder_to_narrow_box"
        and scene.runtime_scene == SCENE
        and task.task_id == "cylinder_to_narrow_box"
        and task.runtime_task == TASK
        for scene, task in training_tasks()
    )


def test_seeded_layout_is_reproducible_and_covers_sizes_and_colors() -> None:
    model, data, _, manager = _activated()
    randomizer = ObjectLayoutRandomizer(model, manager)
    observations = []
    sizes = set()
    colors = set()
    for seed in range(48):
        layout = randomizer.apply(data, seed)
        cylinder = next(
            name for name in manager.active_body_names
            if name.startswith("narrow_box_cylinder_")
        )
        sizes.add(cylinder.rsplit("_", 1)[-1])
        geom_id = model.geom(f"{cylinder}_geom").id
        colors.add(tuple(np.round(model.geom_rgba[geom_id, :3], 2)))
        observations.append((
            seed,
            manager.active_body_names,
            tuple(
                (
                    placement.names,
                    tuple(np.round(placement.anchor_xy, 8)),
                    round(placement.yaw_rad, 8),
                )
                for placement in layout.placements
            ),
        ))
    assert sizes == set(SPECS)
    assert len(colors) == 6

    model2, data2, _, manager2 = _activated()
    randomizer2 = ObjectLayoutRandomizer(model2, manager2)
    repeated = []
    for seed in range(48):
        layout = randomizer2.apply(data2, seed)
        repeated.append((
            seed,
            manager2.active_body_names,
            tuple(
                (
                    placement.names,
                    tuple(np.round(placement.anchor_xy, 8)),
                    round(placement.yaw_rad, 8),
                )
                for placement in layout.placements
            ),
        ))
    assert repeated == observations


def test_planner_reads_live_geometry_and_aligns_with_matching_box() -> None:
    for variant_index in range(3):
        model, data, handles, manager = _activated(variant_index)
        position, rotation = ee_pose(data, handles)
        executor = PresetTaskExecutor(model, handles)
        executor.start(TASK, SCENE, data, position, rotation)
        assert executor.frames
        assert len(executor.frames) == len(executor.actions)
        assert any(frame.gripper_closed for frame in executor.frames)
        assert executor.frames[-1].phase == "Release cylinder into narrow box"
        assert not executor.frames[-1].gripper_closed
        release_frames = [
            frame for frame in executor.frames
            if frame.phase == "Release cylinder into narrow box"
        ]
        assert len(release_frames) == 20
        assert all(
            np.allclose(frame.position, release_frames[0].position)
            for frame in release_frames
        )
        assert all(np.all(np.isfinite(frame.position)) for frame in executor.frames)
        assert all(
            np.allclose(frame.rotation.T @ frame.rotation, np.eye(3), atol=1e-10)
            for frame in executor.frames
        )

        cylinder = next(
            name for name in manager.active_body_names
            if name.startswith("narrow_box_cylinder_")
        )
        box = next(
            name for name in manager.active_body_names
            if name.startswith("narrow_box_")
            and not name.startswith("narrow_box_cylinder_")
        )
        cylinder_body = model.body(cylinder).id
        box_body = model.body(box).id
        # Move and rotate the live pair; the generated target must move too.
        joint_id = int(model.body_jntadr[cylinder_body])
        qpos_id = int(model.jnt_qposadr[joint_id])
        data.qpos[qpos_id:qpos_id + 2] += (0.015, -0.020)
        model.body_pos[box_body, :2] += (-0.020, 0.025)
        yaw = np.deg2rad(23.0)
        model.body_quat[box_body] = (
            np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw),
        )
        mujoco.mj_forward(model, data)
        executor.start(TASK, SCENE, data, position, rotation)
        release = executor.frames[-1]
        interior = model.site(f"{box}_interior_site").id
        box_axis = data.xmat[box_body].reshape(3, 3)[:, 0]
        np.testing.assert_allclose(
            release.position[:2],
            data.site_xpos[interior, :2],
            atol=1e-9,
        )
        grasp = next(
            frame for frame in executor.frames
            if frame.phase == "Close gripper"
        )
        object_rotation = data.xmat[cylinder_body].reshape(3, 3)
        object_in_gripper = grasp.rotation.T @ object_rotation
        planned_object_rotation = release.rotation @ object_in_gripper
        assert abs(float(planned_object_rotation[:, 2] @ box_axis)) >= 0.999999


def test_evaluator_requires_manipulation_history_and_stable_box_support() -> None:
    model, data, _, manager = _activated(2)
    cylinder = next(
        name for name in manager.active_body_names
        if name.startswith("narrow_box_cylinder_")
    )
    box = "narrow_box_large"
    cylinder_body = model.body(cylinder).id
    box_body = model.body(box).id
    joint_id = int(model.body_jntadr[cylinder_body])
    qpos_id = int(model.jnt_qposadr[joint_id])
    dof_id = int(model.jnt_dofadr[joint_id])
    box_position = data.xpos[box_body].copy()
    box_quaternion = model.body_quat[box_body].copy()
    data.qpos[qpos_id:qpos_id + 7] = (
        box_position[0],
        box_position[1],
        box_position[2] + 0.007 + 0.030 - 0.0005,
        *box_quaternion,
    )
    # Local cylinder Z must align with box X in the final lying pose.
    box_rotation = data.xmat[box_body].reshape(3, 3)
    goal_rotation = box_rotation @ np.array((
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
        (-1.0, 0.0, 0.0),
    ))
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, goal_rotation.reshape(-1))
    data.qpos[qpos_id + 3:qpos_id + 7] = quaternion
    data.qvel[dof_id:dof_id + 6] = 0.0
    mujoco.mj_forward(model, data)

    evaluator = create_task_evaluator(SCENE, TASK, model, data)
    for _ in range(5):
        evaluator.observe_contacts(data, 0, 0.0)
        evaluator.observe_frame(data, False)
    assert not evaluator.success
    assert evaluator.result(True)["termination_reason"] == "grasp_failed"

    evaluator._ever_grasped = True
    evaluator._ever_lifted = True
    evaluator._subgoals["grasped"] = True
    evaluator._subgoals["lifted"] = True
    for _ in range(5):
        mujoco.mj_forward(model, data)
        evaluator.observe_contacts(data, 0, 0.0)
        evaluator.observe_frame(data, False)
    assert evaluator.success, evaluator.result(True)
    result = evaluator.result(True)
    assert result["success"] is True
    assert result["final_conditions"]["inside_box"] is True


def test_evaluator_rejects_an_object_with_center_of_mass_above_the_rim() -> None:
    model, data, _, manager = _activated(2)
    cylinder = next(
        name for name in manager.active_body_names
        if name.startswith("narrow_box_cylinder_")
    )
    box = "narrow_box_large"
    cylinder_body = model.body(cylinder).id
    box_body = model.body(box).id
    joint_id = int(model.body_jntadr[cylinder_body])
    qpos_id = int(model.jnt_qposadr[joint_id])
    dof_id = int(model.jnt_dofadr[joint_id])
    box_position = data.xpos[box_body].copy()

    # Stand the cylinder upright at the box centre. Although its footprint is
    # inside and its bottom is on the floor, its centre of mass is above the
    # rim and therefore must not count as a successful insertion.
    half_length = float(model.geom(f"{cylinder}_geom").size[1])
    data.qpos[qpos_id:qpos_id + 7] = (
        box_position[0],
        box_position[1],
        box_position[2] + 0.007 + half_length - 0.0005,
        1.0, 0.0, 0.0, 0.0,
    )
    data.qvel[dof_id:dof_id + 6] = 0.0
    mujoco.mj_forward(model, data)

    evaluator = create_task_evaluator(SCENE, TASK, model, data)
    evaluator._ever_grasped = True
    evaluator._ever_lifted = True
    evaluator._subgoals["grasped"] = True
    evaluator._subgoals["lifted"] = True
    for _ in range(5):
        mujoco.mj_forward(model, data)
        evaluator.observe_contacts(data, 0, 0.0)
        evaluator.observe_frame(data, False)

    result = evaluator.result(True)
    assert result["success"] is False, result
    assert result["final_conditions"]["inside_box"] is False
    assert result["final_conditions"]["on_box_floor"] is True
    assert result["final_conditions"]["center_below_rim"] is False
    assert result["final_conditions"]["center_of_mass_inside_box"] is False


def test_evaluator_accepts_partial_insertion_without_floor_contact() -> None:
    model, data, _, manager = _activated(2)
    cylinder = next(
        name for name in manager.active_body_names
        if name.startswith("narrow_box_cylinder_")
    )
    box = "narrow_box_large"
    cylinder_body = model.body(cylinder).id
    box_body = model.body(box).id
    joint_id = int(model.body_jntadr[cylinder_body])
    qpos_id = int(model.jnt_qposadr[joint_id])
    dof_id = int(model.jnt_dofadr[joint_id])
    box_position = data.xpos[box_body].copy()

    # Suspend the horizontal cylinder with its centre of mass below the rim,
    # while keeping it above and out of contact with the box floor.
    box_rotation = data.xmat[box_body].reshape(3, 3)
    goal_rotation = box_rotation @ np.array((
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
        (-1.0, 0.0, 0.0),
    ))
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, goal_rotation.reshape(-1))
    data.qpos[qpos_id:qpos_id + 7] = (
        box_position[0],
        box_position[1],
        box_position[2] + 0.045,
        *quaternion,
    )
    data.qvel[dof_id:dof_id + 6] = 0.0
    mujoco.mj_forward(model, data)

    evaluator = create_task_evaluator(SCENE, TASK, model, data)
    evaluator._ever_grasped = True
    evaluator._ever_lifted = True
    evaluator._subgoals["grasped"] = True
    evaluator._subgoals["lifted"] = True
    for _ in range(5):
        evaluator.observe_contacts(data, 0, 0.0)
        evaluator.observe_frame(data, False)

    result = evaluator.result(True)
    assert result["success"] is True, result
    assert result["final_conditions"]["inside_box"] is True
    assert result["final_conditions"]["center_of_mass_inside_box"] is True
    assert result["final_conditions"]["on_box_floor"] is False
    assert result["final_conditions"]["support_contact"] is False
    assert result["final_conditions"]["insertion_depth_m"] >= 0.005


@pytest.mark.parametrize(
    ("floor_weight_fraction", "robot_weight_fraction", "finger_count", "already_opened",
     "closed", "success"),
    [
        (1.5, -0.5, 1, False, False, True),
        (0.0, 0.0, 1, False, False, False),
        (1.0, 0.3, 1, False, False, False),
        (1.0, 0.0, 2, False, False, False),
        (1.0, 0.0, 1, True, True, False),
        (1.0, 0.0, 0, True, True, True),
        (1.0, 0.0, 0, False, True, False),
    ],
)
def test_evaluator_accepts_single_pad_lift_and_verifies_support_on_release(
    monkeypatch, floor_weight_fraction, robot_weight_fraction, finger_count, already_opened,
    closed, success,
) -> None:
    model, data, _, _ = _activated(2)
    evaluator = create_task_evaluator(SCENE, TASK, model, data)
    joint_id = int(model.body_jntadr[evaluator.cylinder_body])
    qpos_id = int(model.jnt_qposadr[joint_id])
    monkeypatch.setattr(evaluator.contacts, "finger_target_contacts", lambda _: {1})

    data.qpos[qpos_id + 2] += 0.06
    mujoco.mj_forward(model, data)
    evaluator.observe_frame(data, True)
    assert not evaluator.result(False)["subgoals"]["grasped"]
    evaluator.observe_frame(data, True)
    assert evaluator.result(False)["subgoals"]["grasped"]
    if already_opened:
        evaluator.observe_frame(data, False)

    box_position = data.xpos[evaluator.box_body]
    box_rotation = data.xmat[evaluator.box_body].reshape(3, 3)
    cylinder_rotation = box_rotation[:, [2, 1, 0]].copy()
    cylinder_rotation[:, 0] *= -1
    data.qpos[qpos_id:qpos_id + 3] = box_position + (0, 0, 0.037)
    mujoco.mju_mat2Quat(
        data.qpos[qpos_id + 3:qpos_id + 7], cylinder_rotation.ravel(),
    )
    mujoco.mj_forward(model, data)
    weight_n = float(model.body_mass[evaluator.cylinder_body] * abs(model.opt.gravity[2]))
    monkeypatch.setattr(
        evaluator, "_placement_contacts",
        lambda _: (
            True, bool(finger_count), floor_weight_fraction * weight_n,
            robot_weight_fraction * weight_n,
        ),
    )
    monkeypatch.setattr(
        evaluator.contacts, "finger_target_contacts",
        lambda _: set(range(finger_count)),
    )
    for _ in range(5):
        evaluator.observe_frame(data, closed)
    assert evaluator.success is success, evaluator.result(True)


@pytest.mark.parametrize("variant_index", range(3))
def test_each_matched_size_completes_the_shared_physics_backend(
    variant_index: int,
) -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=SCENE,
        task=TASK,
        robot_uid="panda",
        seed=variant_index,
        scene_variant_index=variant_index,
        angle_deg=0,
        controller_mode="sqp_specific",
        maximum_frames=1500,
    ))

    assert result.success, result.as_dict()
    assert result.termination_reason == "success"
    assert result.evaluation["final_conditions"]["inside_box"] is True
    assert result.evaluation["final_conditions"]["support_contact"] is True


class _BenchmarkPresetPolicy:
    """Feed expert actions through the same boundary used by an external VLA."""

    def __init__(self, environment: MuJoCoVLABenchmarkEnvironment) -> None:
        self.environment = environment
        self.executor: PresetTaskExecutor | None = None

    def reset(self) -> None:
        assert self.environment.model is not None
        assert self.environment.data is not None
        position, rotation = ee_pose(
            self.environment.data, self.environment.handles,
        )
        self.executor = PresetTaskExecutor(
            self.environment.model, self.environment.handles,
        )
        self.executor.start(
            TASK,
            SCENE,
            self.environment.data,
            position,
            rotation,
        )

    def infer(self, observation: dict) -> np.ndarray:
        del observation
        assert self.executor is not None
        action = self.executor.rate_scaled_trajectory_action(1.0)
        if action is None:
            return np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]])
        return action.value[None, :]


def test_external_vla_benchmark_uses_the_same_scene_physics(tmp_path) -> None:
    environment = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=tmp_path / "cylinder_narrow_box_benchmark",
        robot_uid="panda",
        width=64,
        height=48,
        scene_variant_index=0,
        environment_randomization=False,
    ))
    try:
        result = BenchmarkRunner(environment).run_case(
            _BenchmarkPresetPolicy(environment),
            BenchmarkCase(
                scene=SCENE,
                task=TASK,
                seed=0,
                instruction="Place the lying cylinder in the narrow wooden box",
                maximum_steps=250,
                replan_steps=1,
            ),
        )
        assert environment.model is not None
        cylinder = environment.model.geom(
            "narrow_box_cylinder_small_collision",
        )
        box_bottom = environment.model.geom("narrow_box_small_bottom")
        assert cylinder.condim == 6 and cylinder.priority == 0
        assert box_bottom.condim == 3 and box_bottom.priority == 1
    finally:
        environment.close()

    assert result.success, result
    assert result.termination_reason == "success"
