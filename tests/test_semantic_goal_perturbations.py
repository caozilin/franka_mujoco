"""Node-level rejection sampling and common preset compilation contracts."""

import math

import mujoco
import numpy as np
import pytest

from tasktol.geometry import rotation_matrix, rotation_vector
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import (
    BALL_PLATE_THEN_BLOCK_PAPER_TASK, BLOCK_TO_PLATE_TASK, PRESS_BUTTON_TASK, ROTATE_KNOB_TASK,
)
from tasktol.tasks.planning.perturbations import (
    EpisodePerturbations, grasp_height_floor, perturb_task_frames, strict_placement,
)
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.planning.types import TaskFrame
from tasktol.tolerance.oracle import precompute_dataset_oracle_tolerance
from tasktol.tasks.phases import ManipulationPhase


def test_rejection_distribution_is_centered_bounded_and_not_clipped():
    samples = np.array([EpisodePerturbations(seed).sample("node/x", 1.0)
                        for seed in range(6000)])
    assert np.max(np.abs(samples)) < 2.0
    assert abs(np.mean(samples)) < 0.035
    # Variance of a standard Gaussian conditioned on [-2, 2] is 0.773741.
    assert abs(np.var(samples) - 0.773741) < 0.04
    assert not np.any(np.abs(samples) == 2.0)


def test_sampling_is_cached_reproducible_and_independent_of_node_order():
    noise = EpisodePerturbations(123)
    first = noise.sample("subtask/0/pregrasp/x", 0.002)
    noise.sample("subtask/1/pregrasp/x", 0.002)
    assert noise.sample("subtask/0/pregrasp/x", 0.002) == first
    other = EpisodePerturbations(123)
    other.sample("subtask/1/pregrasp/x", 0.002)
    assert other.sample("subtask/0/pregrasp/x", 0.002) == first
    assert len(noise.samples) == 2
    assert first != noise.samples["subtask/1/pregrasp/x"]
    assert EpisodePerturbations(-1).sample("x", 0.002) == 0.0
    assert noise.sample("disabled", 0.0) == 0.0


def test_illegal_height_samples_are_rejected_and_impossible_bounds_fail():
    samples = [EpisodePerturbations(seed).sample("grasp/z", 0.001, lower=0.0007)
               for seed in range(100)]
    assert all(0.0007 <= value <= 0.002 for value in samples)
    assert len(set(samples)) == len(samples)
    with pytest.raises(ValueError, match="No legal perturbation"):
        EpisodePerturbations(1).sample("grasp/z", 0.001, lower=0.003)


def _plan(grasp_yaw=0.0, place_yaw=0.0, destination="plate"):
    rotation = np.diag((1., -1., -1.))
    grasp_rotation = rotation_matrix(np.array((0., 0., grasp_yaw))) @ rotation
    final_rotation = rotation_matrix(np.array((0., 0., place_yaw))) @ grasp_rotation
    p = np.array((0.4, 0.0, 0.9))
    frames = []

    def segment(target, target_rotation, closed, phase):
        nonlocal p, rotation
        start, start_rotation = p.copy(), rotation.copy()
        vector = rotation_vector(target_rotation @ start_rotation.T)
        for fraction in np.linspace(0.1, 1., 10):
            frames.append(TaskFrame(start + fraction * (target - start),
                                    rotation_matrix(fraction * vector) @ start_rotation,
                                    closed, phase))
        p, rotation = target, target_rotation

    segment(np.array((0.5, 0.1, 0.8)), grasp_rotation, False, "Move above block")
    segment(np.array((0.5, 0.1, 0.75)), grasp_rotation, False, "Descend to block")
    segment(p.copy(), rotation.copy(), False, "Align at block")
    segment(p.copy(), rotation.copy(), True, "Close gripper")
    segment(np.array((0.5, 0.1, 0.9)), grasp_rotation, True, "Lift block")
    segment(np.array((0.6, -0.1, 0.9)), final_rotation, True, "Move above target")
    segment(np.array((0.6, -0.1, 0.76)), final_rotation, True, f"Lower into {destination}")
    segment(p.copy(), rotation.copy(), False, "Release block")
    return frames


def _perturb(frames, noise, **kwargs):
    task = kwargs.pop("task", "block -> plate")
    return perturb_task_frames(frames, np.array((0.4, 0., 0.9)), np.diag((1., -1., -1.)),
                               noise, task=task, subtask_index=0,
                               grasp_floor=lambda rotation: 0.749, **kwargs)


def test_fixed_training_preserves_small_contact_noise_with_tighter_targets():
    frames = _plan(grasp_yaw=0.4, place_yaw=0.3, destination="narrow box")
    noise = EpisodePerturbations(0)
    result = _perturb(frames, noise, fixed_training=True)
    grasp_xyz = result[29].position - frames[29].position
    release_xyz = result[-1].position - frames[-1].position
    np.testing.assert_array_less(np.abs(grasp_xyz), [.001, .001, .0005])
    np.testing.assert_array_less(np.abs(release_xyz), [.0004, .0004, .0005])
    assert np.linalg.norm(grasp_xyz) > 0
    assert np.linalg.norm(release_xyz) > 0
    for index in (29, -1):
        angular_error = rotation_vector(result[index].rotation @ frames[index].rotation.T)
        assert 0 < np.linalg.norm(angular_error) < math.radians(0.5)


def test_fixed_cylinder_grasp_stratifies_along_its_axis():
    frames = _plan(destination="narrow box")
    axial_key = "subtask/0/pregrasp/axial"
    lateral_key = "subtask/0/pregrasp/lateral"
    axis = np.array([3., 4.]) / 5.
    lateral_axis = np.array([-axis[1], axis[0]])
    axial_draws = []
    for seed in range(100):
        noise = EpisodePerturbations(seed)
        result = _perturb(frames, noise, fixed_training=True, grasp_axis_xy=axis)
        offset = result[29].position - frames[29].position
        axial, lateral = noise.samples[axial_key], noise.samples[lateral_key]
        assert offset[:2] @ axis == pytest.approx(axial)
        assert offset[:2] @ lateral_axis == pytest.approx(lateral)
        assert abs(lateral) < .0005
        assert abs(axial) < .0015
        assert abs(offset[2]) < .0005
        assert axial == EpisodePerturbations(seed).sample_axial_grasp(axial_key)
        axial_draws.append(axial)
    tail = np.abs(np.array(axial_draws).reshape(-1, 10)) > .0005
    np.testing.assert_array_equal(tail.sum(axis=1), np.ones(10))
    assert min(axial_draws) < -.001 and max(axial_draws) > .001


def test_fixed_free_release_scales_axis_noise_and_caps_downward_travel():
    noise = EpisodePerturbations(0)
    frames = _plan()
    result = _perturb(frames, noise, fixed_training=True)
    expected = EpisodePerturbations(0)
    delta = result[-1].position - frames[-1].position
    assert delta[0] == pytest.approx(expected.sample("subtask/0/placement/x", .002))
    assert delta[1] == pytest.approx(expected.sample("subtask/0/placement/y", .002))
    assert delta[2] == pytest.approx(expected.sample("subtask/0/placement/z", .0025, lower=-.0005))


@pytest.mark.parametrize("task", [PRESS_BUTTON_TASK, ROTATE_KNOB_TASK])
def test_fixed_device_endpoints_use_the_precise_position_band(task):
    from dataclasses import replace

    frames = _plan(grasp_yaw=.4)[:40]
    if task == PRESS_BUTTON_TASK:
        frames[-4:] = [replace(f, phase="Press button") for f in frames[-4:]]
    else:
        final = frames[-1]
        frames.extend(replace(final, phase="Rotate knob clockwise 90 degrees",
                              rotation=rotation_matrix(np.array([0., 0., -angle])) @ final.rotation)
                      for angle in np.linspace(.1, math.pi/2, 30))
    noise = EpisodePerturbations(3)
    result = _perturb(frames, noise, task=task, fixed_training=True)
    delta = result[-1].position - frames[-1].position
    np.testing.assert_array_less(np.abs(delta), [.0004, .0004, .0005])
    assert np.linalg.norm(delta) > 0
    if task == ROTATE_KNOB_TASK:
        assert abs(noise.samples["subtask/0/pregrasp/axial"]) > .001


def test_whiteboard_contact_height_is_independent_of_lift_height_noise():
    from dataclasses import replace
    frames = [replace(f, phase="Press cloth onto whiteboard") if f.phase.startswith("Lower ") else f
              for f in _plan(grasp_yaw=0.4, place_yaw=0.3)[:-10]]
    contacts = []
    for lift_z in (-0.009, 0.009):
        noise = EpisodePerturbations(19, {"subtask/0/lift/z": lift_z})
        result = _perturb(frames, noise)
        contacts.append(result[-1].position)
        assert result[-1].position[2] - frames[-1].position[2] == pytest.approx(
            noise.samples["subtask/0/placement/z"])
    np.testing.assert_allclose(contacts[0], contacts[1])


def _wipe_plan():
    from dataclasses import replace
    frames = [replace(f, phase="Press cloth onto whiteboard") if f.phase.startswith("Lower ") else f
              for f in _plan(grasp_yaw=0.4, place_yaw=0.3)[:-10]]
    start = frames[-1]
    frames.extend(TaskFrame(start.position + np.array((0., fraction * 0.2, 0.)),
        start.rotation.copy(), True, "Wipe whiteboard") for fraction in np.linspace(.1, 1., 10))
    return frames


@pytest.mark.parametrize("grasp_z", (-0.0008, 0.0015))
@pytest.mark.parametrize("compression_delta", (-0.001, 0., 0.001))
def test_wipe_height_compensates_grasp_and_holds_randomized_compression(grasp_z, compression_delta, monkeypatch):
    monkeypatch.setattr("tasktol.tasks.planning.perturbations.WIPE_COMPRESSION_JITTER_M", .001)
    frames = _wipe_plan()
    contact_heights = []
    for lift_z in (-0.009, 0.009):
        noise = EpisodePerturbations(19, {"subtask/0/lift/z": lift_z,
            "subtask/0/grasp/z": grasp_z, "subtask/0/contact/compression_delta": compression_delta})
        result = _perturb(frames, noise)
        contact_indices = [i for i, f in enumerate(frames) if f.phase == "Wipe whiteboard"]
        contact_indices.insert(0, contact_indices[0] - 1)  # Last press frame.
        for i in contact_indices:
            assert result[i].position[2] - frames[i].position[2] == pytest.approx(
                grasp_z - compression_delta)
        z = [result[i].position[2] for i in contact_indices]
        assert np.ptp(z) < 1e-12
        contact_heights.append(z)
        repeat = _perturb(frames, noise)
        np.testing.assert_array_equal([f.position for f in result], [f.position for f in repeat])
    np.testing.assert_array_equal(*contact_heights)


def test_wipe_compression_is_random_bounded_and_not_clipped(monkeypatch):
    from tasktol.tasks.planning.wipe_whiteboard import WIPE_COMPRESSION_DEPTH_M
    monkeypatch.setattr("tasktol.tasks.planning.perturbations.WIPE_COMPRESSION_JITTER_M", .001)
    frames = _wipe_plan()
    depths = []
    for seed in range(100):
        noise = EpisodePerturbations(seed)
        result = _perturb(frames, noise)
        compensated_delta = (result[-1].position[2] - frames[-1].position[2]
                             - noise.samples["subtask/0/grasp/z"])
        depths.append(WIPE_COMPRESSION_DEPTH_M - compensated_delta)
        assert "subtask/0/placement/z" not in noise.samples
    assert all(WIPE_COMPRESSION_DEPTH_M - .001 < depth < WIPE_COMPRESSION_DEPTH_M + .001 for depth in depths)
    assert len(set(depths)) == 100


def test_wipe_default_compression_stays_two_mm_with_grasp_and_lift_randomization():
    from tasktol.tasks.planning.wipe_whiteboard import WIPE_COMPRESSION_DEPTH_M, WIPE_COMPRESSION_JITTER_M
    assert WIPE_COMPRESSION_DEPTH_M == .002
    assert WIPE_COMPRESSION_JITTER_M == 0.
    frames = _wipe_plan()
    grasp_offsets = []
    for seed in range(100):
        noise = EpisodePerturbations(seed)
        result = _perturb(frames, noise)
        grasp_z = noise.samples["subtask/0/grasp/z"]
        grasp_offsets.append(grasp_z)
        assert noise.samples["subtask/0/contact/compression_delta"] == 0.
        for index, frame in enumerate(frames):
            if frame.phase == "Wipe whiteboard":
                assert result[index].position[2] - frame.position[2] == pytest.approx(grasp_z)
    assert len(set(grasp_offsets)) == 100


def test_wipe_rejects_out_of_range_preloaded_compression():
    noise = EpisodePerturbations(19, {"subtask/0/contact/compression_delta": .0011})
    with pytest.raises(ValueError, match="compression perturbation is out of range"):
        _perturb(_wipe_plan(), noise)


def test_descent_and_lift_inherit_xy_and_grasp_yaw_without_tick_noise():
    frames = _plan(grasp_yaw=0.4)
    noise = EpisodePerturbations(12)
    result = _perturb(frames, noise)
    pickup_xy = frames[19].position[:2] + [noise.samples[f"subtask/0/pregrasp/{axis}"]
                                         for axis in ("x", "y")]
    for frame in result[9:50]:
        np.testing.assert_allclose(frame.position[:2], pickup_xy)
        np.testing.assert_allclose(frame.rotation, result[9].rotation, atol=1e-14)
    assert len(noise.samples) == 9
    np.testing.assert_allclose(result[19].position[2] - frames[19].position[2],
                               noise.samples["subtask/0/grasp/z"])
    np.testing.assert_allclose(result[49].position[2] - frames[49].position[2],
                               noise.samples["subtask/0/grasp/z"] + noise.samples["subtask/0/lift/z"])
    # Final placement descent stays vertical and release dwell uses that endpoint.
    for frame in result[59:]:
        np.testing.assert_allclose(frame.position[:2], result[59].position[:2])
    for frame in result[70:]:
        np.testing.assert_allclose(frame.position, result[69].position)
    # Reapplying to the nominal plan reuses the same accepted values.
    again = _perturb(frames, noise)
    np.testing.assert_allclose([f.position for f in result], [f.position for f in again])


def test_inactive_yaw_axis_stays_exactly_zero():
    frames = _plan()
    noise = EpisodePerturbations(5)
    result = _perturb(frames, noise)
    assert noise.samples["subtask/0/grasp/yaw"] == 0.0
    for nominal, actual in zip(frames, result):
        np.testing.assert_array_equal(nominal.rotation, actual.rotation)


def test_nominal_tilt_without_yaw_gets_no_orientation_bias():
    frames = _plan()
    # A changing pitch target still has zero base-Z rotational action.
    tilted = []
    for index, frame in enumerate(frames):
        pitch = 0.3 * min((index + 1) / 10., 1.)
        tilted.append(TaskFrame(
            frame.position, rotation_matrix(np.array((0., pitch, 0.))) @ frame.rotation,
            frame.gripper_closed, frame.phase,
        ))
    noise = EpisodePerturbations(8)
    result = _perturb(tilted, noise)
    assert noise.samples["subtask/0/grasp/yaw"] == 0.
    for nominal, actual in zip(tilted, result):
        np.testing.assert_array_equal(nominal.rotation, actual.rotation)


def test_mixed_destination_classification_does_not_shrink_the_plate_node():
    seed = 44
    noise = EpisodePerturbations(seed)
    perturb_task_frames(
        _plan(), np.array((0.4, 0., 0.9)), np.diag((1., -1., -1.)), noise,
        task=BALL_PLATE_THEN_BLOCK_PAPER_TASK, subtask_index=0,
        grasp_floor=lambda rotation: 0.749,
    )
    assert noise.samples["subtask/0/placement/x"] == EpisodePerturbations(seed).sample(
        "subtask/0/placement/x", 0.005,
    )


def test_active_placement_yaw_is_sampled_once_and_reached_before_lowering():
    frames = _plan(grasp_yaw=0.4, place_yaw=0.2)
    noise = EpisodePerturbations(5)
    result = _perturb(frames, noise)
    assert "subtask/0/placement/yaw" in noise.samples
    bias = rotation_matrix(np.array((0., 0., noise.samples["subtask/0/placement/yaw"])))
    for nominal, actual in zip(frames[59:], result[59:]):
        np.testing.assert_allclose(actual.rotation, bias @ nominal.rotation, atol=1e-14)


def test_strict_destination_uses_one_tenth_open_placement_sigma():
    open_noise, strict_noise = EpisodePerturbations(22), EpisodePerturbations(22)
    _perturb(_plan(), open_noise)
    _perturb(_plan(destination="matching paper"), strict_noise)
    for axis in ("x", "y"):
        key = f"subtask/0/placement/{axis}"
        assert strict_noise.samples[key] == pytest.approx(open_noise.samples[key] / 10.)
    assert strict_noise.samples["subtask/0/placement/z"] == open_noise.samples["subtask/0/placement/z"]


@pytest.mark.parametrize("destination", ["paper", "white region", "narrow box", "stack", "onto pot", "insert object"])
def test_strict_destinations(destination):
    assert strict_placement("", destination)


def _setup(scene):
    model = load_scene_model(scene, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    ObjectLayoutRandomizer(model, manager).apply(data, 0)
    return model, data, handles


def test_common_executor_compiles_perturbed_frames_and_preserves_nominal_seed():
    model, data, handles = _setup("Blocks")
    p, r = ee_pose(data, handles)
    nominal, perturbed = PresetTaskExecutor(model, handles), PresetTaskExecutor(model, handles)
    nominal.start(BLOCK_TO_PLATE_TASK, "Blocks", data, p, r)
    perturbed.start(BLOCK_TO_PLATE_TASK, "Blocks", data, p, r, episode_seed=31)
    assert nominal.perturbations.samples == {}
    assert len(nominal.frames) == len(perturbed.frames)
    assert np.linalg.norm(nominal.frames[-1].position - perturbed.frames[-1].position) > 0
    current = p.copy()
    for action, frame in zip(perturbed.actions, perturbed.frames):
        current += action.value[:3]
        np.testing.assert_allclose(current, frame.position)
    align = next(f for f in perturbed.frames if f.phase == "Align at block")
    floor = grasp_height_floor(model, data, handles)
    assert align.position[2] >= floor(align.rotation)
    repeated = PresetTaskExecutor(model, handles)
    repeated.start(BLOCK_TO_PLATE_TASK, "Blocks", data, p, r, episode_seed=31)
    assert repeated.perturbations.samples == perturbed.perturbations.samples

    oracle = precompute_dataset_oracle_tolerance(
        model, data, handles, scene="Blocks", task=BLOCK_TO_PLATE_TASK,
        profiles_rad={"pregrasp": np.zeros(6), "postgrasp": np.zeros(6)},
        episode_seed=31,
    )
    np.testing.assert_allclose(
        oracle.stable_stage(ManipulationPhase.PREGRASP).target_position_m,
        align.position,
    )


def test_grasp_floor_follows_table_height_and_leaves_physics_state_untouched():
    model, data, handles = _setup("Blocks")
    _, rotation = ee_pose(data, handles)
    qpos, qvel, ctrl, time = data.qpos.copy(), data.qvel.copy(), data.ctrl.copy(), data.time
    before = grasp_height_floor(model, data, handles)(rotation)
    np.testing.assert_array_equal(data.qpos, qpos)
    np.testing.assert_array_equal(data.qvel, qvel)
    np.testing.assert_array_equal(data.ctrl, ctrl)
    assert data.time == time
    table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    model.body_pos[table, 2] += 0.03
    mujoco.mj_forward(model, data)
    after = grasp_height_floor(model, data, handles)(rotation)
    assert after - before == pytest.approx(0.03)


def test_deferred_subtask_has_its_own_cached_nodes_and_destination_sigma():
    scene = "Ball + Paper Placement"
    model, data, handles = _setup(scene)
    p, r = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(BALL_PLATE_THEN_BLOCK_PAPER_TASK, scene, data, p, r, episode_seed=51)
    initial = dict(executor.perturbations.samples)
    while not executor.needs_subtask_plan:
        executor.trajectory_action()
    executor.plan_next_subtask(data, executor.frames[-1].position, executor.frames[-1].rotation)
    assert executor.subtask_index == 1
    for key, value in initial.items():
        assert executor.perturbations.samples[key] == value
    assert "subtask/1/pregrasp/x" in executor.perturbations.samples
    for axis in ("x", "y"):
        assert abs(executor.perturbations.samples[f"subtask/1/placement/{axis}"]) <= 0.001
    assert abs(executor.perturbations.samples["subtask/0/placement/y"]) > 0.001
