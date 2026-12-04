"""Determinism and geometric constraints for front-camera randomization."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from dataclasses import replace

from tasktol.simulation.randomization.camera import (
    CameraRandomizationLimits,
    FrontCameraRandomizer,
    focus_on_world_x,
    optical_forward,
    _look_at_rotation,
    quaternion_to_matrix,
    matrix_to_quaternion,
    tabletop_corners,
    tabletop_visible_fraction,
    _rotation_distance_deg,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.table import TableRandomizer


def test_nominal_front_camera_is_on_the_workcell_centerline() -> None:
    model = load_scene_model("Click Bell", "panda")
    camera_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view",
    )
    table_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "work_surface",
    )
    base_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "link0",
    )
    assert model.cam_fovy[camera_id] == 42.0
    assert np.isclose(model.cam_pos[camera_id, 1], 0.0)
    assert np.isclose(model.body_pos[table_id, 1], 0.0)
    assert np.isclose(model.body_pos[base_id, 1], 0.0)
    focus = focus_on_world_x(
        model.cam_pos[camera_id],
        model.cam_quat[camera_id],
        float(model.body_pos[table_id, 0]),
    )
    assert np.isclose(focus[1], 0.0, atol=1e-12)


def test_fixed_panda_front_camera_matches_real_first_frame_table_edges() -> None:
    model = load_scene_model("Cylinder to Narrow Box", "panda", fixed_training=True)
    camera = model.camera("front_view")
    corners = tabletop_corners(model)
    camera_corners = (corners - camera.pos) @ quaternion_to_matrix(camera.quat)
    focal_length = 240.0 / np.tan(np.radians(float(camera.fovy[0]) / 2.0))
    rows = 240.0 + focal_length * camera_corners[:, 1] / camera_corners[:, 2]

    assert float(camera.fovy[0]) == 42.0
    np.testing.assert_allclose(rows, (200.0, 456.0, 456.0, 201.0), atol=4.0)


@pytest.mark.parametrize(
    ("robot", "fixed_training", "width"),
    (("panda", True, 1.85), ("panda", False, 1.656), ("xarm7", True, 1.656)),
)
def test_backdrop_calibration_is_centered_and_visual_only(robot, fixed_training, width) -> None:
    model = load_scene_model("Cylinder to Narrow Box", robot, fixed_training=fixed_training)
    panel = model.geom("whiteboard_panel")
    screen = model.body("whiteboard_screen")

    assert 2.0 * panel.size[0] == pytest.approx(width)
    assert screen.pos[1] == 0.0
    assert int(panel.contype[0]) == int(panel.conaffinity[0]) == 0
    if robot == "panda" and fixed_training:
        red, green, blue, _ = model.material("whiteboard_surface").rgba
        assert red < green < blue


def test_front_camera_randomization_geometry_and_distribution() -> None:
    model = load_scene_model("Click Bell", "panda")
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
    work_surface_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    center_position = model.cam_pos[camera_id].copy()
    center_quaternion = model.cam_quat[camera_id].copy()
    focus = focus_on_world_x(
        center_position,
        center_quaternion,
        float(model.body_pos[work_surface_id, 0]),
    )
    limits = CameraRandomizationLimits()
    assert limits == CameraRandomizationLimits(
        lateral_m=0.025,
        vertical_m=0.025,
        depth_m=0.025,
        lateral_std_m=0.01,
        vertical_std_m=0.01,
        depth_std_m=0.01,
        tilt_x_deg=2.0,
        tilt_y_deg=2.0,
        roll_deg=1.0,
        tilt_x_std_deg=1.5,
        tilt_y_std_deg=1.5,
        roll_std_deg=0.6,
    )
    randomizer = FrontCameraRandomizer(center_position, center_quaternion, focus, limits)

    disabled = randomizer.sample(-1)
    np.testing.assert_array_equal(disabled.position, center_position)
    np.testing.assert_array_equal(disabled.quaternion, center_quaternion)
    np.testing.assert_array_equal(disabled.local_translation, np.zeros(3))
    np.testing.assert_array_equal(disabled.local_angles_deg, np.zeros(3))
    try:
        randomizer.sample(-2)
    except ValueError:
        pass
    else:
        raise AssertionError("Seeds below -1 must be rejected")

    first = randomizer.sample(123456)
    repeated = randomizer.sample(123456)
    different = randomizer.sample(123457)
    np.testing.assert_array_equal(first.position, repeated.position)
    np.testing.assert_array_equal(first.quaternion, repeated.quaternion)
    assert not np.array_equal(first.position, different.position)
    assert not np.array_equal(first.quaternion, different.quaternion)

    scales = np.array((limits.lateral_m, limits.vertical_m, limits.depth_m))
    assert float(np.sum((first.local_translation / scales) ** 2)) <= 1.0 + 1e-12
    assert abs(first.local_angles_deg[0]) <= limits.tilt_x_deg
    assert abs(first.local_angles_deg[1]) <= limits.tilt_y_deg
    assert abs(first.local_angles_deg[2]) <= limits.roll_deg
    assert first.aim_error_deg <= np.hypot(limits.tilt_x_deg, limits.tilt_y_deg) + 0.05
    assert np.isclose(np.linalg.norm(first.quaternion), 1.0)
    assert float(optical_forward(first.quaternion) @ (focus - first.position)) > 0.0

    poses = [randomizer.sample(seed) for seed in range(32)]
    translations = np.array([pose.local_translation for pose in poses])
    angles = np.array([pose.local_angles_deg for pose in poses])
    assert np.all(np.ptp(translations, axis=0) > 0.5 * scales)
    assert np.all(
        np.ptp(angles, axis=0)
        > 0.5 * np.array((limits.tilt_x_deg, limits.tilt_y_deg, limits.roll_deg))
    )

    # The truncated Gaussian should remain centered and put most samples near
    # the calibrated pose rather than spreading them uniformly to the bounds.
    population = [randomizer.sample(seed) for seed in range(4096)]
    population_translations = np.array([pose.local_translation for pose in population])
    population_angles = np.array([pose.local_angles_deg for pose in population])
    translation_stddevs = np.array((
        limits.lateral_std_m,
        limits.vertical_std_m,
        limits.depth_std_m,
    ))
    angle_stddevs = np.array((
        limits.tilt_x_std_deg,
        limits.tilt_y_std_deg,
        limits.roll_std_deg,
    ))
    assert np.all(np.abs(np.mean(population_translations, axis=0)) < 0.06 * translation_stddevs)
    assert np.all(np.abs(np.mean(population_angles, axis=0)) < 0.06 * angle_stddevs)
    assert np.all(np.mean(np.abs(population_translations) <= translation_stddevs, axis=0) > 0.65)
    assert np.all(np.mean(np.abs(population_angles) <= angle_stddevs, axis=0) > 0.65)
    assert np.all(np.linalg.norm(population_translations, axis=1) <= 0.025 + 1e-12)
    assert max(pose.aim_error_deg for pose in population) < 3.0
    print("Deterministic 6DoF front-camera randomization checks passed")


def test_look_at_compensation_is_not_clamped_by_residual_angle_limits() -> None:
    limits = replace(CameraRandomizationLimits(),
                     tilt_x_deg=0.0, tilt_y_deg=0.0, roll_deg=0.0,
                     tilt_x_std_deg=0.0, tilt_y_std_deg=0.0, roll_std_deg=0.0)
    focus = np.array((0.0, 0.0, -0.1))
    randomizer = FrontCameraRandomizer(np.zeros(3), np.array((1.0, 0.0, 0.0, 0.0)), focus, limits)
    rotations = []
    for seed in range(128):
        pose = randomizer.sample(seed)
        direction = (focus - pose.position) / np.linalg.norm(focus - pose.position)
        np.testing.assert_allclose(optical_forward(pose.quaternion), direction, atol=1e-12)
        rotations.append(np.degrees(np.arccos(np.clip(direction @ np.array((0.0, 0.0, -1.0)), -1, 1))))
    assert max(rotations) > 3.5


def test_vertical_look_at_with_parallel_up_hint_has_valid_rotation() -> None:
    rotation = _look_at_rotation(np.zeros(3), np.array((0.0, 0.0, 1.0)), np.array((0.0, 0.0, 1.0)))
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(rotation), 1.0)
    np.testing.assert_allclose(-rotation[:, 2], (0.0, 0.0, 1.0))


def test_coincident_camera_and_focus_are_rejected() -> None:
    with pytest.raises(ValueError, match="separated"):
        _look_at_rotation(np.zeros(3), np.zeros(3), np.array((0.0, 1.0, 0.0)))


@pytest.mark.parametrize("overrides", (
    {"lateral_m": 0.0}, {"vertical_std_m": -0.01},
    {"depth_m": float("nan")}, {"roll_deg": 0.0},
))
def test_invalid_limits_are_rejected(overrides) -> None:
    with pytest.raises(ValueError):
        replace(CameraRandomizationLimits(), **overrides)


def test_invalid_camera_pose_is_rejected_even_when_randomization_is_off() -> None:
    randomizer = FrontCameraRandomizer(np.zeros(3), np.array((1.0, 0.0, 0.0, 0.0)), np.zeros(3))
    with pytest.raises(ValueError, match="separated"):
        randomizer.sample(-1)
    randomizer = FrontCameraRandomizer(np.zeros(3), np.zeros(4), np.array((0.0, 0.0, -1.0)))
    with pytest.raises(ValueError, match="quaternion"):
        randomizer.sample(-1)


def test_offline_entries_keep_the_original_focus_when_table_moves(tmp_path) -> None:
    from tasktol.benchmark.environment import BenchmarkEnvironmentConfig, MuJoCoVLABenchmarkEnvironment
    from tasktol.benchmark.runner import BenchmarkCase
    from tasktol.counterfactual.runner import CounterfactualTrialSpec, _setup_trial

    scene, task, seed = "Click Bell", "Click the bell", 7
    nominal = load_scene_model(scene, "panda")
    camera_id = mujoco.mj_name2id(nominal, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
    table_id = mujoco.mj_name2id(nominal, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    focus = focus_on_world_x(nominal.cam_pos[camera_id], nominal.cam_quat[camera_id], float(nominal.body_pos[table_id, 0]))
    points = tabletop_corners(nominal) + TableRandomizer(nominal.body_pos[table_id]).sample(seed).offset
    expected = FrontCameraRandomizer(nominal.cam_pos[camera_id], nominal.cam_quat[camera_id], focus).sample(
        seed, tabletop=points, reference_tabletop=tabletop_corners(nominal),
        vertical_fov_deg=float(nominal.cam_fovy[camera_id]),
    )
    spec = CounterfactualTrialSpec(scene=scene, task=task, seed=seed,
                                   environment_seed=seed, execution_mode="kinematic")
    model, _, _, _, _, _ = _setup_trial(spec, kinematic_only=True)
    np.testing.assert_allclose(model.cam_pos[camera_id], expected.position, atol=1e-12)
    np.testing.assert_allclose(model.cam_quat[camera_id], expected.quaternion, atol=1e-12)
    assert not np.isclose(model.body_pos[table_id, 0], nominal.body_pos[table_id, 0])

    environment = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=tmp_path / "benchmark", environment_randomization=True,
        record_media=False, width=64, height=48,
    ))
    try:
        environment.reset(BenchmarkCase(scene=scene, task=task, seed=seed, instruction="Click the bell"))
        np.testing.assert_allclose(environment.model.cam_pos[camera_id], expected.position, atol=1e-12)
        np.testing.assert_allclose(environment.model.cam_quat[camera_id], expected.quaternion, atol=1e-12)
    finally:
        environment.close()


def test_tabletop_area_clipping_includes_crossing_edges_and_rejects_behind_camera() -> None:
    position, quaternion = np.zeros(3), np.array((1.0, 0.0, 0.0, 0.0))
    # At z=-1 a 90-degree square frustum spans x,y in [-1,1]. None of the
    # wider tabletop's corners is visible, but half its physical area is.
    table = np.array(((-2, -1, -1), (2, -1, -1), (2, 1, -1), (-2, 1, -1)), dtype=float)
    assert tabletop_visible_fraction(position, quaternion, table, 90.0, 1.0) == pytest.approx(0.5)
    small = table.copy()
    small[:, :2] *= 0.25
    assert tabletop_visible_fraction(position, quaternion, small, 90.0, 1.0) == pytest.approx(1.0)
    table[:, 2] = 1.0
    assert tabletop_visible_fraction(position, quaternion, table, 90.0, 1.0) == 0.0


def test_calibrated_camera_keeps_its_own_reference_focus() -> None:
    from tasktol.teleop.app import _front_camera_center_pose
    from tasktol.teleop.ui import KeyboardPanel

    model = load_scene_model("Click Bell", "panda")
    c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
    t = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    position, quaternion = model.cam_pos[c].copy(), model.cam_quat[c].copy()
    focus = focus_on_world_x(position, quaternion, float(model.body_pos[t, 0]))
    calibrated_position, calibrated_quaternion = _front_camera_center_pose(
        position, quaternion, KeyboardPanel.MAIN_CAMERA_DEFAULT_X_OFFSET_M,
        KeyboardPanel.MAIN_CAMERA_DEFAULT_Z_OFFSET_M, KeyboardPanel.MAIN_CAMERA_DEFAULT_PITCH_OFFSET_DEG,
    )
    limits = replace(CameraRandomizationLimits(), lateral_std_m=0.0, vertical_std_m=0.0,
                     depth_std_m=0.0, tilt_x_std_deg=0.0, tilt_y_std_deg=0.0, roll_std_deg=0.0)
    randomizer = FrontCameraRandomizer(position, quaternion, focus, limits)
    pose = randomizer.sample(3, calibrated_position, calibrated_quaternion)
    np.testing.assert_allclose(optical_forward(pose.quaternion), optical_forward(calibrated_quaternion), atol=1e-12)
    assert pose.focus[2] < focus[2] - 0.05
    assert pose.aim_error_deg == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("robot", ("panda", "xarm7", "ur5e"))
@pytest.mark.parametrize("ui_calibration", (False, True))
def test_framing_improves_area_preserves_random_draw_and_keeps_focus_visible(robot, ui_calibration) -> None:
    from tasktol.teleop.app import _front_camera_center_pose
    from tasktol.teleop.ui import KeyboardPanel

    model = load_scene_model("Click Bell", robot)
    c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
    t = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    nominal_table = model.body_pos[t].copy()
    p, q = model.cam_pos[c].copy(), model.cam_quat[c].copy()
    randomizer = FrontCameraRandomizer(p, q, focus_on_world_x(p, q, float(nominal_table[0])))
    centers = ()
    if ui_calibration:
        centers = _front_camera_center_pose(
            p, q, KeyboardPanel.MAIN_CAMERA_DEFAULT_X_OFFSET_M,
            KeyboardPanel.MAIN_CAMERA_DEFAULT_Z_OFFSET_M, KeyboardPanel.MAIN_CAMERA_DEFAULT_PITCH_OFFSET_DEG,
        )
    table_randomizer = TableRandomizer(nominal_table)
    reference_table = tabletop_corners(model)
    improvements, rotations = [], []
    for seed in range(64):
        model.body_pos[t] = table_randomizer.sample(seed).position
        table = tabletop_corners(model)
        before = randomizer.sample(seed, *centers)
        after = randomizer.sample(seed, *centers, tabletop=table, reference_tabletop=reference_table,
                                  vertical_fov_deg=float(model.cam_fovy[c]))
        np.testing.assert_array_equal(after.position, before.position)
        np.testing.assert_array_equal(after.local_angles_deg, before.local_angles_deg)
        assert np.linalg.norm(after.local_translation) <= 0.025 + 1e-12
        assert np.all(np.abs(after.local_angles_deg) <= (2.0, 2.0, 1.0))
        assert after.framing_angles_deg[2] == 0.0
        old_fraction = tabletop_visible_fraction(before.position, before.quaternion, table, 42.0)
        new_fraction = tabletop_visible_fraction(after.position, after.quaternion, table, 42.0)
        assert new_fraction >= old_fraction - 1e-12
        assert after.tabletop_visible_fraction_before == pytest.approx(old_fraction)
        assert after.tabletop_visible_fraction_after == pytest.approx(new_fraction)
        improvements.append(new_fraction - old_fraction)
        rotations.append(after.quaternion)
        local = (after.focus - after.position) @ quaternion_to_matrix(after.quaternion)
        ndc = local[:2] / (-local[2] * np.tan(np.radians(21.0))) / np.array((4.0 / 3.0, 1.0))
        assert np.all(np.abs(ndc) <= 0.5 + 1e-12)
    # Framing now trades coverage against staying near the initial pose.
    # Restore losses caused by randomization, rather than improving initial
    # cropping with an always-on framing offset.
    assert np.mean(improvements) > 0.0001
    assert np.max(np.ptp(rotations, axis=0)) > 0.01
    repeat = randomizer.sample(63, *centers, tabletop=table, reference_tabletop=reference_table)
    np.testing.assert_array_equal(repeat.quaternion, after.quaternion)
    disabled = randomizer.sample(-1, *centers, tabletop=table)
    np.testing.assert_array_equal(disabled.position, p if not centers else centers[0])
    np.testing.assert_array_equal(disabled.quaternion, q if not centers else centers[1])
    np.testing.assert_array_equal(disabled.framing_angles_deg, np.zeros(3))
    assert disabled.tabletop_visible_fraction_before == disabled.tabletop_visible_fraction_after
    assert model.cam_fovy[c] == 42.0


def test_already_visible_table_does_not_pull_camera_away_from_focus() -> None:
    table = np.array(((-0.1, -0.1, -1), (0.1, -0.1, -1), (0.1, 0.1, -1), (-0.1, 0.1, -1)))
    randomizer = FrontCameraRandomizer(np.zeros(3), np.array((1.0, 0.0, 0.0, 0.0)), np.array((0, 0, -1)))
    before = randomizer.sample(9)
    after = randomizer.sample(9, tabletop=table)
    np.testing.assert_array_equal(after.quaternion, before.quaternion)
    np.testing.assert_array_equal(after.framing_angles_deg, np.zeros(3))


@pytest.mark.parametrize("tabletop", (
    np.zeros((4, 3)), np.zeros((3, 3)),
    np.array(((0, 0, -1), (1, 1, -1), (1, 0, -1), (0, 1, -1))),
))
def test_invalid_tabletop_geometry_is_rejected(tabletop) -> None:
    randomizer = FrontCameraRandomizer(np.zeros(3), np.array((1.0, 0.0, 0.0, 0.0)), np.array((0, 0, -1)))
    with pytest.raises(ValueError, match="Tabletop"):
        randomizer.sample(7, tabletop=tabletop)


@pytest.mark.parametrize("ui_calibration", (False, True))
@pytest.mark.parametrize("axis", (0, 1, 2))
@pytest.mark.parametrize("moving_table", (False, True))
def test_camera_framing_changes_smoothly_near_initial_pose(axis, ui_calibration, moving_table) -> None:
    from tasktol.teleop.app import _front_camera_center_pose
    from tasktol.teleop.ui import KeyboardPanel

    model = load_scene_model("Click Bell", "panda")
    c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
    t = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    p, q = model.cam_pos[c].copy(), model.cam_quat[c].copy()
    if ui_calibration:
        p, q = _front_camera_center_pose(
            p, q, KeyboardPanel.MAIN_CAMERA_DEFAULT_X_OFFSET_M,
            KeyboardPanel.MAIN_CAMERA_DEFAULT_Z_OFFSET_M, KeyboardPanel.MAIN_CAMERA_DEFAULT_PITCH_OFFSET_DEG,
        )
    table = tabletop_corners(model)
    focus = focus_on_world_x(p, q, float(model.body_pos[t, 0]))
    rotations = []
    span = float(TableRandomizer.MAX_OFFSET_M[axis]) if moving_table else 0.025
    for offset in np.linspace(-span, span, int(round(2.0 * span / 0.0005)) + 1):
        position = p.copy()
        points = table.copy()
        if moving_table:
            points[:, axis] += offset
        else:
            position[axis] += offset
        # The focus stays fixed while the randomized camera/table moves.
        randomizer = FrontCameraRandomizer(p, q, focus)
        if not moving_table:
            randomizer.center_position = position
        pose = randomizer.sample(2, tabletop=points, reference_tabletop=table)
        rotations.append(quaternion_to_matrix(pose.quaternion))
        assert np.linalg.norm(pose.framing_angles_deg) < 3.0
        assert pose.tabletop_visible_fraction_after >= pose.tabletop_visible_fraction_before - 1e-12
    # A 0.5 mm perturbation cannot switch to another angle/scale bin.
    assert max(_rotation_distance_deg(a, b) for a, b in zip(rotations, rotations[1:])) < 0.05


def test_reference_prior_prefers_small_framing_over_tiny_extra_coverage() -> None:
    from tasktol.simulation.randomization.camera import _tilt_rotation, _look_at_rotation
    from tasktol.geometry import axis_angle_matrix

    model = load_scene_model("Click Bell", "panda")
    c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
    t = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    p, q = model.cam_pos[c].copy(), model.cam_quat[c].copy()
    focus = focus_on_world_x(p, q, float(model.body_pos[t, 0]))
    table = tabletop_corners(model)
    pose = FrontCameraRandomizer(p, q, focus).sample(0, tabletop=table)
    look = _look_at_rotation(pose.position, focus, quaternion_to_matrix(q)[:, 1])
    residual = (_tilt_rotation(pose.local_angles_deg[:2])
                @ axis_angle_matrix(np.array((0.0, 0.0, 1.0)), np.radians(pose.local_angles_deg[2])))
    # The previous area-only rule would spend about nine degrees here.
    aggressive = look @ _tilt_rotation(np.array((-8.0, 0.0))) @ residual
    base = quaternion_to_matrix(pose.quaternion) @ residual.T
    assert _rotation_distance_deg(quaternion_to_matrix(q), base) < 3.0
    aggressive_fraction = tabletop_visible_fraction(
        pose.position, matrix_to_quaternion(aggressive), table, 42.0,
    )
    assert aggressive_fraction > pose.tabletop_visible_fraction_after
    assert pose.tabletop_visible_fraction_after > pose.tabletop_visible_fraction_before


@pytest.mark.parametrize("robot", ("panda", "xarm7", "ur5e"))
@pytest.mark.parametrize("ui_calibration", (False, True))
def test_zero_randomization_has_no_constant_framing_bias(robot, ui_calibration) -> None:
    from tasktol.teleop.app import _front_camera_center_pose
    from tasktol.teleop.ui import KeyboardPanel

    model = load_scene_model("Click Bell", robot)
    c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
    t = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    p, q = model.cam_pos[c].copy(), model.cam_quat[c].copy()
    if ui_calibration:
        p, q = _front_camera_center_pose(
            p, q, KeyboardPanel.MAIN_CAMERA_DEFAULT_X_OFFSET_M,
            KeyboardPanel.MAIN_CAMERA_DEFAULT_Z_OFFSET_M, KeyboardPanel.MAIN_CAMERA_DEFAULT_PITCH_OFFSET_DEG,
        )
    limits = replace(CameraRandomizationLimits(), lateral_std_m=0.0, vertical_std_m=0.0,
                     depth_std_m=0.0, tilt_x_std_deg=0.0, tilt_y_std_deg=0.0, roll_std_deg=0.0)
    focus = focus_on_world_x(p, q, float(model.body_pos[t, 0]))
    randomizer = FrontCameraRandomizer(p, q, focus, limits)
    table = tabletop_corners(model)
    # All six random perturbations are zero while domain randomization is ON.
    pose = randomizer.sample(7, tabletop=table, reference_tabletop=table)
    np.testing.assert_array_equal(pose.framing_angles_deg, np.zeros(3))
    np.testing.assert_array_equal(pose.position, p)
    np.testing.assert_array_equal(pose.quaternion, q)
    assert pose.tabletop_visible_fraction_before == pytest.approx(pose.tabletop_visible_fraction_reference)
    assert pose.tabletop_visible_fraction_after == pose.tabletop_visible_fraction_before
    assert pose.tabletop_visible_fraction_before < 1.0


def test_improved_randomized_coverage_does_not_trigger_extra_reframing() -> None:
    model = load_scene_model("Click Bell", "panda")
    c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
    t = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    p, q = model.cam_pos[c].copy(), model.cam_quat[c].copy()
    focus = focus_on_world_x(p, q, float(model.body_pos[t, 0]))
    randomizer = FrontCameraRandomizer(p, q, focus)
    table = tabletop_corners(model)
    pose = randomizer.sample(1, tabletop=table, reference_tabletop=table)
    assert pose.tabletop_visible_fraction_before > pose.tabletop_visible_fraction_reference
    np.testing.assert_array_equal(pose.framing_angles_deg, np.zeros(3))


def test_only_randomized_table_loss_can_trigger_framing() -> None:
    model = load_scene_model("Click Bell", "panda")
    c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
    t = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    p, q = model.cam_pos[c].copy(), model.cam_quat[c].copy()
    limits = replace(CameraRandomizationLimits(), lateral_std_m=0.0, vertical_std_m=0.0,
                     depth_std_m=0.0, tilt_x_std_deg=0.0, tilt_y_std_deg=0.0, roll_std_deg=0.0)
    randomizer = FrontCameraRandomizer(p, q, focus_on_world_x(p, q, float(model.body_pos[t, 0])), limits)
    table = tabletop_corners(model)
    pose = randomizer.sample(7, tabletop=table + (0.0, 0.0, -0.03), reference_tabletop=table)
    assert pose.tabletop_visible_fraction_before < pose.tabletop_visible_fraction_reference
    assert pose.tabletop_visible_fraction_after > pose.tabletop_visible_fraction_before
    assert np.linalg.norm(pose.framing_angles_deg) > 0.0


def test_framing_compensation_vanishes_as_perturbation_goes_to_zero() -> None:
    model = load_scene_model("Click Bell", "panda")
    c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
    t = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    p, q = model.cam_pos[c].copy(), model.cam_quat[c].copy()
    focus = focus_on_world_x(p, q, float(model.body_pos[t, 0]))
    table = tabletop_corners(model)
    norms = []
    for scale in (0.1, 0.01, 0.001, 0.0):
        limits = replace(CameraRandomizationLimits(), lateral_std_m=0.0, vertical_std_m=0.0,
                         depth_std_m=0.0, tilt_x_std_deg=scale, tilt_y_std_deg=0.0, roll_std_deg=0.0)
        pose = FrontCameraRandomizer(p, q, focus, limits).sample(0, tabletop=table, reference_tabletop=table)
        norms.append(float(np.linalg.norm(pose.framing_angles_deg)))
    assert norms[0] > norms[1]
    assert norms[1] >= norms[2] >= norms[3]
    assert norms[-1] == 0.0


if __name__ == "__main__":
    test_front_camera_randomization_geometry_and_distribution()
