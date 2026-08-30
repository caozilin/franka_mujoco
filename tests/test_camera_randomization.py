"""Determinism and geometric constraints for front-camera randomization."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.simulation.randomization.camera import (
    CameraRandomizationLimits,
    FrontCameraRandomizer,
    focus_on_world_x,
    optical_forward,
)
from tasktol.simulation.loader import load_scene_model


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
    assert np.isclose(model.cam_pos[camera_id, 1], 0.0)
    assert np.isclose(model.body_pos[table_id, 1], 0.0)
    assert np.isclose(model.body_pos[base_id, 1], 0.0)
    focus = focus_on_world_x(
        model.cam_pos[camera_id],
        model.cam_quat[camera_id],
        float(model.body_pos[table_id, 0]),
    )
    assert np.isclose(focus[1], 0.0, atol=1e-12)


def main() -> None:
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
        lateral_m=0.10,
        vertical_m=0.075,
        depth_m=0.11,
        lateral_std_m=0.04,
        vertical_std_m=0.03,
        depth_std_m=0.045,
        tilt_x_deg=3.5,
        tilt_y_deg=3.5,
        roll_deg=1.5,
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
    print("Deterministic 6DoF front-camera randomization checks passed")


if __name__ == "__main__":
    main()
