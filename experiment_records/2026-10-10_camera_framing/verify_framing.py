"""Check camera geometry and render one canonical benchmark initialization.

Run from the repository root with PYTHONPATH=. MUJOCO_GL=egl uv run python ...
No task rollout or alternative physics loop is implemented here.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import tempfile

import mujoco
import numpy as np
from PIL import Image

from tasktol.benchmark.environment import BenchmarkEnvironmentConfig, MuJoCoVLABenchmarkEnvironment
from tasktol.benchmark.runner import BenchmarkCase
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.camera import (
    CameraRandomizationLimits, FrontCameraRandomizer, focus_on_world_x, tabletop_corners,
    tabletop_visible_fraction, quaternion_to_matrix, _rotation_distance_deg,
)
from tasktol.simulation.randomization.table import TableRandomizer
from tasktol.teleop.app import _front_camera_center_pose
from tasktol.teleop.ui import KeyboardPanel


OUTPUT = Path(__file__).resolve().parent


def summarize(values: list[float]) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "min": float(np.min(values)), "max": float(np.max(values))}


def main() -> None:
    results = []
    for robot in ("panda", "xarm7", "ur5e"):
        model = load_scene_model("Click Bell", robot)
        camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
        table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
        position, quaternion = model.cam_pos[camera].copy(), model.cam_quat[camera].copy()
        nominal_table = model.body_pos[table].copy()
        focus = focus_on_world_x(position, quaternion, float(nominal_table[0]))
        randomizer = FrontCameraRandomizer(position, quaternion, focus)
        table_randomizer = TableRandomizer(nominal_table)
        reference_table = tabletop_corners(model)
        for calibrated in (False, True):
            centers = ()
            if calibrated:
                centers = _front_camera_center_pose(
                    position, quaternion, KeyboardPanel.MAIN_CAMERA_DEFAULT_X_OFFSET_M,
                    KeyboardPanel.MAIN_CAMERA_DEFAULT_Z_OFFSET_M,
                    KeyboardPanel.MAIN_CAMERA_DEFAULT_PITCH_OFFSET_DEG,
                )
            # This reproduces the former UI behavior, which retained the focus
            # of the uncalibrated camera even after applying pitch calibration.
            legacy = (FrontCameraRandomizer(*centers, focus) if calibrated else randomizer)
            old_values, corrected_values, new_values = [], [], []
            framing_angles, initial_distances = [], []
            reference_quaternion = quaternion if not centers else centers[1]
            zero_limits = replace(CameraRandomizationLimits(), lateral_std_m=0.0, vertical_std_m=0.0,
                                  depth_std_m=0.0, tilt_x_std_deg=0.0, tilt_y_std_deg=0.0, roll_std_deg=0.0)
            zero = FrontCameraRandomizer(position, quaternion, focus, zero_limits).sample(
                7, *centers, tabletop=reference_table, reference_tabletop=reference_table,
            )
            np.testing.assert_array_equal(zero.framing_angles_deg, np.zeros(3))
            np.testing.assert_array_equal(zero.position, position if not centers else centers[0])
            np.testing.assert_array_equal(zero.quaternion, reference_quaternion)
            for seed in range(512):
                model.body_pos[table] = table_randomizer.sample(seed).position
                corners = tabletop_corners(model)
                old = legacy.sample(seed)
                new = randomizer.sample(seed, *centers, tabletop=corners, reference_tabletop=reference_table, vertical_fov_deg=float(model.cam_fovy[camera]))
                old_values.append(tabletop_visible_fraction(old.position, old.quaternion, corners, 42.0))
                corrected_values.append(new.tabletop_visible_fraction_before)
                new_values.append(new.tabletop_visible_fraction_after)
                framing_angles.append(float(np.linalg.norm(new.framing_angles_deg)))
                initial_distances.append(_rotation_distance_deg(quaternion_to_matrix(reference_quaternion), quaternion_to_matrix(new.quaternion)))
                assert new_values[-1] >= corrected_values[-1] - 1e-12
                assert np.linalg.norm(new.local_translation) <= 0.025 + 1e-12
                assert np.all(np.abs(new.local_angles_deg) <= (2.0, 2.0, 1.0))
            results.append({
                "robot": robot, "ui_calibration": calibrated, "samples": 512,
                "previous_focus_only": summarize(old_values),
                "calibration_fix_only": summarize(corrected_values),
                "framing": summarize(new_values),
                "framing_angle_norm_deg": summarize(framing_angles),
                "distance_from_initial_deg": summarize(initial_distances),
                "zero_perturbation_matches_initial_exactly": True,
                "worse_than_calibration_fix_count": int(np.sum(np.asarray(new_values) < np.asarray(corrected_values) - 1e-12)),
            })

    # Render both orientations in the same initialized scene. The formal
    # benchmark entry owns all robot, table, object and lighting initialization.
    with tempfile.TemporaryDirectory(prefix="camera_framing_") as temporary:
        env = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
            output_dir=Path(temporary) / "initialization", record_media=False,
            environment_randomization=True,
        ))
        renderer = None
        try:
            env.reset(BenchmarkCase(scene="Click Bell", task="Click the bell", seed=2, instruction="Click the bell"))
            nominal = load_scene_model("Click Bell", "panda")
            camera = mujoco.mj_name2id(nominal, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
            table = mujoco.mj_name2id(nominal, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
            p, q = nominal.cam_pos[camera], nominal.cam_quat[camera]
            old = FrontCameraRandomizer(p, q, focus_on_world_x(p, q, float(nominal.body_pos[table, 0]))).sample(2)
            actual_p, actual_q = env.model.cam_pos[camera].copy(), env.model.cam_quat[camera].copy()
            renderer = mujoco.Renderer(env.model, height=480, width=640)
            for label, pose in (("before", (old.position, old.quaternion)), ("after", (actual_p, actual_q))):
                env.model.cam_pos[camera], env.model.cam_quat[camera] = pose
                mujoco.mj_forward(env.model, env.data)
                renderer.update_scene(env.data, camera="front_view")
                Image.fromarray(renderer.render()).save(OUTPUT / f"{label}.png")
            corners = tabletop_corners(env.model)
            rendered = {
                "seed": 2, "fovy_deg": float(env.model.cam_fovy[camera]),
                "before": tabletop_visible_fraction(old.position, old.quaternion, corners, 42.0),
                "after": tabletop_visible_fraction(actual_p, actual_q, corners, 42.0),
            }
        finally:
            if renderer is not None:
                renderer.close()
            env.close()
    output = {"samples_total": 3072, "results": results, "rendered_comparison": rendered}
    (OUTPUT / "results.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
