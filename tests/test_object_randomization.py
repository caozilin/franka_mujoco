"""Workspace, reproducibility, clearance and bound-group layout checks."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.simulation.randomization.camera import quaternion_to_matrix
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.scenes import SceneManager
from tasktol.simulation.randomization.table import TableRandomizer


def _poses(manager: SceneManager, data: mujoco.MjData) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        item.body_name: (item.position.copy(), item.quaternion.copy())
        for item in manager.layout_objects(data)
    }


def main() -> None:
    # Every isolated scene must admit the default five-centimetre clearance.
    for scene_name in SceneManager.NAMES:
        model = load_scene_model(scene_name)
        data = mujoco.MjData(model)
        manager = SceneManager(model, loaded_scene=scene_name)
        manager.activate(data, scene_name)
        nominal = _poses(manager, data)
        randomizer = ObjectLayoutRandomizer(model, manager)
        first = randomizer.apply(data, 123456)
        first_poses = _poses(manager, data)
        assert first.minimum_clearance_m >= randomizer.limits.minimum_clearance_m - 1e-9
        assert len(first.placements) > 0

        # Randomization preserves Z and every object's tilt; it only left-
        # composes a world-Z yaw and changes XY.
        for name, (position, quaternion) in first_poses.items():
            nominal_position, nominal_quaternion = nominal[name]
            assert np.isclose(position[2], nominal_position[2])
            np.testing.assert_allclose(
                quaternion_to_matrix(quaternion)[2],
                quaternion_to_matrix(nominal_quaternion)[2],
                atol=1e-8,
            )

        repeated = randomizer.apply(data, 123456)
        repeated_poses = _poses(manager, data)
        for name in first_poses:
            np.testing.assert_allclose(repeated_poses[name][0], first_poses[name][0], atol=1e-12)
            np.testing.assert_allclose(repeated_poses[name][1], first_poses[name][1], atol=1e-12)
        assert [placement.names for placement in repeated.placements] == [placement.names for placement in first.placements]

        randomizer.apply(data, 123457)
        different = _poses(manager, data)
        assert any(not np.allclose(different[name][0][:2], first_poses[name][0][:2]) for name in first_poses)

        # Disabled randomization restores the exact scene defaults.
        disabled = randomizer.apply(data, -1)
        assert not disabled.placements
        restored = _poses(manager, data)
        for name in nominal:
            np.testing.assert_allclose(restored[name][0], nominal[name][0], atol=1e-12)
            np.testing.assert_allclose(restored[name][1], nominal[name][1], atol=1e-12)

    # A pot and its lid are transformed as one rigid layout group.
    model = load_scene_model("RoboCasa saucepans")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene="RoboCasa saucepans")
    manager.activate(data, "RoboCasa saucepans")
    nominal = _poses(manager, data)
    result = ObjectLayoutRandomizer(model, manager).apply(data, 42)
    randomized = _poses(manager, data)
    assert all(len(placement.names) == 2 for placement in result.placements)
    for suffix in ("002", "003", "004", "006", "008", "013"):
        pot, lid = f"robocasa_saucepan_{suffix}", f"robocasa_lid_{suffix}"
        assert np.isclose(
            np.linalg.norm(randomized[pot][0] - randomized[lid][0]),
            np.linalg.norm(nominal[pot][0] - nominal[lid][0]),
        )

    # The admissible layout follows a seeded table translation while the
    # Panda reach annulus stays fixed in the robot base frame.
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene="Blocks")
    manager.activate(data, "Blocks")
    table_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    table_randomizer = TableRandomizer(model.body_pos[table_id])
    randomized_table = table_randomizer.sample(77)
    model.body_pos[table_id] = randomized_table.position
    manager.set_workspace_offset(data, randomized_table.offset)
    shifted = ObjectLayoutRandomizer(model, manager).apply(data, 77)
    for placement in shifted.placements:
        assert np.all(placement.footprint[:, 0] >= shifted.table_bounds_xy[0, 0])
        assert np.all(placement.footprint[:, 0] <= shifted.table_bounds_xy[0, 1])
        assert np.all(placement.footprint[:, 1] >= shifted.table_bounds_xy[1, 0])
        assert np.all(placement.footprint[:, 1] <= shifted.table_bounds_xy[1, 1])
        radii = np.linalg.norm(placement.footprint, axis=1)
        assert np.all(radii >= shifted.planar_reach_m[0])
        assert np.all(radii <= shifted.planar_reach_m[1])

    # Across seeds, accepted anchors cover the initializer's uniform table
    # proposal instead of concentrating around a Gaussian centre.
    normalized_anchors = []
    for seed in range(256):
        layout = ObjectLayoutRandomizer(model, manager).apply(data, seed)
        normalized_anchors.extend(
            (placement.anchor_xy - layout.sampling_center_xy)
            / layout.sampling_half_span_xy
            for placement in layout.placements
        )
    normalized_anchors = np.asarray(normalized_anchors)
    assert np.all(np.abs(normalized_anchors) <= 1.0 + 1e-12)
    assert np.all(np.abs(np.mean(normalized_anchors, axis=0)) < 0.12)
    assert np.all(np.quantile(normalized_anchors, 0.90, axis=0) > 0.55)
    assert np.all(np.quantile(normalized_anchors, 0.10, axis=0) < -0.55)
    print("Deterministic reachable object-layout randomization checks passed")


if __name__ == "__main__":
    main()
