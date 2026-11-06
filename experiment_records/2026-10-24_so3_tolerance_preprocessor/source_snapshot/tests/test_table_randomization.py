"""Reproducibility and bounds for three-axis table randomization."""

from __future__ import annotations

import numpy as np
import mujoco

from tasktol.config import SCENE_PATH
from tasktol.simulation.scenes import SceneManager
from tasktol.simulation.randomization.table import TableRandomizer


def main() -> None:
    center = np.array((0.47, 0.0, 0.25))
    randomizer = TableRandomizer(center)
    np.testing.assert_array_equal(TableRandomizer.MAX_OFFSET_M, (0.04, 0.05, 0.03))

    disabled = randomizer.sample(-1)
    np.testing.assert_array_equal(disabled.position, center)
    np.testing.assert_array_equal(disabled.offset, np.zeros(3))

    first = randomizer.sample(123456)
    repeated = randomizer.sample(123456)
    different = randomizer.sample(123457)
    np.testing.assert_array_equal(first.position, repeated.position)
    np.testing.assert_array_equal(first.offset, repeated.offset)
    assert not np.array_equal(first.offset, different.offset)
    assert np.all(np.abs(first.offset) <= TableRandomizer.MAX_OFFSET_M)

    samples = np.array([randomizer.sample(seed).offset for seed in range(4096)])
    assert np.all(np.abs(np.mean(samples, axis=0)) < 0.002)
    assert np.all(np.min(samples, axis=0) < -0.97 * TableRandomizer.MAX_OFFSET_M)
    assert np.all(np.max(samples, axis=0) > 0.97 * TableRandomizer.MAX_OFFSET_M)

    try:
        randomizer.sample(-2)
    except ValueError:
        pass
    else:
        raise AssertionError("Seeds below -1 must be rejected")

    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    scenes = SceneManager(model)
    scenes.activate(data, "Blocks")
    plate_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_plate")
    block_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "teleop_tall_block")
    plate_center = data.xpos[plate_id].copy()
    block_center = data.xpos[block_id].copy()
    scenes.set_workspace_offset(data, first.offset)
    np.testing.assert_allclose(data.xpos[plate_id], plate_center + first.offset)
    np.testing.assert_allclose(data.xpos[block_id], block_center + first.offset)

    scenes.set_workspace_offset(data, np.zeros(3))
    np.testing.assert_allclose(data.xpos[plate_id], plate_center)
    np.testing.assert_allclose(data.xpos[block_id], block_center)
    print("Deterministic uniform table-randomization checks passed")


if __name__ == "__main__":
    main()
