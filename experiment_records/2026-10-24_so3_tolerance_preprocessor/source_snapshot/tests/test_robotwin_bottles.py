"""RoboTwin bottle conversion, collision and scene regression checks."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.scenes import SceneManager


def main() -> None:
    model = load_scene_model("RoboTwin bottles")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene="RoboTwin bottles")
    manager.activate(data, "RoboTwin bottles")
    root = Path("assets/objects/robotwin/001_bottle")

    ids: list[int] = []
    for index, maximum_diameter_m in ((0, 0.077), (1, 0.080)):
        name = f"robotwin_bottle_base{index}"
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        assert body_id >= 0
        ids.append(body_id)
        assert np.isclose(model.body_mass[body_id], 0.35)
        metadata = json.loads(
            (root / f"base{index}" / "metadata.json").read_text(encoding="utf-8")
        )
        dimensions = np.asarray(metadata["dimensions_m"])
        assert 0.24 < dimensions[2] < 0.26
        assert max(dimensions[:2]) < maximum_diameter_m
        assert metadata["collision_parts"] == 3
        assert len(metadata["contact_points"]) == 8
        with Image.open(root / f"base{index}" / "place_holder.png") as texture:
            assert min(texture.size) > 256

        geom_ids = np.flatnonzero(model.geom_bodyid == body_id)
        collision_ids = geom_ids[model.geom_contype[geom_ids] != 0]
        visual_ids = geom_ids[model.geom_contype[geom_ids] == 0]
        assert collision_ids.size == 3 and visual_ids.size == 1

    initial = [data.xpos[body_id].copy() for body_id in ids]
    for _ in range(1000):
        mujoco.mj_step(model, data)
    for body_id, start in zip(ids, initial):
        movement = data.xpos[body_id] - start
        assert np.linalg.norm(movement[:2]) < 0.001
        assert abs(float(movement[2])) < 0.001
        assert abs(float(data.xquat[body_id, 0])) > 0.999
    print("RoboTwin bottle conversion and dynamics checks passed")


if __name__ == "__main__":
    main()
