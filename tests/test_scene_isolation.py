from __future__ import annotations

import mujoco

from tasktol.config import SCENE_PATH
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.scenes import SceneManager


def _body_id(model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def run_checks() -> None:
    full_model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    blocks = load_scene_model("Blocks")
    assert _body_id(blocks, "teleop_cube") >= 0
    assert _body_id(blocks, "fruit_apple") == -1
    assert _body_id(blocks, "robocasa_saucepan_002") == -1
    assert blocks.nbuffer < full_model.nbuffer * 0.25
    assert blocks.nq < full_model.nq * 0.25

    packaged_food = load_scene_model("Packaged food")
    assert _body_id(packaged_food, "ycb_cracker_box") >= 0
    assert _body_id(packaged_food, "ycb_mug_white") == -1
    assert _body_id(packaged_food, "ycb_tennis_ball") == -1

    # Every catalog entry must compile, initialize and expose only its own
    # registered bodies.  This catches missing include and asset references.
    for scene_name in SceneManager.NAMES:
        model = load_scene_model(scene_name)
        data = mujoco.MjData(model)
        manager = SceneManager(model, loaded_scene=scene_name)
        manager.activate(data, scene_name)
        active_names = set(SceneManager.body_names(scene_name))
        for body_name in SceneManager.body_names():
            assert (_body_id(model, body_name) >= 0) == (body_name in active_names)


if __name__ == "__main__":
    run_checks()
    print("Single-scene model isolation checks passed")
