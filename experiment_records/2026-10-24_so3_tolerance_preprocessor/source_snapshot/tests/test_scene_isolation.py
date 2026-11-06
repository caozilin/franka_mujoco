from __future__ import annotations

import mujoco

from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.registry import registered_tasks


def _body_id(model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def run_checks() -> None:
    blocks = load_scene_model("Blocks")
    assert _body_id(blocks, "teleop_cube") >= 0
    assert _body_id(blocks, "fruit_apple") == -1
    assert _body_id(blocks, "robocasa_saucepan_002") == -1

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


def test_removed_and_backend_only_scenes_have_expected_visibility() -> None:
    assert "Pen + holder" not in SceneManager.NAMES
    assert "Insert Charger" not in SceneManager.NAMES
    assert PresetTaskExecutor.task_names("Insert Charger") == ()
    assert all(
        scene != "Insert Charger" for scene, _ in registered_tasks()
    )
    assert "Insert Object" in SceneManager.NAMES
    assert "Insert Object" not in SceneManager.UI_NAMES


def test_every_catalog_scene_compiles_as_an_isolated_model() -> None:
    run_checks()


if __name__ == "__main__":
    run_checks()
    print("Single-scene model isolation checks passed")
