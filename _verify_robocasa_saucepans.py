from pathlib import Path

import mujoco
from PIL import Image

from teleop.config import SCENE_PATH
from teleop.scenes import SceneManager


model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
data = mujoco.MjData(model)
SceneManager(model).activate(data, "RoboCasa saucepans")
for _ in range(300):
    mujoco.mj_step(model, data)
renderer = mujoco.Renderer(model, height=480, width=640)
renderer.update_scene(data, camera="front_view")
Image.fromarray(renderer.render()).save(Path("_robocasa_saucepans_preview.png"))
renderer.close()
