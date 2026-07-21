from pathlib import Path
import os

import mujoco
from PIL import Image, ImageDraw


root = Path(os.environ["TEMP"]) / "robocasa_saucepan_candidates"


def render(xml_path: Path) -> Image.Image:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = model.stat.center
    camera.distance = max(0.2, 1.8 * model.stat.extent)
    camera.azimuth = 135
    camera.elevation = -25
    option = mujoco.MjvOption()
    option.geomgroup[0] = 0
    renderer = mujoco.Renderer(model, height=200, width=240)
    renderer.update_scene(data, camera=camera, scene_option=option)
    image = Image.fromarray(renderer.render())
    renderer.close()
    return image


sheet = Image.new("RGB", (960, 690), "white")
draw = ImageDraw.Draw(sheet)
for index, directory in enumerate(sorted(root.glob("Saucepan*"))):
    row, column = divmod(index, 4)
    x, y = column * 240, row * 230
    pot = render(directory / "model.xml").resize((120, 100))
    lid_dir = directory / f"{directory.name}_Lid"
    lid = render(lid_dir / "model.xml").resize((120, 100))
    sheet.paste(pot, (x, y + 24))
    sheet.paste(lid, (x + 120, y + 24))
    draw.text((x + 8, y + 6), directory.name, fill="black")
    draw.text((x + 42, y + 130), "pot", fill="black")
    draw.text((x + 166, y + 130), "lid", fill="black")
sheet.save("_robocasa_saucepan_candidates.png")
