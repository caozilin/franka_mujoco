"""Render the actual shared pot model at a reference-photo-like low angle."""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import math
from pathlib import Path

import mujoco
from PIL import Image

from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.scenes import SceneManager


def render(output: Path, *, open_lid: bool = False):
    model = load_scene_model("Round Handle Pot with Pear", "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene="Round Handle Pot with Pear")
    manager.activate(data, "Round Handle Pot with Pear")
    pot = data.body("teleop_pot").xpos.copy()
    if open_lid:
        lid = model.body("teleop_pot_lid").id
        address = int(model.jnt_qposadr[model.body_jntadr[lid]])
        data.qpos[address:address + 3] = pot + (.16, .13, .004)
        data.qpos[address + 3:address + 7] = (1., 0., 0., 0.)
    # Visibility only; no physics/controller loop or changed task assets.
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        while body > 0 and model.body(body).name not in ("link0", "fruit_task_pear"):
            body = int(model.body_parentid[body])
        if body > 0:
            model.geom_rgba[geom, 3] = 0.
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = pot + ((.045, .02, .04) if open_lid else (0., 0., .055))
    camera.distance = .60 if open_lid else .32
    camera.azimuth = 105. if open_lid else 90.
    camera.elevation = -25. if open_lid else -10.
    output.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, width=640, height=480) as renderer:
        renderer.update_scene(data, camera=camera)
        Image.fromarray(renderer.render()).save(output)
    return output


def render_lids(output: Path):
    """Static view of the actual two shared lids, with no physics rollout."""
    model = load_scene_model("Pot + lid", "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene="Pot + lid")
    manager.activate(data, "Pot + lid")
    table = model.body("work_surface").id
    geom = int(model.body_geomadr[table])
    table_z = float(data.geom_xpos[geom, 2] + model.geom_size[geom, 2])
    for name, y in (("teleop_pot_lid", -.125), ("teleop_pot_lift_lid", .125)):
        body = model.body(name).id
        address = int(model.jnt_qposadr[model.body_jntadr[body]])
        data.qpos[address:address + 3] = (.53, y, table_z + .0032)
        data.qpos[address + 3:address + 7] = (1., 0., 0., 0.)
        if name == "teleop_pot_lift_lid":
            # Face the bridge window towards this presentation camera.
            data.qpos[address + 3:address + 7] = (math.cos(math.radians(38.)), 0., 0., math.sin(math.radians(38.)))
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        while body > 0 and model.body(body).name not in ("link0", "teleop_pot", "teleop_pot_lift"):
            body = int(model.body_parentid[body])
        if body > 0:
            model.geom_rgba[geom, 3] = 0.
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (.53, 0., table_z + .015)
    camera.distance, camera.azimuth, camera.elevation = .50, 0., -35.
    output.parent.mkdir(parents=True, exist_ok=True)
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 960
    with mujoco.Renderer(model, width=1280, height=960) as renderer:
        renderer.update_scene(data, camera=camera)
        Image.fromarray(renderer.render()).save(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(
        "analysis_results/round_pot_178mm_20261025/model_preview_closed_lowangle.png"))
    parser.add_argument("--open-lid", action="store_true")
    parser.add_argument("--lids-only", action="store_true")
    args = parser.parse_args()
    print(render_lids(args.output) if args.lids_only else render(args.output, open_lid=args.open_lid))
