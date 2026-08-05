"""Show a robot reachability map as a 3-D point cloud in the empty scene."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np
from PIL import Image

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

from tasktol.reachability.map import ReachabilityMap
from tasktol.reachability.visualization import (
    reachability_color,
    spatial_map_indices,
)
from tasktol.simulation.loader import build_scene_xml
from tasktol.simulation.robot import find_handles, set_home
from tasktol.simulation.robots import get_robot_spec
from tasktol.simulation.scenes import SceneManager


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("--max-points", type=int, default=3500)
    parser.add_argument("--point-size", type=float, default=0.0035)
    parser.add_argument("--camera", default="side_view")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    return parser.parse_args()


def _visualization_model(
    reachability_map: ReachabilityMap,
    indices: np.ndarray,
    point_size: float,
) -> mujoco.MjModel:
    robot_uid = str(reachability_map.metadata["robot_uid"])
    source, temporary_paths = build_scene_xml(
        SceneManager.EMPTY_SCENE, robot_uid,
    )
    root = ET.parse(source).getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("Empty scene has no worldbody")
    finite = reachability_map.badness[np.isfinite(reachability_map.badness)]
    finite_max = float(np.quantile(finite, 0.95)) if finite.size else 1.0
    for serial, index in enumerate(indices):
        position = reachability_map.positions[index]
        rgba = reachability_color(
            float(reachability_map.badness[index]),
            bool(reachability_map.reachable[index]),
            finite_max,
        )
        ET.SubElement(worldbody, "geom", {
            "name": f"reachability_point_{serial}",
            "type": "sphere",
            "pos": " ".join(f"{value:.8g}" for value in position),
            "size": f"{point_size:.8g}",
            "rgba": " ".join(f"{value:.6g}" for value in rgba),
            "contype": "0",
            "conaffinity": "0",
            "group": "1",
        })
    lower = np.asarray(reachability_map.metadata["lower_m"], dtype=float)
    upper = np.asarray(reachability_map.metadata["upper_m"], dtype=float)
    corners = np.array([
        (x, y, z)
        for x in (lower[0], upper[0])
        for y in (lower[1], upper[1])
        for z in (lower[2], upper[2])
    ])
    edge_serial = 0
    for first in range(8):
        for bit in (1, 2, 4):
            second = first ^ bit
            if first >= second:
                continue
            ET.SubElement(worldbody, "geom", {
                "name": f"reachability_bound_{edge_serial}",
                "type": "capsule",
                "fromto": " ".join(
                    f"{value:.8g}"
                    for value in np.concatenate((corners[first], corners[second]))
                ),
                "size": "0.0015",
                "rgba": "0.15 0.85 1 0.95",
                "contype": "0",
                "conaffinity": "0",
                "group": "1",
            })
            edge_serial += 1
    handle, raw_path = tempfile.mkstemp(
        prefix=".reachability_view_", suffix=".xml", dir=source.parent,
    )
    os.close(handle)
    path = Path(raw_path)
    temporary_paths.append(path)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=False)
    try:
        return mujoco.MjModel.from_xml_path(str(path))
    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    reachability_map = ReachabilityMap.load(args.map)
    indices = spatial_map_indices(reachability_map, args.max_points)
    model = _visualization_model(
        reachability_map, indices, args.point_size,
    )
    data = mujoco.MjData(model)
    robot_uid = str(reachability_map.metadata["robot_uid"])
    handles = find_handles(model, get_robot_spec(robot_uid))
    set_home(model, data, handles)
    if args.snapshot is not None:
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
        renderer = mujoco.Renderer(model, height=args.height, width=args.width)
        try:
            renderer.update_scene(data, camera=args.camera)
            image = renderer.render()
        finally:
            renderer.close()
        Image.fromarray(image).save(args.snapshot)
        print(f"Saved empty-scene 3-D map snapshot: {args.snapshot}")
        return
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
