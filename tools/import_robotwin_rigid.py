"""Convert locally downloaded RoboTwin rigid GLBs into MuJoCo-ready assets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from trimesh.exchange.obj import export_obj


SOURCE_TO_MUJOCO = np.array((
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
))


def _transformed_meshes(path: Path, transform: np.ndarray) -> list[trimesh.Trimesh]:
    scene = trimesh.load_scene(path)
    result: list[trimesh.Trimesh] = []
    for node_name in scene.graph.nodes_geometry:
        node_transform, geometry_name = scene.graph[node_name]
        mesh = scene.geometry[geometry_name].copy()
        mesh.apply_transform(node_transform)
        mesh.apply_transform(transform)
        result.append(mesh)
    if not result:
        raise ValueError(f"RoboTwin GLB contains no geometry: {path}")
    return result


def _pose_in_mujoco(pose: object, scale: float, offset: np.ndarray) -> list[list[float]]:
    source = np.asarray(pose, dtype=float)
    if source.shape != (4, 4):
        raise ValueError("RoboTwin annotated poses must be 4x4 transforms")
    converted = np.eye(4)
    converted[:3, :3] = SOURCE_TO_MUJOCO[:3, :3] @ source[:3, :3]
    converted[:3, 3] = (
        SOURCE_TO_MUJOCO[:3, :3] @ (scale * source[:3, 3]) + offset
    )
    return converted.tolist()


def convert_instance(
    source: Path,
    output: Path,
    index: int,
    *,
    category: str,
) -> dict[str, object]:
    metadata = json.loads((source / f"model_data{index}.json").read_text(encoding="utf-8"))
    scale_values = np.asarray(metadata["scale"], dtype=float)
    if scale_values.shape != (3,) or not np.allclose(scale_values, scale_values[0]):
        raise ValueError("This importer currently requires a uniform RoboTwin scale")
    scale = float(scale_values[0])
    scale_transform = SOURCE_TO_MUJOCO.copy()
    scale_transform[:3, :3] *= scale

    visual_meshes = _transformed_meshes(
        source / "visual" / f"base{index}.glb", scale_transform,
    )
    if len(visual_meshes) != 1:
        raise ValueError("Textured multi-mesh RoboTwin visuals need material splitting")
    visual = visual_meshes[0]
    visual_bounds = visual.bounds
    offset = np.array((
        -0.5 * float(visual_bounds[0, 0] + visual_bounds[1, 0]),
        -0.5 * float(visual_bounds[0, 1] + visual_bounds[1, 1]),
        -float(visual_bounds[0, 2]),
    ))
    visual.apply_translation(offset)

    collision_meshes = _transformed_meshes(
        source / "collision" / f"base{index}.glb", scale_transform,
    )
    for mesh in collision_meshes:
        mesh.apply_translation(offset)

    destination = output / f"base{index}"
    destination.mkdir(parents=True, exist_ok=True)
    obj_text, textures = export_obj(
        visual,
        include_normals=False,
        include_texture=True,
        return_texture=True,
        mtl_name="material.mtl",
    )
    (destination / "visual.obj").write_text(obj_text, encoding="utf-8")
    for name, content in textures.items():
        (destination / name).write_bytes(content)
    for collision_index, mesh in enumerate(collision_meshes):
        collision_obj = export_obj(
            mesh, include_normals=False, include_color=False, include_texture=False,
        )
        (destination / f"collision_{collision_index}.obj").write_text(
            collision_obj, encoding="utf-8",
        )

    bounds = visual.bounds
    converted = {
        "source": {
            "dataset": "RoboTwin-OD",
            "category": category,
            "instance": f"base{index}",
            "repository": "https://huggingface.co/datasets/TianxingChen/RoboTwin2.0",
            "license": "MIT (dataset declaration; retain upstream attribution)",
            "source_stable_annotation": bool(metadata.get("stable", False)),
        },
        "dimensions_m": (bounds[1] - bounds[0]).tolist(),
        "center_m": (0.5 * (bounds[0] + bounds[1])).tolist(),
        "source_scale": scale_values.tolist(),
        "source_to_mujoco_rotation": SOURCE_TO_MUJOCO[:3, :3].tolist(),
        "contact_points": [
            _pose_in_mujoco(pose, scale, offset)
            for pose in metadata.get("contact_points_pose", ())
        ],
        "functional_points": [
            _pose_in_mujoco(pose, scale, offset)
            for pose in metadata.get("functional_matrix", ())
        ],
        "contact_descriptions": metadata.get("contact_points_discription", ()),
        "functional_descriptions": metadata.get("functional_point_discription", ()),
        "collision_parts": len(collision_meshes),
    }
    (destination / "metadata.json").write_text(
        json.dumps(converted, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("assets/objects/robotwin_source/objects/001_bottle"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("assets/objects/robotwin/001_bottle"),
    )
    parser.add_argument("--category", default="001_bottle")
    parser.add_argument("indices", nargs="+", type=int)
    args = parser.parse_args()
    for index in args.indices:
        result = convert_instance(
            args.source,
            args.output,
            index,
            category=args.category,
        )
        dimensions = np.asarray(result["dimensions_m"])
        print(f"base{index}: {dimensions * 1000.0} mm")


if __name__ == "__main__":
    main()
