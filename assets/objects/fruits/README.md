# YCB fruit assets

This scene uses four objects from the **Yale-CMU-Berkeley (YCB) Object and
Model Set**:

| YCB id | Object | YCB mass |
|---|---|---:|
| `011_banana` | banana | 0.066 kg |
| `012_strawberry` | strawberry | 0.018 kg |
| `013_apple` | apple | 0.068 kg |
| `016_pear` | pear | 0.049 kg |

Source: <https://huggingface.co/datasets/ai-habitat/ycb>

Original project: <https://www.ycbbenchmarks.com/>

License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
The source models are part of the YCB Object and Model Set by Calli et al.

## Files and roles

Each tracked `ycb/<object-id>/` directory contains:

- `visual.obj`: triangle positions, faces and UV coordinates converted from the
  YCB `google_16k` GLB.  It is visual-only in MuJoCo.
- `albedo.png`: the embedded 4096 x 4096 base-color scan texture.
- `metadata.json`: source URL, license, mass, source bounds, final bounds and
  the source-to-MuJoCo coordinate transform.

The downloaded `textured.glb.orig` source is a glTF binary container.  It packs
the mesh, UV coordinates, PBR material and PNG texture in one file.  It is a
reproducible download cache and is excluded from Git to avoid storing the same
asset twice.  Run the conversion again with:

```powershell
uv run python tools/prepare_ycb_fruits.py
```

The wider YCB release also provides higher-resolution Google scan meshes,
Berkeley processed meshes, RGB/RGB-D images, point clouds, calibration data and
object metadata.  Those perception-dataset files are not needed by this MuJoCo
scene.

## Rendering and physics separation

`model.xml` binds each OBJ's UV coordinates to its albedo texture through a
MuJoCo texture and material.  The corresponding mesh geom has
`contype="0" conaffinity="0"`, so it contributes pixels but never participates
in collision detection.

The same free body contains separate invisible primitive geoms for collision,
plus explicit YCB mass and approximate inertia.  MuJoCo therefore renders the
scanned surface while integrating a stable low-complexity rigid body with
friction, contact solver parameters, gravity and gripper interaction.
