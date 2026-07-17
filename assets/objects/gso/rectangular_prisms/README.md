# Rectangular grasp-object scans

This scene contains five dedicated CC BY 4.0 Google Scanned Objects plus the
already imported `Black_Elderberry_Syrup_54_oz_Gaia_Herbs` package. The six
objects cover narrow cartridge boxes, medium food boxes, a broad invitation kit
and a tall near-square carton. The four objects in the rear row use a uniform
0.5 visual scale. Every object has at least one rectangular grasp section
thinner than the Panda gripper's 80 mm opening.

Each asset directory contains a normalized `visual.obj`, a 1024 px
`albedo.png`, and `metadata.json`. Hidden box geoms provide stable collision
geometry matched to the scan bounds.

Regenerate the five dedicated assets with:

```powershell
uv run python tools/prepare_gso_rectangular.py
```

Source assets are from [Google Scanned Objects](https://research.google/pubs/google-scanned-objects-a-high-quality-dataset-of-3d-scanned-household-items/)
through the [MuJoCo conversion repository](https://github.com/kevinzakka/mujoco_scanned_objects).
