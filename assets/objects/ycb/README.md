# Selected YCB object assets

These assets are dimensioned YCB scans used by the MuJoCo tabletop scenes.
The selection contains packaged food and container variants (002--007 and 021),
every YCB fruit (011--018), tableware (024, 025 and 029), screwdrivers (043 and
044), sports balls (055, 056 and 058), and three differently sized cups (065-a,
065-d and 065-i).

Each object directory contains:

- `visual.obj`: scan geometry in metres with UV coordinates, used only for rendering;
- `albedo.png`: the corresponding 1024 px colour texture;
- `metadata.json`: source identifier, measured bounds, mass and conversion transform;
- `albedo_white.png` / `albedo_red.png`: colour variants for bowl, mug and plate only.

The OBJ visual geoms never collide.  The scene XML adds inexpensive hidden
primitive collision shapes, explicit YCB mass/inertia estimates, friction and
contact-solver parameters.  This keeps grasping stable without losing the scan
appearance.  The 1024 px texture cap is intentional: MuJoCo uploads all declared
textures, including those belonging to inactive scenes, while the RGB cameras
render at 640 x 480.

Run the reproducible asset preparation pipeline with:

```powershell
uv run python tools/prepare_ycb_fruits.py
```

Source: [YCB Object and Model Set](https://www.ycbbenchmarks.com/), downloaded
from the [AI Habitat YCB mirror](https://huggingface.co/datasets/ai-habitat/ycb).
The source models are distributed under Creative Commons Attribution 4.0;
please retain attribution to Calli et al. when redistributing or publishing.
