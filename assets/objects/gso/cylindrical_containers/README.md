# Cylindrical container scan assets

This scene combines two verified bare-bottle scans from Google Scanned Objects
with four YCB scans. The GSO directory contains a standard medicine bottle and
a wider supplement bottle; the YCB asset directory supplies the short tuna can,
tomato can, tapered mustard bottle and curved bleach-cleanser bottle.

Each GSO directory contains a normalized `visual.obj`, a 1024 px `albedo.png`,
and `metadata.json`. Visual scans are collision-free; the scene XML provides
simple hidden contacts for stable real-time manipulation.

Regenerate the GSO assets with:

```powershell
uv run python tools/prepare_gso_cylinders.py
```

Source assets are from [Google Scanned Objects](https://research.google/pubs/google-scanned-objects-a-high-quality-dataset-of-3d-scanned-household-items/)
through the [MuJoCo conversion repository](https://github.com/kevinzakka/mujoco_scanned_objects).
The GSO OBJ and PNG assets are CC BY 4.0. The YCB provenance is documented in
`assets/objects/ycb/README.md`.
